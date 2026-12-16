"""4C-4: shared gravity vs contact friction, CPU calibration and 3D interaction."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit, parse_qs

import mujoco
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

from free_box import simulator, FRAMES, HZ

INITIAL = np.array([2., .25, 9.81])
MOON = np.array([1.33, .196, 1.62])
ACTIONS = np.array([[0, 0, 3, 0], [3, 120, 3, 0]])
ROOT = Path(__file__).parent


def calibrate():
    simulate = simulator(variable_gravity=True)
    t = jnp.asarray(FRAMES)/HZ

    def positions(p):
        slide = simulate(p, ACTIONS)[:, FRAMES, 0]
        # Independent sphere release. Exact semi-implicit Euler free flight before impact.
        drop = p[2]*t*(t+1/HZ)/2
        return jnp.vstack((slide, drop))

    predict = jax.jit(positions)
    jacobian = jax.jit(jax.jacfwd(positions))
    target = np.asarray(predict(MOON))
    # Fixed orthographic camera, 96 x 16 Gaussian proxy along the motion axis. No masks or tracking.
    pixels = np.arange(96)/40. - .4
    color = np.array([.22, .77, 1.])

    def rgb(x):
        d = pixels-x[..., None, None]
        across = (np.arange(16)[:, None]-7.5)/40
        image = np.exp(-.5*((d/.13)**2+(across/.08)**2))[..., None]*color
        return image, image*d[..., None]/.13**2

    def fit(start, indices, rows):
        ref = rgb(target[rows])[0]

        def unpack(a):
            p = start.copy()
            p[indices] = a
            return p

        def residual(a):
            return (rgb(np.asarray(predict(unpack(a)))[rows])[0]-ref).ravel()

        def jac(a):
            p = unpack(a)
            grad = rgb(np.asarray(predict(p))[rows])[1]
            sens = np.asarray(jacobian(p))[rows][..., indices]
            return (grad[..., None]*sens[..., None, None, None, :]).reshape(-1, len(indices))

        x = start[indices]
        fd = np.stack([(residual(x+d)-residual(x-d))/2e-6
                       for d in np.eye(len(x))*1e-6], axis=1)
        rel = np.linalg.norm(fd-jac(x), axis=0)/np.maximum(np.linalg.norm(fd, axis=0), 1e-12)
        print("gradient relative errors", rel, flush=True)
        if np.linalg.matrix_rank(jac(x)) < len(x) or not np.isfinite(rel).all():
            raise ValueError("unidentifiable or non-finite initial Jacobian")
        opt = least_squares(residual, start[indices], jac=jac,
                            bounds=(np.array([.7,.005,.5])[indices], np.array([4.,.6,12.])[indices]),
                            max_nfev=40, gtol=1e-10)
        p = unpack(opt.x)
        print("fit", p, "calls", opt.nfev, "RGB MSE", np.mean(opt.fun**2), flush=True)
        return p

    fixed = fit(INITIAL, [0,1], slice(0,2))
    gravity = fit(INITIAL, [2], slice(2,3))
    full = fit(gravity, [0,1], slice(0,2))
    return np.stack((INITIAL, fixed, gravity, full))


# speed, ball bottom height, lateral offset, optional box push start step and force.
PRESETS = [(2., .22, 0., -1, 0.), (2., .15, 0., -1, 0.), (2.6, 0., .1, -1, 0.), (0., 1., 0., -1, 0.)]
STEPS = 360


def world(p, damping=65.):
    mass, mu, gravity = p
    xml = f"""<mujoco>
    <option timestep="{1/HZ}" iterations="8" cone="pyramidal" gravity="0 0 {-gravity}"/>
    <worldbody>
      <geom name="floor" type="plane" size="5 5 .1"/>
      <body pos="0 0 .05"><freejoint/>
        <geom name="box" type="box" size=".2 .15 .05" mass="{mass}"/>
      </body>
      <body pos="-1.1 0 .08"><freejoint/>
        <geom name="ball" type="sphere" size=".08" mass=".8"/>
      </body>
    </worldbody>
    <contact>
      <pair geom1="floor" geom2="box" friction="{mu} {mu}" solref="-5000 -6" condim="3"/>
      <pair geom1="floor" geom2="ball" solref="-40000 -40" condim="1"/>
      <pair geom1="ball" geom2="box" solref="-40000 {-damping}" condim="1"/>
    </contact></mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def rollout(model, action):
    speed, height, offset, start, force = action
    d = mujoco.MjData(model)
    d.qpos[8:10] = offset, height+.08
    d.qvel[6] = speed
    q = np.empty((STEPS+1, 10))
    q[0] = d.qpos[:10]
    hit = None
    depth = 0.
    for i in range(STEPS):
        d.xfrc_applied[1, 0] = force if 0 <= start <= i < start+24 else 0
        mujoco.mj_step(model, d)
        q[i+1] = d.qpos[:10]
        if d.ncon:
            depth = max(depth, -d.contact.dist.min())
            if hit is None and np.any(np.all(d.contact.geom != 0, axis=1)):
                hit = i
    return q, hit, depth


def compare(models, action, frames=False):
    results = []
    for model in models:
        q, hit, depth = rollout(model, action)
        if not results:
            ref = q
        def error(cols):
            return 100*np.sqrt(np.mean(np.sum((ref[:, cols]-q[:, cols])**2, axis=1)))
        row = dict(box=error(slice(3)), ball=error(slice(7,10)), hit=hit, mm=1000*depth)
        if frames:
            row["q"] = q.round(6).tolist()
        results.append(row)
    return results


def action_from(query):
    args = parse_qs(query)
    action = [float(args[key][0]) for key in ("v","h","y","step","force")]
    limits = [(0, 3.5), (0, 1.5), (-.2, .2), (-1, STEPS-1), (-12, 12)]
    if not all(lo <= x <= hi for x, (lo, hi) in zip(action, limits)) or not action[3].is_integer():
        raise ValueError
    return action


def serve(port, params, models, lab=None):
    assets = {"/": ("gravity.html", "text/html"), "/style.css": ("style.css", "text/css"),
              "/gravity.js": ("gravity.js", "text/javascript"), "/gravity.css": ("gravity.css", "text/css")}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if (lab is None or urlsplit(self.path).path != "/learn" or
                    self.headers.get("Origin") != f"http://127.0.0.1:{port}" or
                    self.headers.get("X-Experiment") != "mesh"):
                self.send_error(403)
                return
            try:
                query = urlsplit(self.path).query
                args = parse_qs(query)
                result = lab.learn(action_from(query), int(args["stage"][0]), args["mode"][0])
            except (ValueError, KeyError):
                self.send_error(400)
                return
            except Exception:
                import traceback
                traceback.print_exc()
                self.send_error(500)
                return
            self.respond(json.dumps(result,allow_nan=False).encode(), "application/json")

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path in assets:
                name, mime = assets[url.path]
                data = (ROOT/name).read_bytes()
                if lab is not None and name == "gravity.html":
                    data = data.replace(b'<html ', b'<html data-mesh="1" ')
            elif lab is not None and url.path.startswith("/clip/"):
                try:
                    data, mime = lab.clip(url.path[6:])
                except KeyError:
                    self.send_error(404)
                    return
            elif url.path == "/simulate":
                try:
                    action = action_from(url.query)
                except (KeyError, ValueError):
                    self.send_error(400)
                    return
                if lab is not None:
                    result = lab.simulate(action)
                else:
                    result = dict(params=params.tolist(), runs=compare(models, action, True), hz=HZ)
                mime = "application/json"
                data = json.dumps(result, allow_nan=False).encode()
            else:
                self.send_error(404)
                return
            self.respond(data, mime)

        def respond(self, data, mime):
            self.send_response(200)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", mime+"; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    params = np.vstack((MOON, calibrate()))
    models = [world(p) for p in params]
    for action in PRESETS:
        print(json.dumps(dict(action=action, results=compare(models, action))))
    if args.serve:
        serve(args.port, params, models)
