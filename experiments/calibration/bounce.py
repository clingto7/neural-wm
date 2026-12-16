import argparse
import json
import math
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pybullet as bullet

if __package__:
    from . import sliding
else:
    import sliding


HZ = 240
STEPS = HZ * 3
RADIUS = 0.1
CALIBRATION = 2.0
HOLDOUT = (0.8, 1.5, 3.0)
DEFAULT = 0.2
REFERENCE = 0.763


@contextmanager
def world():
    client = bullet.connect(bullet.DIRECT)
    if client < 0:
        raise RuntimeError("Cannot create Bullet world")
    try:
        options = {"physicsClientId": client}
        bullet.setGravity(0, 0, -9.81, **options)
        bullet.setPhysicsEngineParameter(
            fixedTimeStep=1 / HZ, numSolverIterations=60,
            restitutionVelocityThreshold=0.1, **options
        )
        plane = bullet.createCollisionShape(bullet.GEOM_PLANE, **options)
        floor = bullet.createMultiBody(0, plane, **options)
        bullet.changeDynamics(floor, -1, restitution=1, **options)
        sphere = bullet.createCollisionShape(bullet.GEOM_SPHERE, radius=RADIUS, **options)

        def drop(height, restitution, camera=None):
            ball = bullet.createMultiBody(1, sphere, basePosition=[0, 0, height + RADIUS], **options)
            try:
                bullet.changeDynamics(ball, -1, restitution=restitution,
                                      linearDamping=0, angularDamping=0, **options)
                trace = [height]
                if camera:
                    camera(client, ball, 0)
                for step in range(STEPS):
                    bullet.stepSimulation(**options)
                    if camera:
                        camera(client, ball, step + 1)
                    position, orientation = bullet.getBasePositionAndOrientation(ball, **options)
                    trace.append(position[2] - RADIUS)
                return trace
            finally:
                bullet.removeBody(ball, **options)

        yield drop
    finally:
        bullet.disconnect(client)


def rmse(observed, predicted):
    errors = [(actual - estimate) ** 2 for actual, estimate in zip(observed, predicted, strict=True)]
    return math.sqrt(sum(errors) / len(errors))


def search(loss):
    losses = [loss(index / 100) for index in range(101)]
    center = min(range(len(losses)), key=losses.__getitem__) * 10
    candidates = range(max(0, center - 10), min(1000, center + 10) + 1)
    refined = {index / 1000: loss(index / 1000) for index in candidates}
    best = min(refined, key=refined.get)
    return best, refined[best], center / 1000


def calibrate(drop, observation):
    return search(lambda coefficient: rmse(observation, drop(CALIBRATION, coefficient)))


def compare(oracle, estimate, height, coefficient, target=REFERENCE):
    observed = oracle(height, target)
    baseline = estimate(height, DEFAULT)
    predicted = estimate(height, coefficient)
    return dict(height=height, oracle=observed, baseline=baseline, predicted=predicted,
                before_cm=100 * rmse(observed, baseline), after_cm=100 * rmse(observed, predicted),
                penetration_cm=max(0, -100 * min(predicted)))


def evaluate(oracle, estimate, target):
    coefficient, loss, coarse = calibrate(estimate, oracle(CALIBRATION, target))
    print(json.dumps(dict(calibration_m=CALIBRATION, fitted=coefficient, target=target,
                          calibration_rmse_cm=100 * loss, coarse=coarse, hz=HZ, steps=STEPS)))
    for height in HOLDOUT:
        result = compare(oracle, estimate, height, coefficient, target)
        result["coarse_cm"] = 100 * rmse(result["oracle"], estimate(height, coarse))
        print(json.dumps({key: value for key, value in result.items() if not isinstance(value, list)}))


def serve(oracle, estimate, port, experiment, visual):
    assets = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
              "/slide": ("slide.html", "text/html"), "/slide.js": ("slide.js", "text/javascript"),
              "/slide.css": ("slide.css", "text/css"),
              "/vision": ("vision.html", "text/html"), "/vision.js": ("vision.js", "text/javascript"),
              "/vision.css": ("vision.css", "text/css"),
              "/gradients": ("gradients.html", "text/html"),
              "/gradients.js": ("gradients.js", "text/javascript"),
              "/gradients.css": ("gradients.css", "text/css"),
              "/app.js": ("app.js", "text/javascript")}
    fitted = None

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/slide" or self.headers.get_content_type() != "application/json":
                return self.send_error(400)
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 1024:
                    return self.send_error(400)
                result = experiment.request(json.loads(self.rfile.read(length)))
            except ValueError:
                return self.send_error(400)
            except KeyError:
                return self.send_error(410)
            self.respond(json.dumps(result).encode(), "application/json")

        def do_GET(self):
            nonlocal fitted
            url = urlsplit(self.path)
            if url.path in assets:
                filename, mime = assets[url.path]
                data = Path(__file__).with_name(filename).read_bytes()
            elif url.path == "/gradient-data":
                try:
                    if __package__:
                        from . import gradients
                    else:
                        import gradients
                except ModuleNotFoundError as error:
                    if error.name == "torch":
                        return self.send_error(503, "Restart with --with torch==2.7.0")
                    raise
                query = parse_qs(url.query)
                try:
                    result = gradients.demo(query.get("scene", ["ball"])[0],
                                            query.get("source", ["analytic"])[0],
                                            query.get("method", ["rgb"])[0],
                                            int(query.get("index", ["0"])[0]),
                                            int(query.get("test", ["0"])[0]))
                except ValueError:
                    return self.send_error(400)
                return self.respond(json.dumps(result).encode(), "application/json")
            elif url.path == "/vision-data":
                query = parse_qs(url.query)
                try:
                    result = visual.request(query.get("scene", ["ball"])[0],
                                            query.get("action", ["D"])[0],
                                            query.get("history", [""])[0],
                                            query.get("mode", ["mask"])[0])
                except ValueError:
                    return self.send_error(400)
                return self.respond(json.dumps(result).encode(), "application/json")
            elif url.path == "/trial":
                query = parse_qs(url.query)
                try:
                    height = float(query.get("height", [CALIBRATION])[0])
                except ValueError:
                    return self.send_error(400)
                if not 0.5 <= height <= 3.5:
                    return self.send_error(400)
                calibrated = query.get("fit") == ["1"]
                if calibrated and fitted is None:
                    fitted = calibrate(estimate, oracle(CALIBRATION, REFERENCE))[0]
                coefficient = fitted if calibrated else DEFAULT
                result = compare(oracle, estimate, height, coefficient)
                result.update(hz=HZ, coefficient=coefficient, calibration=CALIBRATION,
                              holdout=HOLDOUT, radius=RADIUS)
                data = json.dumps(result).encode()
                mime = "application/json"
            else:
                return self.send_error(404)
            self.respond(data, mime)

        def respond(self, data, mime):
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--visual-evaluate", action="store_true")
    parser.add_argument("--mode", choices=("mask", "rgb", "dim", "shift"), default="mask")
    parser.add_argument("--target", type=float, help="Reference coefficient for --evaluate only")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.evaluate and args.visual_evaluate:
        parser.error("Choose one evaluation")
    if args.target is not None and (not args.evaluate or not 0 <= args.target <= 1):
        parser.error("--target requires --evaluate and a value between 0 and 1")
    with world() as reference, world() as simulation:
        if args.evaluate:
            evaluate(reference, simulation, REFERENCE if args.target is None else args.target)
        else:
            with sliding.world() as source, sliding.world() as replica:
                if __package__:
                    from . import vision
                else:
                    import vision
                visual = vision.VisualLab(reference, simulation, source, replica, search)
                if args.visual_evaluate:
                    visual.evaluate(args.mode)
                else:
                    serve(reference, simulation, args.port, sliding.Experiment(source, replica), visual)
