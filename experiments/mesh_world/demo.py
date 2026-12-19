"""Loopback comparison of frozen fits, proxy geometry and observed masks."""

import json
import sys
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from scipy.spatial.transform import Rotation

from cone import held_out, inputs
from fit import CORNERS
from matrix import body, engine
from reconstruct import digest
from world import ACTIONS, INITIAL, MATERIALS, bullet


def vertices(q, mesh):
    rot = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_matrix()
    return (mesh @ rot.transpose(0, 2, 1) + q[:, None, :3]).round(6).tolist()


def cone_trials(root, data):
    if not (root / "cone-scores.json").exists():
        return {}
    scores = json.loads((root / "cone-scores.json").read_text())
    fits = json.loads((root / "cone-fit.json").read_text())
    if (
        scores["source"] != inputs(root)
        or scores["fit"] != digest(root / "cone-fit.json")
        or scores["base"] != digest(root / "B2-cuda.json")
    ):
        raise ValueError("stale contact study")
    for method in ("guard", "fd"):
        data[f"B2-{method}"] = [
            [
                dict(r, method="joint")
                for r in fits["rows"]
                if r["clip"] == i and r["method"] == method
            ]
            for i in range(len(MATERIALS))
        ]
    result = {}
    for r in scores["rows"]:
        if r["method"] in ("default", "oracle"):
            continue
        name = "B2-cuda" if r["method"] == "frozen" else "B2-" + r["method"]
        key = (name, r["cone"], r["reference"], r["start"])
        result[key] = float(np.mean([r["test"][k]["cm"] for k, _ in held_out()]))
    return result


def serve(root, port):
    if (root / "cup.npz").exists():
        from cup_demo import trials

        data, trial = trials(root)
        return http(root, port, data, trial)
    return box_demo(root, port)


def box_demo(root, port):
    data = {}
    for group in ("B2", "B1", "A2", "A1"):
        for backend in ("cuda", "cpu"):
            name = f"{group}-{backend}"
            path = root / f"{name}-scores.json"
            if path.exists():
                data[name] = json.loads(path.read_text())["rows"]
    if not data:
        data["A1-cpu"] = [
            g["rows"] for g in json.loads((root / "scores.json").read_text())
        ]

    study = cone_trials(root, data)

    @lru_cache(maxsize=4)
    def sim(key, cone):
        return engine(body(root, key), cone)

    sim(next(iter(data))[0], "pyramidal")(0.25, ACTIONS["train"])

    def trial(args):
        mu, start, speed, theta = [
            float(args[k][0]) for k in ("mu", "start", "speed", "angle")
        ]
        name = args.get("group", ["A1-cpu"])[0]
        if (
            mu not in MATERIALS
            or start not in INITIAL
            or not (0 <= speed <= 1.2 and 0 <= theta <= 360)
            or args["cone"][0] not in ("pyramidal", "elliptic")
        ):
            raise ValueError()
        model = sim(name[0], args["cone"][0])
        b = body(root, name)
        row = next(
            r
            for r in data[name][MATERIALS.index(mu)]
            if r["method"] == "joint" and r["start"] == start
        )
        t = np.deg2rad(theta)
        v = speed * np.array([np.cos(t), np.sin(t)])
        q = [bullet(mu, v), model(start, v), model(row["mu"], v)]
        rows = []
        for i, (m, p) in enumerate(zip([mu, start, row["mu"]], q)):
            result = {
                "mu": m,
                "mesh": vertices(p, CORNERS if not i else np.sign(CORNERS) * b["half"]),
                "err": (100 * np.linalg.norm(p[:, :3] - q[0][:, :3], axis=1)).tolist(),
            }
            if i and name[0] == "B":
                result.update(
                    visual=vertices(p, b["local_vertices"]), faces=b["faces"].tolist()
                )
            rows.append(result)
        rows[-1].update(
            history=row.get("history", []),
            status=row["status"],
            cm=row.get("moving_cm"),
            study=study.get((name, args["cone"][0], mu, start)),
        )
        if name.startswith("B"):
            size = " × ".join(f"{x:.2f}" for x in b["half"] * 200)
            center = ", ".join(f"{x:.2f}" for x in b["center"] * 100)
            rows[-1]["geometry"] = (
                f"Hunyuan 低模 {len(b['faces'])} 面 · 碰撞盒 {size} cm · "
                f"中心 ({center}) cm · 偏航 {np.degrees(b['yaw']):.2f}°"
            )
        return json.dumps(rows, allow_nan=False).encode()

    http(root, port, data, trial)


def http(root, port, data, trial):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/":
                body_bytes = (
                    Path(__file__)
                    .with_name("demo.html")
                    .read_text()
                    .replace(
                        "<!--groups-->", "".join(f"<option>{k}</option>" for k in data)
                    )
                    .encode()
                )
                mime = "text/html; charset=utf-8"
            elif url.path == "/trial":
                try:
                    body_bytes = trial(parse_qs(url.query))
                except (KeyError, ValueError):
                    self.send_error(400)
                    return
                mime = "application/json"
            elif (
                url.path in ("/input.png", "/observed.mp4", "/proxy.mp4", "/eden.mp4")
                and (root / url.path[1:]).is_file()
            ):
                body_bytes = (root / url.path[1:]).read_bytes()
                mime = "image/png" if url.path.endswith(".png") else "video/mp4"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body_bytes)))
            self.end_headers()
            self.wfile.write(body_bytes)

    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    serve(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 8791)
