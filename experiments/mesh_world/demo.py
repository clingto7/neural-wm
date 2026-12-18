"""Loopback A1 comparison tool. Recompute new actions with frozen parameters."""

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from scipy.spatial.transform import Rotation

from fit import CORNERS
from world import ACTIONS, INITIAL, MATERIALS, bullet, simulator


def vertices(q):
    rot = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_matrix()
    return (CORNERS @ rot.transpose(0, 2, 1) + q[:, None, :3]).round(6).tolist()


def serve(root, port):
    data = json.loads((root / "scores.json").read_text())
    sims = {c: simulator(cone=c) for c in ("pyramidal", "elliptic")}
    for sim in sims.values():
        sim(0.25, ACTIONS["train"])

    def trial(args):
        mu, start, speed, theta = [
            float(args[k][0]) for k in ("mu", "start", "speed", "angle")
        ]
        if (
            mu not in MATERIALS
            or start not in INITIAL
            or not (0 <= speed <= 1.2 and 0 <= theta <= 360)
        ):
            raise ValueError()
        sim = sims[args["cone"][0]]
        group = next(g for g in data if g["reference"] == mu)
        learned = next(
            r["mu"]
            for r in group["rows"]
            if r["method"] == "joint" and r["start"] == start
        )
        t = np.deg2rad(theta)
        v = speed * np.array([np.cos(t), np.sin(t)])
        q = [bullet(mu, v), sim(start, v), sim(learned, v)]
        return json.dumps(
            [
                {
                    "mu": m,
                    "mesh": vertices(p),
                    "err": (
                        100 * np.linalg.norm(p[:, :3] - q[0][:, :3], axis=1)
                    ).tolist(),
                }
                for m, p in zip([mu, start, learned], q)
            ],
            allow_nan=False,
        ).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/":
                body = Path(__file__).with_name("demo.html").read_bytes()
                mime = "text/html; charset=utf-8"
            elif url.path == "/trial":
                try:
                    body = trial(parse_qs(url.query))
                except (KeyError, ValueError):
                    self.send_error(400)
                    return
                mime = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    serve(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 8791)
