"""Loopback only. Serialize physics calls and permit one explicit render at a time."""

import json
import re
import subprocess
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

from studio import NAMES, Asset


def serve(root, port):
    assets = {name: Asset(root, name) for name in NAMES}
    for name in NAMES:
        if (root / "i1" / "rigid" / name / "2.json").exists():
            assets[name] = Asset(root, name, unboxed=True)
    for asset in assets.values():
        asset.trial()
    jobs = {}

    def work(asset, result):
        try:
            asset.render(result)
            jobs[result["key"]] = "ready"
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            traceback.print_exc()
            jobs[result["key"]] = "error"

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, kind="application/json", code=200):
            if not isinstance(data, bytes):
                data = json.dumps(data, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/drop":
                return self.reply(
                    Path(__file__).with_name("drop.html").read_bytes(),
                    "text/html; charset=utf-8",
                )
            if self.path == "/entities":
                entities = []
                for path in sorted((root / "i1").glob("entity-*")):
                    b = np.load(path / "body.npz")
                    entities.append(
                        {
                            **json.loads((path / "fit.json").read_text()),
                            "v": b["xyz"].tolist(),
                            "f": b["faces"].tolist(),
                            "n": b["normal"].tolist(),
                        }
                    )
                return self.reply(entities)
            if self.path in ("/compare.mp4", "/eden.mp4", "/proxy.mp4"):
                path = root / "i1" / self.path[1:]
                if path.exists():
                    return self.reply(path.read_bytes(), "video/mp4")
                return self.send_error(404)
            if self.path == "/":
                return self.reply(
                    Path(__file__).with_name("studio.html").read_bytes(),
                    "text/html; charset=utf-8",
                )
            if self.path == "/models":
                return self.reply(
                    {
                        n: {
                            "v": a.b["local_vertices"].tolist(),
                            "f": a.b["faces"].tolist(),
                            "center": a.b["center"].tolist(),
                        }
                        for n, a in assets.items()
                    }
                )
            if self.path[1:] in assets:
                return self.reply(
                    (assets[self.path[1:]].folder / "input.png").read_bytes(),
                    "image/png",
                )
            m = re.fullmatch(
                r"/([0-9a-f]{20})/(status|proxy[.]mp4|eden[.]mp4)", self.path
            )
            if m:
                key, name = m.groups()
                folder = root / "h1" / "clips" / key
                done = folder / "generation.json"
                if name == "status":
                    return self.reply(
                        {
                            "state": "ready",
                            "seconds": json.loads(done.read_text())["seconds"],
                        }
                        if done.exists()
                        else {"state": jobs.get(key, "new")}
                    )
                if done.exists():
                    return self.reply((folder / name).read_bytes(), "video/mp4")
            self.send_error(404)

        def do_POST(self):
            host = f"127.0.0.1:{port}"
            if (
                self.headers.get("Host") != host
                or self.headers.get("Origin") != "http://" + host
                or self.headers.get("Content-Type") != "application/json"
            ):
                return self.send_error(403)
            if self.path not in ("/trial", "/render"):
                return self.send_error(404)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length < 1024:
                    raise ValueError
                args = json.loads(self.rfile.read(length))
                asset = assets[args.pop("asset")]
                if any(type(v) is not int for k, v in args.items() if k != "mode"):
                    raise ValueError
                result = asset.trial(**args)
            except (KeyError, AttributeError, TypeError, ValueError):
                return self.send_error(400)
            if self.path == "/render":
                key = result["key"]
                if "running" in jobs.values():
                    return self.reply({"busy": True}, code=409)
                jobs[key] = "running"
                threading.Thread(target=work, args=(asset, result), daemon=True).start()
            self.reply(result)

    server = HTTPServer(("127.0.0.1", port), Handler)
    print(f"http://127.0.0.1:{port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    serve(Path(sys.argv[1]), int(sys.argv[2]))
