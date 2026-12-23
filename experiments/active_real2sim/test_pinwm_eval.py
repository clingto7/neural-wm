"""Public-format synthetic fixtures. No historical archive or GPU needed."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pinwm_eval import A, B, ARMS, DESIGN, HELD, audit, digest, errors


def fixture(p):
    def write(path, data):
        file = p/path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(data))
        return digest(file.read_bytes())

    write("design.json", dict(**DESIGN, rgb_sha256=dict(a="x", repeat="x", b="y")))
    poses = [[0, 0, 0, 0, 0, 0, 1]]*32
    for name, goal in {"../train": A, "repeat": A, "b": B, **HELD}.items():
        n = 12 if name in ("repeat", "b") else 32
        write(name+"/video_data.json", dict(ee_goal_position=goal, ee_init_position=[.05]*3,
              pose_datas=poses[:n], image_datas=[{"time": i/24} for i in [*range(n), -1]]))
    raw = [dict(body_id=i, inertia=[1]*3, mass=1, restitution=0,
                friction_coefficient=0) for i in range(3)]
    active = [dict(r, inertia=np.eye(3).tolist(), friction_coefficient=.5,
                   restitution=.5) for r in raw]
    sealed = {}
    for seed in range(3):
        for arm, order in ARMS.items():
            dest = f"{seed}-{arm}"
            write(dest+"/start.json", dict(raw=raw, active=active))
            sealed[dest] = write(dest+"/end.json", dict(raw=raw, active=active))
            write(dest+"/loss.json", dict(a=0, repeat=0, b=0))
            (p/dest/"steps.jsonl").write_text("\n".join(
                json.dumps(dict(step=i, video=order[i%2], raw=raw, grad_norm=1, loss=1))
                for i in range(64)))
            for key in HELD:
                write(f"{dest}/{key}.json", dict(sha256=sealed[dest], poses=poses,
                      rmse_mm=0, end_mm=0, mae_deg=0))
    return write("sealed.json", sealed)


class PinAudit(unittest.TestCase):
    def test_complete_run_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"paired"
            seal = fixture(root)
            result = audit(root, seal)
            self.assertEqual(len(result["runs"]), 9)
            self.assertEqual(result["means"]["paired"]["rmse_mm"], 0)
            self.assertEqual(result["runs"]["2-repeat"]["contacts"]["tool"]["restitution"], .25)
            with self.assertRaisesRegex(ValueError, "seal mismatch"):
                audit(root, "bad")
            for rel, key, value, reason in [
                ("0-repeat/end.json", "extra", 1, "end"),
                ("0-single/down.json", "rmse_mm", 10, "rmse_mm"),
                ("1-paired/down.json", "sha256", "", "prediction"),
                ("design.json", "steps", 2, "design"),
                ("left/video_data.json", "image_datas", [], "clock"),
                ("repeat/video_data.json", "ee_goal_position", B, "action")]:
                path = root/rel
                saved = path.read_bytes()
                path.write_text(json.dumps({**json.loads(saved), key: value}))
                with self.assertRaisesRegex(ValueError, reason):
                    audit(root, seal)
                path.write_bytes(saved)

    def test_rotation_sign_and_units(self):
        ref = np.zeros((32, 7))
        ref[:, -1] = 1
        pred = -ref
        pred[:, 1] = .003
        pred[0, 5:] = [1, 0]
        mm, deg = errors(ref, pred)
        np.testing.assert_allclose(mm, 3.)
        np.testing.assert_allclose(deg, [180]+[0]*31)
        pred[1] = 0
        with self.assertRaisesRegex(ValueError, "quaternion"):
            errors(ref, pred)
