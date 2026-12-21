"""Post-fit diagnostics on training clips. No calibration or model selection."""
import json
from pathlib import Path
import sys
import numpy as np
from visual import objective, TopFace
from replay import Estimate
from protocol import load_episode
from sweep import inputs


def audit(root):
    render = TopFace(load_episode(root/"public/0-train.npz"))
    engine = Estimate()
    rows = (root/"fits.jsonl").read_text().splitlines() + (root/"repair.jsonl").read_text().splitlines()
    assert len(rows) == 48
    with (root/"audit-v2.jsonl").open("x") as f:
        for line in rows:
            row = json.loads(line)
            i, c, mu = row["case"], row["condition"], row["start"]
            clip, pose = inputs(root/"public", i, "train", c, render)
            # Repeated GPU registration may differ slightly. Audit the frozen fit.
            delta_mm = float(1000*np.linalg.norm(pose[:3]-row["pose"][:3]))
            delta_deg = float(np.degrees(2*np.arccos(np.clip(abs(pose @ np.r_[np.zeros(3), row["pose"][3:]]),0,1))))
            pose = np.asarray(row["pose"])
            sim = engine.at_pose(pose)
            value = objective(clip, sim, render)
            loss, g = value(mu, True)
            assert np.isfinite(g)
            np.testing.assert_allclose(loss, row["initial_loss"], atol=1e-4)
            np.testing.assert_allclose(value(row["estimate"]), row["final_loss"], atol=1e-4)
            q, dq = sim.sensitivity(clip.motion, mu)
            def pos(x):
                return sim.replay(clip.motion, x)[1][:,:3]
            np.testing.assert_allclose(pos(mu), q[:,:3], atol=1e-6)
            rel = []
            for h in (1e-4, 1e-6):
                fd = (pos(mu+h) - pos(mu-h))/(2*h)
                rel.append(float(np.linalg.norm(dq[:,:3]-fd)/max(1e-12,np.linalg.norm(fd))))
            step = .0025*np.sign(g)
            record = dict(case=i, condition=c, start=mu, loss=loss, gradient=g,
                          downhill=value(mu-step), uphill=value(mu+step), relative=rel, rerun_mm=delta_mm, rerun_deg=delta_deg)
            print(json.dumps(record, allow_nan=False), file=f, flush=True)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
