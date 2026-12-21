"""Re-render every accepted optimizer step at the same final video frame."""
import json
from pathlib import Path
import sys
import mujoco as mj
import numpy as np
import torch

from replay import Estimate
from scene import model, initial
from protocol import SIZE, load_episode
from sweep import inputs, demo_file, display
from visual import TopFace


def main(root, extra=False):
    engine = Estimate()
    render = TopFace(load_episode(root/"public/0-train.npz"))
    m = model(.25)
    d = initial(m)
    with mj.Renderer(m, height=SIZE, width=SIZE) as cam:
        lines = (root/"fits.jsonl").read_text().splitlines()
        if extra:
            lines += (root/"repair.jsonl").read_text().splitlines()
        for line in lines:
            row = json.loads(line)
            i = row["case"]
            if extra and (i != 5 or row["condition"] not in ("bias", "refine")):
                continue
            if (not extra and i != 0) or row["start"] != .45:
                continue
            c = row["condition"]
            if extra and c == "bias" and not (root/demo_file(i,c,"train")).exists():
                for name in ("train", "east"):
                    clip, pose = inputs(root/"public", i, name, c)
                    sim = engine.at_pose(pose)
                    with np.load(root/f"private-{i}-{name}.npz") as f:
                        truth = f["q"]
                    from visual import observed
                    data = dict(rgb=clip.rgb, ref=observed(clip.rgb).cpu().numpy())
                    for key in ("start", "estimate"):
                        _, q = sim.replay(clip.motion, row[key])
                        data[key] = display(cam, m, d, clip, q)
                        data[key+"_mask"] = render(torch.tensor(q[::8], device="cuda", dtype=torch.float32)).cpu().numpy()
                        data[key+"_mm"] = 1000*np.linalg.norm(q[::8,:3]-truth[::8,:3], axis=1)
                    with (root/demo_file(i,c,name)).open("xb") as f:
                        np.savez_compressed(f, **data)
            clip, pose = inputs(root/"public", i, "train", c, render)
            sim = engine.at_pose(pose)
            rgb, masks = [], []
            for mu, loss in row["trace"]:
                _, q = sim.replay(clip.motion, mu)
                d.qpos[:2] = clip.motion.xy[-1]
                d.qpos[2:] = q[-1]
                mj.mj_forward(m, d)
                cam.update_scene(d, camera="top")
                rgb.append(cam.render().copy())
                masks.append(render(torch.tensor(q[-1:], device="cuda", dtype=torch.float32))[0].cpu().numpy())
            with np.load(root/demo_file(i,c,"train")) as data:
                for k, idx in [("start", 0), ("estimate", -1)]:
                    np.testing.assert_array_equal(rgb[idx], data[k][-1])
                    np.testing.assert_allclose(masks[idx], data[k+"_mask"][-1], atol=1e-5)
            with (root/demo_file(i,c,"steps")).open("xb") as f:
                np.savez_compressed(f, rgb=rgb, masks=masks, trace=row["trace"])


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--extra" in sys.argv)
