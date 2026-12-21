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
from sweep import inputs
from visual import TopFace


def main(root):
    engine = Estimate()
    render = TopFace(load_episode(root/"public/0-train.npz"))
    m = model(.25)
    d = initial(m)
    with mj.Renderer(m, height=SIZE, width=SIZE) as cam:
        for line in (root/"fits.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["case"] or row["start"] != .45:
                continue
            c = row["condition"]
            clip, pose = inputs(root/"public", 0, "train", c)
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
            with np.load(root/f"{c}-train.npz") as data:
                for k, idx in [("start", 0), ("estimate", -1)]:
                    np.testing.assert_array_equal(rgb[idx], data[k][-1])
                    np.testing.assert_allclose(masks[idx], data[k+"_mask"][-1], atol=1e-5)
            with (root/f"{c}-steps.npz").open("xb") as f:
                np.savez_compressed(f, rgb=rgb, masks=masks, trace=row["trace"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
