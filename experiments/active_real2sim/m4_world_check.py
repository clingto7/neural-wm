"""Generate one robot intervention, replay its measured tool path, compare effects."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from m4_world import World


def push():
    def segment(*points):
        return dict(op="trajectory", level="L1", waypoints=[
            dict(steps=n, target=p) for n,p in points])
    return (segment((600,[.019,-.16,.19]), (1350,[.019,-.16,.029])),
            segment((1450,[.019,-.052,.029]), (1200,[.019,-.052,.19]),
                    (1800,[0.,-.16,.19])))


def capture(world, render):
    world.reset()
    rows, frames = [], []
    def record(*_):
        tick = round(world.data.time*1000)
        if tick % 10 == 0:
            rows.append(np.r_[world.data.time,world.data.site("tcp").xpos,world.data.qpos])
        if render and tick % 100 == 0:
            frames.append(world.observe())
    record()
    for request in push():
        if not world.execute(request, record=record).get("ok"):
            raise ValueError("execution budget")
    return np.stack(rows), frames


def compare(path, out, render=True):
    import m4_replay as replay
    from target_client import decode_camera
    out.mkdir()
    world = World(path)
    try:
        rows, frames = capture(world, render)
        repeat, _ = capture(world, False)
        np.testing.assert_array_equal(rows, repeat)
    finally:
        world.close()
    model = replay.model(world.saved)
    samples = replay.motion(rows[:,1:4], model.opt.timestep)
    native = replay.native(model, samples)
    mjx = replay.simulate(model, samples)
    full = replay.planar(rows[:,11:])
    def error(q, ref):
        delta = replay.planar(q)-ref
        return dict(xy_rmse_mm=1000*np.sqrt(np.mean(np.sum(delta[:,:2]**2, axis=1))),
                    yaw_rmse_deg=np.rad2deg(np.mean(np.angle(np.exp(1j*delta[:,2]))**2)**.5))
    summary = dict(manifest_sha256=hashlib.sha256((path/"manifest.json").read_bytes()).hexdigest(),
                   reset_equal=True, final_xy_yaw=full[-1].tolist(),
                   mjx_vs_arm=error(mjx,full), native_vs_arm=error(native,full),
                   mjx_vs_native_proxy=error(mjx, replay.planar(native)),
                   cameras=len(frames), mujoco=replay.mj.__version__, jax=replay.jax.__version__)
    arrays = dict(time_s=rows[:,0],tcp_m=rows[:,1:4],joints=rows[:,4:11],arm_xyz_wxyz=rows[:,11:],
                  native_xyz_wxyz=native,mjx_xyz_wxyz=mjx)
    if frames:
        for name in ("top","wrist"):
            rgb, depth = zip(*(decode_camera(f[name]) for f in frames))
            arrays[name+"_rgb"] = np.stack(rgb)
            arrays[name+"_depth_m"] = np.stack(depth)
        arrays["video_seconds"] = [f["top"]["time_s"] for f in frames]
    np.savez_compressed(out/"trace.npz", **arrays)
    (out/"summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2))
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("world", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    compare(args.world, args.out, not args.no_render)
