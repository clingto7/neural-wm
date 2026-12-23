"""Goal-aligned RGB and L1 adapters for a frozen native PPO (#43)."""
import json
from pathlib import Path
import sys

import numpy as np

from target_client import decode_camera


def predict(weights, image):
    """SB3 NatureCNN mean action. No PyBullet or training runtime at deployment."""
    x = image.astype(np.float32)/255
    for i, stride in enumerate((4, 2, 1)):
        kernel = weights[f"w{i}"]
        windows = np.lib.stride_tricks.sliding_window_view(x, kernel.shape[-2:], axis=(1, 2))
        windows = windows[:, ::stride, ::stride]
        y = np.einsum("ochw,cijhw->oij", kernel, windows)
        x = np.maximum(0, y + weights[f"b{i}"][:, None, None])
    hidden = np.maximum(0, weights["w3"] @ x.ravel() + weights["b3"])
    return np.clip(weights["w4"] @ hidden + weights["b4"], -1., 1.)


def frame(top):
    """Lock a local frame once at deployment using public color cues and calibration."""
    rgb, _ = decode_camera(top)
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    K = np.asarray(top["K"])
    T = np.asarray(top["world_T_camera"])

    def center(mask):
        v, u = np.nonzero(mask)
        if len(v) < 40:
            raise ValueError("insufficient public color support")
        ray = T[:3, :3] @ np.linalg.solve(K, [u.mean()+.5, v.mean()+.5, 1.])
        return (T[:3, 3] - ray*T[2, 3]/ray[2])[:2]

    obj = center((r-b > 65) & (r-g > 24))
    delta = center((b-r > 60) & (g-r > 60)) - obj
    if np.linalg.norm(delta) < .02:
        raise ValueError("ambiguous goal direction")
    # Rotate the native fixed goal vector to the observed displacement.
    a = np.arctan2(*delta[::-1]) - np.arctan2(-.025, -.045)
    c, s = np.cos(a), np.sin(a)
    rotation = np.array([[c, -s], [s, c]])
    return obj, rotation, delta/np.linalg.norm(delta)


def canonical(top, origin, rotation):
    rgb, _ = decode_camera(top)
    T = np.asarray(top["world_T_camera"])
    v, u = np.indices((48, 48))
    local = np.stack((u-23.5, 23.5-v), axis=-1)*.012
    xy = origin + local @ rotation.T
    points = np.dstack((xy, np.zeros_like(u)))
    pixels = (points-T[:3, 3]) @ T[:3, :3] @ np.asarray(top["K"]).T
    i, j = np.floor(pixels[:, :, :2]/pixels[:, :, 2:]).astype(int).transpose(2, 0, 1)
    return rgb[j.clip(0, rgb.shape[0]-1), i.clip(0, rgb.shape[1]-1)].transpose(2, 0, 1)


def trajectory(*pairs):
    return dict(op="trajectory", level="L1", latest=True, waypoints=[
        dict(steps=n, target=[*xy, z]) for n, xy, z in pairs])


def main():
    with np.load(Path("weights"), allow_pickle=False) as archive:
        weights = dict(archive)
    xy = None
    moves = 0
    for line in sys.stdin:
        obs = json.loads(line)["observation"]
        if moves > 6:
            reply = dict(op="end_attempt", reason="stopped")
        elif moves == 6:
            reply = trajectory((1400, xy, .19), (2000, [0., -.16], .19))
            moves += 1
        elif "top" not in obs:
            reply = dict(op="sense")
        elif xy is None:
            origin, rotation, forward = frame(obs["top"])
            xy = np.clip(origin-.164*forward, -.18, .18)
            reply = trajectory((1200, xy, .19), (1500, xy, .029))
        else:
            image = canonical(obs["top"], origin, rotation)
            xy = np.clip(xy + .04*rotation @ predict(weights, image), -.18, .18)
            reply = trajectory((640, xy, .029))
            moves += 1
        print(json.dumps(reply, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
