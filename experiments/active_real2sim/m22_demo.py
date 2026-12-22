"""Benchmark-side capture, then replay the saved public streams at video times."""
import json
import subprocess
from pathlib import Path

import numpy as np

from m22_server import PandaDevice, arguments
from m22_sensors import Sensors
from target_client import decode_camera


def panel(frame):
    rgb, depth_m = decode_camera(frame)
    depth = np.uint8(255 * np.clip(depth_m, 0, 1))
    return np.vstack((rgb, np.repeat(depth[:, :, None], 3, axis=2)))


def replay(path, movie):
    """Join by acquisition timestamps. Preserve unequal camera times in the raw log."""
    streams = {name: [] for name in ("encoder", "top", "wrist")}
    for line in path.read_text().splitlines():
        for name, sample in json.loads(line).items():
            streams[name].append(sample)
    wrist = streams["wrist"]
    times = np.array([s["time_s"] for s in wrist])
    enc = streams["encoder"]
    enc_t = [s["time_s"] for s in enc]
    xyz = np.array([s["world_T_tcp"] for s in enc])[:, :3, 3]
    trajectory = []
    if not len(times):
        raise ValueError("no wrist captures")
    with movie.open("xb") as output:
        process = None
        try:
            top_times = np.array([s["time_s"] for s in streams["top"]])
            start = max(top_times[0], times[0], enc_t[0])
            end = min(top_times[-1], times[-1], enc_t[-1])
            for t in np.arange(start, end + 1e-10, .1):
                top = streams["top"][np.argmin(abs(top_times - t))]
                other = wrist[np.argmin(abs(times - t))]
                image = np.hstack((panel(top), panel(other)))
                if process is None:
                    h, w = image.shape[:2]
                    process = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-f", "rawvideo",
                        "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "10", "-i", "-",
                        "-c:v", "ffv1", "-f", "matroska", "-"], stdin=subprocess.PIPE, stdout=output)
                process.stdin.write(image.tobytes())
                trajectory.append([t, *[np.interp(t, enc_t, axis) for axis in xyz.T]])
        finally:
            if process is not None:
                process.stdin.close()
                if process.wait():
                    raise RuntimeError("ffmpeg failed")
    if not trajectory:
        raise ValueError("no overlapping acquisition times")
    return np.array(trajectory)


def demo(args):
    import mujoco
    from m21_panda import PandaRig
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    rig = PandaRig(args.panda)
    device = PandaDevice(rig)
    sensor = Sensors(device, args.profile, args.seed)
    evaluator = mujoco.MjData(rig.model)
    reference = []
    previous = {}
    try:
        with (root / "samples.jsonl").open("x") as stream:
            def save(frame):
                fresh = {k: v for k, v in frame.items() if previous.get(k) != v["time_s"]}
                previous.update({k: v["time_s"] for k, v in fresh.items()})
                print(json.dumps(fresh, separators=(",", ":")), file=stream)

            def evaluate(t, command, joints):
                evaluator.qpos[:] = rig.data.qpos
                mujoco.mj_forward(rig.model, evaluator)
                reference.append([t, *evaluator.site("tcp").xpos])

            t, q = rig.encoders()
            evaluate(t, None, q)
            save(sensor.snapshot())
            for delta in [.01] * 5 + [-.01] * 10 + [.01] * 5:
                rig.jog(delta, sensor.wrap_record(evaluate, save))
    finally:
        device.renderer.close()
    trajectory = replay(root / "samples.jsonl", root / "views.mkv")
    np.savetxt(root / "replay.csv", trajectory, delimiter=",", header="time_s,x_m,y_m,z_m")
    truth = np.array(reference)
    aligned = np.column_stack([np.interp(trajectory[:, 0], truth[:, 0], axis) for axis in truth[:, 1:].T])
    print(json.dumps(dict(mujoco=mujoco.__version__, numpy=np.__version__, frames=len(trajectory),
                          tcp_position_rmse_m=float(np.sqrt(np.mean(np.sum((aligned-trajectory[:, 1:])**2, axis=1)))))))


if __name__ == "__main__":
    parser = arguments()
    parser.add_argument("--out", type=Path, required=True)
    demo(parser.parse_args())
