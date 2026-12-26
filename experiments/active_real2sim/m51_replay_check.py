"""Local dev evaluator. Only public sense packets enter reconstruction."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import mujoco as mj
import numpy as np

import m51_replay as replay
import m51_scene
import m51_views
from target_client import TargetClient


def capture(directory, *, keep_video=False, commands=None):
    root = Path(directory).resolve()
    root.mkdir()
    panda = os.environ["M4_PANDA"]
    cmd = [sys.executable, "-B", str(Path(__file__).with_name("m5_station.py").resolve()),
           "--panda", panda, "--version", "m5.1", "--profile", "B", "--split", "dev",
           "--seed", "24", "--audit", str(root/"private.audit")]
    with (root/"station.log").open("x") as log, subprocess.Popen(
            cmd, cwd=root, stdin=-1, stdout=-1, stderr=log, text=True) as proc:
        try:
            client = TargetClient(proc.stdout, proc.stdin)
            if client.call("capabilities")["version"] != "m5.1":
                raise ValueError("wrong station")
            rows = [client.call("sense")]
            saved = m51_scene.estimate(rows[0], panda)
            actions = m51_scene.probe(saved) if commands is None else commands
            receipts = []
            for action in actions:
                reply = client.call(**action)
                if not reply.get("ok"):
                    raise ValueError(reply)
                receipts.append(dict(before=rows[-1]["frame"], request=action, reply=reply))
                deadline = time.monotonic()+10
                while rows[-1]["frame"] < action["points"][-1]["frame"]:
                    time.sleep(.009)
                    row = client.call("sense")
                    if "frame" not in row or time.monotonic() > deadline:
                        raise RuntimeError(row.get("reason", "incomplete sweep"))
                    rows.append(row)
        finally:
            proc.stdin.close()
            proc.stdout.read()
            if proc.wait():
                raise RuntimeError("station failed")
    aligned = m51_views.align(rows)
    if keep_video:
        video = []
        for row in rows:
            if "top" in row and (not video or row["top"]["time_s"] != video[-1]["top"]["time_s"]):
                video.append(dict(frame=row["frame"], top=row["top"]))
        (root/"top.json").write_text(json.dumps(video, allow_nan=False))
    # Keep sparse captures for diagnosis. Check FK at measured ticks only.
    ticks = [round(r["encoder"]["time_s"]*1000) for r in rows]
    longest = int(max(np.diff(ticks)))
    path = replay.motion(rows, panda, max_gap_ms=longest)
    errors = []
    for row in rows:
        enc = row["encoder"]
        pose = path.pose[round(enc["time_s"]*1000)]
        matrix = np.eye(4)
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, pose[3:])
        matrix[:3, :3] = rot.reshape(3, 3)
        matrix[:3, 3] = pose[:3]
        errors.append(np.max(np.abs(matrix-enc.pop("world_T_tcp"))))
    result = dict(receipts=receipts, longest_ms=longest, saved=saved, actions=actions, aligned=aligned, fk_max_abs=max(errors),
                  rows=[dict(frame=r["frame"], encoder=r["encoder"]) for r in rows])
    (root/"public.json").write_text(json.dumps(result, allow_nan=False))
    return result


def limit_memory():
    """Stop this macOS evaluator if peak RSS passes 2 GiB."""
    import resource
    import threading

    def monitor():
        while True:
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 2*1024**3:
                os._exit(137)
            time.sleep(.1)
    threading.Thread(target=monitor, daemon=True).start()


def verify(filename):
    import resource
    limit_memory()
    import jax

    data = json.loads(Path(filename).read_text())
    saved = data["saved"]
    path = replay.motion(data["rows"], os.environ["M4_PANDA"])
    result = dict(frames=len(path.velocity), gaps=len(path.gaps),
                  longest_ms=max((b-a for a,b in path.gaps), default=0),
                  boxes=len(saved["world"]["boxes_m"]), fk_max_abs=data["fk_max_abs"])
    full = replay.model(saved, full=True)
    proxy = replay.model(saved)
    mu = saved["belief"]["values"]["table_friction"]
    rollout = replay.mjx_replay(proxy, path)

    def measure(name, run):
        times = []
        for i in range(2):
            t = time.perf_counter()
            q, hit = map(np.asarray, run())
            times.append(time.perf_counter()-t)
            if not np.isfinite(q).all():
                raise ValueError("invalid or outside support")
            if not i:
                first = q.copy(), hit.copy()
        switches = np.flatnonzero(np.diff(hit, prepend=False))
        uncertain = [(a, b) for a, b in path.gaps if np.any((a < switches) & (switches < b))]
        result[name] = dict(switch_gaps=uncertain, seconds=times, switches=switches.tolist(), contacts=int(hit.sum()),
                            repeat=np.array_equal(first[0], q) and np.array_equal(first[1], hit))
        return q

    a = measure("full", lambda: replay.native(full, path))
    b = measure("proxy", lambda: replay.native(proxy, path))
    c = measure("mjx", lambda: rollout(mu))
    for label, u, v in (("geometry", a, b), ("solver", b, c)):
        dist = np.linalg.norm(u[:, :3]-v[:, :3], axis=1)
        dot = np.abs((u[:, 3:]*v[:, 3:]).sum(axis=1))
        result[label] = dict(rms_m=np.sqrt(np.mean(dist**2)), max_m=dist.max(),
                             max_rad=2*np.arccos(np.clip(dot.min(), 0, 1)))
    t = time.perf_counter()
    _, (grad, _) = jax.jvp(rollout, (mu,), (1.,))
    grad = np.asarray(grad)
    if not np.isfinite(grad).all():
        raise ValueError("invalid JVP")
    result.update(jvp_s=time.perf_counter()-t, final_dxyz_dmu=grad[-1,:3].tolist(),
                  peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(json.dumps(result, allow_nan=False), flush=True)
    return result
