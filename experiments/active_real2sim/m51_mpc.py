"""Compile a local response model per #83 member before seeing formal goals."""
import json
from math import hypot
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from m4_package import deploy, freeze
from m4_sandbox import probe
from target_client import TargetClient


def compile_models(root, sha):
    from m51_freeze import load

    bundle = load(root, sha)
    models = []
    for index in range(len(bundle)):
        world = bundle.world(index)
        try:
            scene = world.saved["world"]
            if index and scene != reference:
                raise ValueError("paired geometry required")
            reference = scene
            x, y, z = scene["origin_m"]
            boxes = scene["boxes_m"]
            radius = max(hypot(i, j) for b in boxes for i in (b[0], b[3])
                         for j in (b[1], b[4]))
            low = max(.029, z + .03)
            commands = [-.025, .02, .065]
            motion = []
            for end in commands:
                world.reset()
                for frame, offset, height in ((1800, -radius-.03, .19),
                                              (3600, -radius-.03, low),
                                              (5400, end, low)):
                    point = dict(frame=frame, target=[x, y+offset, height, 0, 1, 0, 0])
                    world.system0.submit(dict(op="trajectory", level="L1", points=[point]))
                    while world.system0.pending:
                        world.system0.tick(lambda *_: None)
                if any(w.number for w in world.data.warning):
                    raise ValueError("unstable estimate")
                motion.append(float(world.data.qpos[8]-y))
            models.append(dict(member=index, bundle=sha, commands_m=commands, motion_m=motion,
                               ticks=len(commands)*world.system0.frame, low_m=low,
                               top_m=z+boxes[0][5], radius_m=radius))
        finally:
            world.close()
    return models


def package(folder, model):
    folder.mkdir()
    src = folder/"src"
    src.mkdir()
    shutil.copyfile(Path(__file__).with_name("m51_mpc_policy.py"), src/"policy.py")
    (src/"world").write_text(json.dumps(model, allow_nan=False))
    (src/"policy.json").write_text(json.dumps(dict(entry="policy.py", permissions=["L1"],
        feedback="closed_loop", agent=None, dependencies={})))
    return freeze(src, folder/"policy.zip")


def session(folder, tag, sha, seed):
    cmd = [sys.executable, "-B", str(Path(__file__).resolve().with_name("m5_station.py")),
           "--version", "m5.1", "--panda", os.environ["M4_PANDA"], "--seed", str(seed),
           "--split", "dev", "--mode", "numeric", "--task", "region", "--profile", "B",
           "--budget-s", "8", "--audit", "audit"]
    with (folder/"actions").open("x") as log, subprocess.Popen(
            cmd, cwd=folder, stdin=-1, stdout=-1, text=True) as proc:
        try:
            client = TargetClient(proc.stdout, proc.stdin)
            task = client.call("end_exploration", snapshot_sha256=sha)
            for retry in (None, None, 0):
                try:
                    deploy(client, folder/"policy.zip", tag, task, isolated=True, retry=retry,
                           record=lambda row: print(json.dumps(row), file=log, flush=True))
                except RuntimeError as exc:
                    # P0 already ends the attempt. Keep the score and continue the schedule.
                    if str(exc) != "station rejected command or attempt expired":
                        raise
                    print(exc, file=sys.stderr)
        finally:
            proc.stdin.close()
            proc.stdout.read()
            if proc.wait():
                raise RuntimeError("station failed")


def evaluate(folder, tag, member):
    events, scores = [], []
    with (folder/"audit").open() as stream:
        for line in stream:
            row = json.loads(line)
            if "evaluation" in row:
                scores.append(row["evaluation"])
            if "lifecycle" in row and row["lifecycle"]["event"] != "tick":
                events.append(row["lifecycle"])

    def select(kind):
        return [r for r in events if r["event"] == kind]

    actions = [json.loads(line) for line in (folder/"actions").read_text().splitlines()]
    results = []
    for i, (score, sample, reset, start, end, clock) in enumerate(zip(
            scores, select("sample"), select("reset"), select("deploy"),
            select("end_attempt"), select("clock"), strict=True), 1):
        binding = start["binding"]
        if binding["policy"] != tag or binding["tools"] != "m4-mac-stdlib-v1":
            raise ValueError("unbound deployment")
        rows = [r for r in actions if r["attempt"] == i]
        diag = [r.get("diagnostics", {}) for r in rows]
        decisions = [d["decision"] for d in diag if d.get("decision")]
        tcp = [d["sensed_tcp_m"] for d in diag if "sensed_tcp_m" in d]
        targets = [r["action"]["points"][0]["target"][:3] for r in rows
                   if r["action"]["op"] == "trajectory"]
        drift = clock["wall_s"]-end["frame"]*.001
        results.append(dict(**score, member=member, policy=tag, initial=sample["initial"],
            goal=reset["goal"], frame=end["frame"], reason=end["reason"],
            contact_ticks=end["contact_ticks"], wall_s=clock["wall_s"],
            drift_s=drift, clock_ok=abs(drift) <= .25 and clock["target_s"] > 0,
            peak_lag_s=clock["peak_lag_s"], trajectory_latency_s=[
                r["decision_s"] for r in rows if r["action"]["op"] == "trajectory"],
            candidates=[d["candidates"] for d in decisions],
            tcp_error_m=[hypot(*(a-b for a, b in zip(p, q))) for p, q in zip(targets, tcp[1:])]))
    if [(r["case"], r["trial"]) for r in results] != [(0, 1), (1, 1), (0, 2)]:
        raise ValueError("incomplete trials")
    return results


def summarize(rows):
    first = [r for r in rows if r["trial"] == 1]
    retries = [r for r in rows if r["trial"] > 1]
    return dict(first_success_rate=sum(r["success"] for r in first)/len(first),
                first_mean_coverage=sum(r["metric"] for r in first)/len(first),
                retries=len(retries), retry_successes=sum(r["success"] for r in retries))


def run(root, sha, out, seed):
    out.mkdir()
    probe(Path(os.environ["M4_PANDA"]), Path(__file__))
    start = time.monotonic()
    models = compile_models(root, sha)
    if len(models) < 2:
        raise ValueError("need paired worlds")
    tags = [package(out/str(i), m) for i, m in enumerate(models)]
    compile_s = time.monotonic()-start
    for i, tag in enumerate(tags):
        session(out/str(i), tag, sha, seed)
    attempts, summaries = [], []
    for i, tag in enumerate(tags):
        rows = evaluate(out/str(i), tag, i)
        for a, b in zip(attempts[:3], rows):
            if any(a[k] != b[k] for k in ("initial", "goal", "half_width_m")):
                raise ValueError("unpaired tasks")
        attempts.extend(rows)
        summaries.append(summarize(rows))
    report = dict(version="m51-mpc-1", seed=seed, models=models, compile_s=compile_s,
                  attempts=attempts, summaries=summaries, station="m5.1", split="dev",
                  task="region", mode="numeric", profile="B", budget_s=8, tick_s=.001)
    (out/"paired.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]))
