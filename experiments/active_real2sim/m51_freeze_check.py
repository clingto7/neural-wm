"""Development evaluator, public capture and offline replay in separate processes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from m51_freeze import freeze, load
import m51_scene
from target_client import TargetClient


def capture():
    client = TargetClient(sys.stdin, sys.stdout)
    history = []

    def call(op, **fields):
        reply = client.call(op, **fields)
        history.append(dict(request=dict(op=op, **fields), reply=reply))
        return reply

    assert call("capabilities")["version"] == "m5.1"
    obs = call("sense")
    worlds = [m51_scene.estimate(obs, mass=m) for m in (.25, .4)]
    q = obs["encoder"]["joint_rad"].copy()
    q[0] -= .03
    ack = call("trajectory", level="L0", points=[dict(frame=180, target=q)])
    assert ack["ok"]
    time.sleep(.4)
    after = call("sense")
    assert after["frame"] == 180
    notes = dict(revision="m5.1 B / #67 9f8f234", prior="uniform density, 0.25/0.4 kg; "
                 "table/tool friction 0.5, zero restitution",
                 evidence="frame 0 top RGB-D and encoder; L0 and frame 180 archived only",
                 uncertainty="mass alternatives, no probability weights",
                 validation="compiled both, initial penetration check only; no fitting",
                 limitations="single extrusion, occlusion, static initial state")
    sha = freeze("bundle", worlds, history, notes, programs=[__file__])
    Path("sha256").write_text(sha)
    task = client.call("end_exploration", snapshot_sha256=sha)
    assert task["phase"] == "development"


def replay():
    bundle = load("bundle", Path("sha256").read_text())
    assert len(bundle) == 2 and bundle.history[-1]["reply"]["frame"] == 180
    for i in range(len(bundle)):
        world = bundle.world(i)
        actions = m51_scene.probe(world.saved)
        for action in actions:
            world.system0.submit(action)
            while world.system0.pending:
                world.system0.tick(lambda *_: None)
        out = bundle.export_cousin(f"cousin-{i}", i)
        result = m51_scene.replay(out, actions)
        assert result.pop("qpos") == world.data.qpos.tolist()
        assert result["frame"] == 5400 and result["tip_frames"] > 0
        world.reset()
        assert world.system0.frame == 0 and not world.system0.pending
        print(json.dumps(dict(index=i, kg=world.saved["belief"]["values"]["mass"], **result)))


def check(root):
    root.mkdir()
    station = [sys.executable, "-B", str(Path("m5_station.py").resolve()), "--version", "m5.1",
               "--profile", "B", "--split", "dev", "--seed", "91", "--panda",
               os.environ["M4_PANDA"], "--audit", "station.audit"]
    with (root/"station.log").open("x") as log:
        with subprocess.Popen(station, cwd=root, stdin=-1, stdout=-1, stderr=log) as proc:
            try:
                subprocess.run([sys.executable, "-B", __file__, "capture"], cwd=root,
                               stdin=proc.stdout, stdout=proc.stdin, check=True, timeout=60)
            finally:
                proc.stdin.close()
                proc.stdout.read()
        if proc.returncode:
            raise RuntimeError("station failed")
    load(root/"bundle", (root/"sha256").read_text())
    subprocess.run([sys.executable, "-B", "bundle/source/m51_freeze_check.py", "replay"],
                   cwd=root, env={"TMPDIR": str(root)}, check=True, timeout=60)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "capture":
        capture()
    elif mode == "replay":
        replay()
    else:
        check(Path(mode).resolve())
