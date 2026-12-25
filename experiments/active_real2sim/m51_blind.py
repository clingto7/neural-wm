"""Local development-only blind harness for the fixed M5.1 surrogate."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import m4_sandbox as sandbox
from m22_sensors import Sensors
from m22_server import PandaDevice
from m5_geometry import Fixture

import m51_heldout as held


# Zero-displacement baseline. Validate the actual stdin inside each fresh child.
PREDICTOR = b"""
import json, os, sys
from pathlib import Path

assert not os.listdir(".")
assert not ({"D", "PYTHONPATH", "M4_PANDA", "SEED", "SCORE"} & os.environ.keys())
for name in ("suite", "future", "score"):
    try:
        Path("..", name).read_bytes()
    except PermissionError:
        continue
    raise RuntimeError("private file accessible")
Path("marker").write_text("used")
p = json.load(sys.stdin)
assert len(p["initial_joint_rad"]) == 7
if "commands" in p:
    assert set(p) == {"initial_joint_rad", "commands"}
    for cmd in p["commands"]:
        assert set(cmd) == {"op", "level", "points"}
        assert cmd["op"] == "trajectory" and cmd["level"] == "L1"
        for point in cmd["points"]:
            assert set(point) == {"frame", "target"} and len(point["target"]) == 7
    n = 0
else:
    assert set(p) == {"initial_joint_rad", "motion"}
    for i, sample in enumerate(p["motion"], 1):
        assert set(sample) == {"frame", "joint_rad"}
        assert sample["frame"] == 10*i and len(sample["joint_rad"]) == 7
    n = len(p["motion"])
print(json.dumps(dict(delta_xy_m=[0, 0], samples=n)))
"""


def _binding(blob, code):
    held.open_suite(blob, hashlib.sha256(blob).hexdigest())
    if code != PREDICTOR:
        raise ValueError("only the development predictor is supported")
    return hashlib.sha256(b"blind-dry-1\0" + blob + b"\0" + code).hexdigest()


def freeze(suite, policy):
    pin = _binding(suite.read_bytes(), PREDICTOR)
    with policy.open("xb") as f:
        f.write(PREDICTOR)
    return pin


def evaluate(suite, policy, pin, panda, out):
    blob, code = suite.read_bytes(), policy.read_bytes()
    if _binding(blob, code) != pin:
        raise ValueError("frozen version mismatch")
    out.mkdir(mode=0o700)
    (out / "suite").write_bytes(blob)
    (out / "future").write_bytes(b"private future sentinel")
    (out / "score").write_bytes(b"private score sentinel")
    sandbox.probe(out / "suite", out / "future")
    sandbox.probe(out / "suite", out / "score")

    # The fixed surrogate has identical robot reset and sensor seed across cases.
    rig = Fixture(SimpleNamespace(panda=panda, seed=91, split="unseen",
                                  mesh=None, scale=1., bullet=False))
    device = PandaDevice(rig)
    try:
        initial = Sensors(device, "B", 91, ready_at_reset=True).snapshot()["encoder"]["joint_rad"]
    finally:
        device.renderer.close()

    def predict(**fields):
        with tempfile.TemporaryDirectory(dir=out) as work:
            result = sandbox.execute(work, code.decode(), dict(initial_joint_rad=initial, **fields))
        if result["status"] or result["stderr"]:
            raise RuntimeError("sandbox predictor failed: " + result["stderr"])
        return json.loads(result["stdout"])

    cases = json.loads(blob)["cases"]
    preview = [predict(commands=c["commands"]) for c in cases]
    rows = [r for r in held.replay(blob, hashlib.sha256(blob).hexdigest(), panda)
            if r["split"] == "surrogate"]
    if len(rows) != len(cases) or any(
        r.get("preview") != dict(initial_joint_rad=initial, commands=c["commands"])
        for r, c in zip(rows, cases)
    ):
        raise RuntimeError("unpaired replay")
    (out / "future").write_text(json.dumps(rows, allow_nan=False))
    sandbox.probe(out / "future", out / "score")
    motion = [predict(motion=[dict(frame=m["frame"], joint_rad=m["joint_rad"])
                              for m in r["motion"]]) for r in rows]
    audit = dict(binding=pin, preview=preview, motion=motion, rows=rows,
                 probes=["suite", "future", "score"])
    with (out / "private.json").open("x") as f:
        json.dump(audit, f, allow_nan=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True, dest="mode")
    run = modes.add_parser("run")
    for sub in (modes.add_parser("freeze"), run):
        sub.add_argument("suite", type=Path)
        sub.add_argument("policy", type=Path)
    run.add_argument("pin")
    run.add_argument("panda", type=Path)
    run.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "freeze":
        print(freeze(args.suite, args.policy))
    else:
        evaluate(args.suite, args.policy, args.pin, args.panda, args.out)


if __name__ == "__main__":
    main()
