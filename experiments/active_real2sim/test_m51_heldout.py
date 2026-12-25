import hashlib
import json
import os
import tempfile
import unittest
from functools import cache
from pathlib import Path

import m51_heldout as held


@cache
def sample():
    blob = held.seal()
    return held.replay(blob, hashlib.sha256(blob).hexdigest(), Path(os.environ["M4_PANDA"]))


class Heldout(unittest.TestCase):
    def test_partition_rejects_renames_and_reexports(self):
        dev = [("bowl", "a" * 64)]
        for other in [("cup", "a" * 64), ("bowl", "b" * 64)]:
            with self.assertRaises(ValueError):
                held.check_split(dev, [other])
        held.check_split(dev, [("cup", "b" * 64)])

    def test_only_pinned_development_cases_can_replay(self):
        blob = held.seal()
        pin = hashlib.sha256(blob).hexdigest()
        suite = held.open_suite(blob, pin)
        self.assertEqual({c["stratum"] for c in suite["cases"]},
                         {"iid", "direction", "speed", "region", "initial", "continuous",
                          "miss", "rejection"})
        with self.assertRaises(ValueError):
            held.open_suite(blob, "0" * 64)
        forged = blob.replace(b"surrogate", b"formal")
        with self.assertRaises(ValueError):
            held.open_suite(forged, hashlib.sha256(forged).hexdigest())

    def test_pair_has_separate_inputs_and_keeps_partial_failures(self):
        rows = sample()
        self.assertEqual(len(rows), 16)
        for split in ("dev", "surrogate"):
            cases = {r["stratum"]: r for r in rows if r["split"] == split}
            self.assertEqual(cases["miss"]["status"], "no_contact")
            self.assertEqual(cases["rejection"]["status"], "failed")
            self.assertEqual(cases["rejection"]["last_frame"], 1500)
            for key in ("iid", "direction", "speed", "region", "initial", "continuous"):
                row = cases[key]
                self.assertEqual(row["status"], "contact", (split, key, row.get("error")))
                self.assertGreater(len(row["direct_frames"]), 0)
                self.assertEqual(set(row["preview"]), {"initial_joint_rad", "commands"})
                self.assertEqual(set(row["motion"][0]), {"frame", "joint_rad"})
                self.assertEqual(row["motion"][-1]["frame"], row["last_frame"])
            self.assertEqual(cases["continuous"]["last_frame"], 3800)

    def test_cli_seals_once_and_exports_only_pre_execution_inputs(self):
        with tempfile.TemporaryDirectory(dir=os.environ["D"]) as tmp:
            root = Path(tmp)
            path = root / "suite"
            held.main(["seal", str(path)])
            with self.assertRaises(FileExistsError):
                held.main(["seal", str(path)])
            pin = hashlib.sha256(path.read_bytes()).hexdigest()
            held.main(["replay", str(path), pin, os.environ["M4_PANDA"], str(root / "run")])
            run = root / "run"
            preview = json.loads((run / "preview" / "08.json").read_text())
            self.assertEqual(set(preview), {"initial_joint_rad", "commands"})
            self.assertEqual(len(preview["initial_joint_rad"]), 7)
            for cmd in preview["commands"]:
                self.assertEqual(set(cmd), {"op", "level", "points"})
                self.assertEqual(set(cmd["points"][0]), {"frame", "target"})
            audit = json.loads((run / "private.json").read_text())
            self.assertEqual(audit["counts"], dict(contact=12, no_contact=2, failed=2))

    def test_public_encoder_matches_station_at_reset_and_after_motion(self):
        from types import SimpleNamespace
        from m22_sensors import Sensors
        from m22_server import PandaDevice
        from m23_trajectory import PandaPlant, Trajectories
        from m5_control import Servo
        from m5_geometry import Fixture

        panda = Path(os.environ["M4_PANDA"])
        rig = Fixture(SimpleNamespace(panda=panda, seed=24, split="dev", mesh=None,
                                      scale=1., bullet=False))
        device = PandaDevice(rig)
        try:
            sensors = Sensors(device, "B", 24, ready_at_reset=True)
            initial = sensors.snapshot()["encoder"]["joint_rad"]
            servo = Servo(Trajectories(PandaPlant(rig), 6))
            servo.submit(dict(op="trajectory", level="L1", points=[
                dict(frame=1500, target=[0, -.16, .032, 0, 1, 0, 0])]))
            for _ in range(10):
                servo.tick(lambda *_: None)
            measured = sensors.snapshot()["encoder"]["joint_rad"]
        finally:
            device.renderer.close()
        row = sample()[0]
        self.assertEqual(row["preview"]["initial_joint_rad"], initial)
        self.assertEqual(row["motion"][0], dict(frame=10, joint_rad=measured))
