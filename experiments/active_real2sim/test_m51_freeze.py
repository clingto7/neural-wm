import os
from pathlib import Path
import tempfile
import unittest

import m51_freeze as archive
import m51_scene
from test_m51_scene import frame


@unittest.skipUnless(os.environ.get("M4_PANDA"), "provide M4_PANDA")
class FreezeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"bundle"
        obs = frame()
        self.history = [{"request": {"op": "sense"}, "reply": obs}]
        self.saved = [m51_scene.estimate(obs, mass=m) for m in (.25, .4)]
        self.notes = dict(prior="uniform density", evidence="sense 0",
                          uncertainty="mass unknown", validation="unfitted",
                          limitations="extruded", revision="test")
        self.sha = archive.freeze(self.root, self.saved, self.history, self.notes)

    def test_round_trip(self):
        bundle = archive.load(self.root, self.sha)
        self.assertEqual(bundle.history, self.history)
        self.assertEqual(bundle.notes, self.notes)
        self.assertEqual(len(bundle), 2)
        world = bundle.world(1)
        self.assertEqual(world.saved, self.saved[1])
        self.assertAlmostEqual(world.model.body("estimate").mass[0], .4)
        world.system0.submit(dict(op="trajectory", level="L0", points=[
            dict(frame=100, target=world.data.qpos[:7].tolist())]))
        world.system0.tick(lambda *_: None)
        self.assertEqual(world.system0.frame, 1)
        world.reset()
        self.assertEqual(world.system0.frame, 0)
        self.assertFalse(world.system0.pending)

    def test_verify_all_members_before_use(self):
        with self.assertRaises(ValueError):
            archive.load(self.root, "0"*64)
        for name in ("1/manifest.json", "0/world.xml", "source/m51_scene.py", "extra"):
            path = self.root/name
            original = path.read_bytes() if path.exists() else None
            path.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                archive.load(self.root, self.sha)
            if original is None:
                path.unlink()
            else:
                path.write_bytes(original)

    def test_reject_empty_or_post_reveal_input(self):
        for worlds, history, notes in [
                ([], self.history, self.notes), (self.saved, [], self.notes),
                (self.saved, self.history, {}),
                (self.saved, [{"request": {"op": "sense"}, "reply": {"goal": 1}}], self.notes)]:
            with self.assertRaises(ValueError):
                archive.freeze(self.root, worlds, history, notes)

    def test_portable_cousin(self):
        from m4_world import World
        bundle = archive.load(self.root, self.sha)
        out = self.root.parent/"cousin"
        bundle.export_cousin(out, 1)
        self.assertEqual(World(out).saved, self.saved[1])
        self.assertEqual(archive.load(self.root, self.sha).world().saved, self.saved[0])

    def test_local_material_collision_and_display_survive_freeze(self):
        import m51_attributes
        from m4_world import World
        import numpy as np

        source = self.root.parent/"variant"
        m51_attributes.export(self.saved[0], os.environ["M4_PANDA"], source,
                              table_mu={0: .08}, y_scale={0: .75})
        variant = World(source)
        snapshot = variant.saved
        snapshot["world"]["display_m"] = snapshot["world"]["boxes_m"][:1]
        out = self.root.parent/"combined"
        pin = archive.freeze(out, [snapshot], self.history, self.notes)
        restored = archive.load(out, pin).world().model
        np.testing.assert_allclose(restored.pair_friction, variant.model.pair_friction)
        np.testing.assert_allclose(restored.geom("solid_0").size, variant.model.geom("solid_0").size)
        self.assertGreater(restored.geom("display_0").rgba[3], 0)
        self.assertEqual(restored.geom("solid_0").rgba[3], 0)
        import m51_replay
        measured = m51_replay.model(archive.load(out, pin).world().saved, full=True)
        np.testing.assert_allclose(measured.geom("solid_0").size, restored.geom("solid_0").size)
        np.testing.assert_allclose(measured.pair_friction, restored.pair_friction)
        with self.assertRaisesRegex(ValueError, "local overrides"):
            m51_replay.model(snapshot)
