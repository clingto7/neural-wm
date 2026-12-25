import json
import os
from pathlib import Path
import unittest

import m51_revision as revision


class RevisionTest(unittest.TestCase):
    def test_only_consecutive_public_errors_trigger(self):
        self.assertFalse(revision.trigger([.003, .003, .001, .003]))
        self.assertTrue(revision.trigger([.003, .003, .003, .001]))

    def test_cost_and_new_evidence_can_veto(self):
        old = [.005, .006]
        for trial, expected in [([.004999, .004], "history"),
                                ([.004, .007], "development"),
                                ([.004, .005], "accept")]:
            self.assertEqual(revision.decide(old, trial, .00001), expected)

    @unittest.skipUnless(os.getenv("REVISION_OUT"), "requires public #72 logs")
    def test_freeze_before_development(self):
        base = Path(os.environ["D"])/"p1-72"
        out = Path(os.environ["REVISION_OUT"])
        with self.assertRaises(FileNotFoundError):
            revision.run(base/"radar.u5G1Kz", out/"missing", out)
        plan = json.loads((out/"plan.json").read_text())
        self.assertEqual(plan["source"]["best"], "w2")
        self.assertEqual(plan["cost"], .00001)
        self.assertIn(plan["challenger"], ("low", "high"))
        self.assertEqual(plan["rule"], "strict_gain_after_cost_on_both")
        self.assertFalse((out/"result.json").exists())

    @unittest.skipUnless(os.getenv("REVISION_RESULT"), "requires #82 CLI output")
    def test_real_material_and_rollback(self):
        import mujoco
        from m4_world import World

        root = Path(os.environ["REVISION_RESULT"])
        result = json.loads((root/"result.json").read_text())
        self.assertEqual(result["reason"], "history")
        self.assertEqual(result["selected"], "uniform")
        self.assertAlmostEqual(result["means"]["uniform"][1], .00722323, places=7)
        self.assertEqual(len(result["development"]["low"]), 7)
        for name, expected in (("uniform", {.325}), ("low", {.325, .1625}),
                               ("high", {.325, .4875}), ("selected", {.325})):
            world = World(root/name)
            model = world.model
            pairs = {round(float(mu[0]), 5) for g, mu in
                     zip(model.pair_geom1, model.pair_friction, strict=True)
                     if g == model.geom("table").id}
            self.assertEqual(pairs, expected)
            mujoco.mj_step(model, world.data)
            world.reset()
            self.assertEqual(world.data.time, 0)
