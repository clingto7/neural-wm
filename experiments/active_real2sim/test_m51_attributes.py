import os
from pathlib import Path
import tempfile
import unittest

import mujoco as mj

import m32
import m51_params
from m4_world import World
import m51_attributes as attributes


class Attributes(unittest.TestCase):
    def setUp(self):
        world = dict(version="m31-rgbd-2", origin_m=[0, 0, 0],
                     boxes_m=[[-.05, -.04, 0, 0, .04, .04], [0, -.04, 0, .05, .04, .04]],
                     table=dict(schema="m51-table-1", support_m=[-.3, .3, -.3, .3], top_m=0),
                     joint_rad=[0, -.4, 0, -2, 0, 1.6, .7], rgb=[100]*3)
        self.base = m51_params.initialize(world, mass=.2, opened=list(m32.NAMES))
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory()))/"world"

    def build(self, **changes):
        attributes.export(self.base, os.environ["M4_PANDA"], self.path, **changes)
        return World(self.path)

    def test_registration(self):
        world = self.build(x_m=.01)
        self.assertAlmostEqual(world.data.qpos[7], .01)
        self.assertEqual(self.base["world"]["origin_m"][0], 0)

    def test_lower_support_starts_in_free_fall(self):
        world = self.build(top_m=-.005)
        mj.mj_step(world.model, world.data)
        self.assertLess(world.data.qvel[9], -.009)

    def test_local_collision_preserves_appearance_and_mass(self):
        world = self.build(y_scale={1: 1.5})
        self.assertAlmostEqual(world.model.geom("solid_1").size[1], .06)
        self.assertAlmostEqual(world.model.geom("visual_1").size[1], .04)
        self.assertAlmostEqual(world.model.geom("solid_0").size[1], .04)
        self.assertEqual(world.saved["belief"], self.base["belief"])

    def test_composite_inertia_about_new_center(self):
        body = self.build(masses_kg=[.05, .15]).model.body("estimate")
        self.assertAlmostEqual(body.mass[0], .2)
        self.assertAlmostEqual(body.ipos[0], .0125)
        self.assertAlmostEqual(sum(body.inertia), 2*.2*((.05**2+.08**2+.04**2)/12
                                                       + .25*.75*.05**2))

    def test_patch_only_selected_partner_and_box(self):
        model = self.build(table_mu={1: .08}).model
        for a, b, friction in zip(model.pair_geom1, model.pair_geom2, model.pair_friction):
            pair = {model.geom(a).name, model.geom(b).name}
            expected = .08 if pair == {"table", "solid_1"} else .5
            self.assertEqual(list(friction[:2]), [expected]*2)

    def test_invalid_proposal_leaves_baseline_replayable(self):
        for proposal in [dict(table_mu={2: .4}), dict(y_scale={-1: 1}),
                         dict(masses_kg=[.1]), dict(top_m=.01), dict(x_m=True),
                         dict(table_mu={0: 0}), dict(y_scale=False)]:
            with self.subTest(proposal=proposal), self.assertRaises(ValueError):
                self.build(**proposal)
            self.assertFalse(self.path.exists())
        self.assertEqual(self.build().saved, self.base)

    def test_partition_respects_frozen_contact_and_bounds(self):
        self.base["belief"]["opened"].remove("table_friction")
        with self.assertRaises(ValueError):
            self.build(table_mu={0: .1})
        self.base["belief"]["opened"].append("table_friction")
        self.base["belief"]["bounds"]["table_friction"] = [.2, .8]
        with self.assertRaises(ValueError):
            self.build(table_mu={0: .1})
