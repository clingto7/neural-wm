import json
import unittest

import m51_params as params

BOX = dict(version="m31-rgbd-2", origin_m=[0, 0, 0],
           boxes_m=[[-.05, -.08, 0, .05, .08, .04]])


class Parameters(unittest.TestCase):
    def test_agent_step(self):
        start = params.initialize(BOX, mass=.2, opened=["mass"], bounds={"mass": [.1, .4]},
                                  values={"com_z": .015}, sources={"com_z": "prior"})
        result = params.update(json.loads(json.dumps(start)), {"mass": .3})
        self.assertEqual(start["belief"]["values"]["mass"], .2)
        self.assertEqual(result["belief"]["values"], dict(start["belief"]["values"], mass=.3))
        self.assertEqual(result["parameters"]["com_z"]["source"], "prior")
        self.assertEqual(result["parameters"]["com_z"]["unit"], "m")
        self.assertEqual(result["parameters"]["mass"]["identifiability"], "untested")

    def test_reject_whole_proposal_and_retry(self):
        saved = params.initialize(BOX, mass=.2, opened=["Ixy", "mass", "com_x", "Izz"],
                                  bounds={"mass": [.1, .4]})
        before = json.dumps(saved)
        for bad in ({"Ixy": .001}, {"Izz": .001}, {"mass": .5}, {"com_x": .06},
                    {"mass": True}, {"mass": float("nan")}, {"tool_friction": .7},
                    {"drag": .1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                params.update(saved, {"mass": .25, **bad})
            self.assertEqual(json.dumps(saved), before)
        retry = params.update(saved, {"mass": .25})
        retry["belief"]["bounds"]["mass"][0] = .15
        self.assertEqual(json.dumps(saved), before)

    def test_invalid_spec(self):
        for spec in (dict(sources={"drag": "prior"}), dict(opened=["mass", "mass"]),
                     dict(values={"table_friction": -.1}), dict(values={"tool_restitution": 1.1}),
                     dict(values={"com_z": -.01}), dict(values={"mass": True}),
                     dict(bounds={"mass": [0, 1]}), dict(opened=["stiffness"])):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                params.initialize(BOX, mass=.2, **{"opened": [], **spec})

    def test_solver_mapping(self):
        import mujoco as mj
        import numpy as np

        change = dict(mass=.25, com_x=.002, com_y=-.003, com_z=.018,
                      Ixx=.0004, Iyy=.0003, Izz=.0005, Ixy=.00001, Ixz=-.00002, Iyz=.00003,
                      tool_friction=.75, table_friction=.4, table_restitution=.5)
        saved = params.update(params.initialize(BOX, mass=.2, opened=list(change)), change)
        model = params.compile_model(saved)
        body = model.body("estimate")
        self.assertEqual(body.mass[0], .25)
        np.testing.assert_allclose(body.ipos, [.002, -.003, .018])
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, body.iquat)
        r = rot.reshape(3, 3)
        np.testing.assert_allclose(r @ np.diag(body.inertia) @ r.T,
                                   np.array([[40, 1, -2], [1, 30, 3], [-2, 3, 50]]) * 1e-5,
                                   atol=1e-9)
        np.testing.assert_allclose(model.pair_friction[:, :2], [[.4, .4], [.75, .75]])
        np.testing.assert_allclose(model.pair_solref, [[-2500, -21.545376], [-2500, -100]],
                                   atol=1e-5)

    def test_public_example(self):
        start, end = params.example()
        self.assertEqual(start["belief"]["values"]["mass"], .2)
        self.assertEqual(end["belief"]["values"]["mass"], .25)
        self.assertEqual(end["parameters"]["mass"]["initial"], .2)
        self.assertEqual(end["parameters"]["mass"]["source"], "synthetic proposal")
        self.assertEqual(end["parameters"]["mass"]["initial_source"], "agent")

    def test_mass_override_sets_uniform_inertia_before_freezing(self):
        saved = params.initialize(BOX, mass=.2, opened=[], values={"mass": .3})
        self.assertAlmostEqual(saved["belief"]["values"]["Ixx"], .00068)
