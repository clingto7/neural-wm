import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from m22_sensors import raw
import m51_scene as scene


def frame(turn=0):
    mask = np.zeros((100, 100), bool)
    mask[30:50, 55:60] = True
    mask[45:50, 55:75] = True
    mask = np.rot90(mask, turn)
    depth = np.ones(mask.shape, "<f4")
    depth[mask] = .96
    rgb = np.zeros((*mask.shape, 3), "u1")
    rgb[mask, turn] = 180
    pose = np.diag([1., -1., -1., 1.])
    pose[2, 3] = 1
    return dict(frame=0, encoder=dict(time_s=0, joint_rad=[-.133,-.077,-.194,-2.327,-.019,2.252,.471]),
                top=dict(time_s=0, depth_m=raw(depth), rgb=raw(rgb),
                         K=[[200,0,50],[0,200,50],[0,0,1]], world_T_camera=pose.tolist()))


@unittest.skipUnless(Path(os.environ.get("M4_PANDA", "")).is_file(), "provide M4_PANDA")
class SceneTest(unittest.TestCase):
    def test_rotated_notch_and_color(self):
        for turn in (0, 1):
            saved = scene.estimate(frame(turn))
            w = saved["world"]
            self.assertEqual(w["rgb"], [180,0,0] if not turn else [0,180,0])
            self.assertEqual(w["object_pixels"], 175)
            for x, y, solid in ((.035,.07,True), (.09,.07,False), (.09,.01,True)):
                if turn:
                    x, y = -y, x
                point = np.array([x,y,.02]) - w["origin_m"]
                self.assertEqual(any(np.all(point >= b[:3]) and np.all(point <= b[3:])
                                     for b in w["boxes_m"]), solid)

    def test_bad_registration_and_missing_object(self):
        for fault in ("time", "intrinsics", "empty"):
            obs = frame()
            if fault == "time":
                obs["encoder"]["time_s"] = .1
            elif fault == "intrinsics":
                obs["top"]["K"][0][0] = -1
            else:
                obs["top"]["depth_m"] = raw(np.ones((100,100), "<f4"))
            with self.assertRaisesRegex(ValueError, "registration|segmentation"):
                scene.estimate(obs)

    def test_world_contacts_and_reset(self):
        from m4_world import World

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"world"
            saved = scene.estimate(frame())
            scene.export(saved, os.environ["M4_PANDA"], out)
            world = World(out)
            initial = world.data.qpos.copy()
            np.testing.assert_allclose(initial[:7], saved["world"]["joint_rad"])
            for i, b in enumerate(saved["world"]["boxes_m"]):
                g = world.model.geom(f"solid_{i}")
                np.testing.assert_allclose(g.rgba[:3], [180/255,0,0])
                np.testing.assert_allclose(world.data.geom(g.id).xpos,
                                           initial[7:10]+np.mean(np.reshape(b,(2,3)), axis=0))
            world.system0.submit(dict(op="trajectory", level="L0",
                                      points=[dict(frame=100, target=initial[:7].tolist())]))
            world.system0.tick(lambda *_: None)
            self.assertTrue(any(world.model.geom("table").id in c.geom for c in world.data.contact))
            world.reset()
            self.assertFalse(world.system0.pending)
            np.testing.assert_array_equal(world.data.qpos, initial)

    def test_alignment_and_tall_foreground(self):
        for axis in (0, 2):
            obs = frame()
            pose = np.asarray(obs["top"]["world_T_camera"])
            i, j = (axis+1)%3, (axis+2)%3
            pose[[i,j], :3] = np.array([[0,-1],[1,0]]) @ pose[[i,j], :3]
            obs["top"]["world_T_camera"] = pose.tolist()
            with self.assertRaisesRegex(ValueError, "registration"):
                scene.estimate(obs)
        obs = frame()
        depth = np.ones((100,100), "<f4")
        depth[30:50,55:75] = .82
        obs["top"]["depth_m"] = raw(depth)
        self.assertAlmostEqual(scene.estimate(obs)["world"]["boxes_m"][0][-1], .18, places=5)

    def test_isolated_replay(self):
        import json
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"world"
            scene.export(scene.estimate(frame()), os.environ["M4_PANDA"], out)
            actions = Path(tmp)/"actions.json"
            actions.write_text(json.dumps(scene.probe(scene.estimate(frame()))))
            result = subprocess.check_output([sys.executable, "-B", "m51_scene.py",
                                              "replay", out, actions])
            self.assertGreater(json.loads(result)["tip_frames"], 0)

    def test_touching_silhouettes_at_discontinuous_depth(self):
        obs = frame()
        depth = np.ones((100, 100), "<f4")
        depth[30:50,55:75] = .95
        depth[50:70,55:75] = .80
        obs["top"]["depth_m"] = raw(depth)
        with self.assertRaisesRegex(ValueError, "segmentation: 2"):
            scene.estimate(obs)
