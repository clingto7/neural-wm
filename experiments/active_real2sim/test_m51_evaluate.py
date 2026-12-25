import unittest

from shapely.geometry import box

import m51_evaluate as ev


class Evaluation(unittest.TestCase):
    def test_display_is_independent_of_collision(self):
        import m51_visual
        world = dict(boxes_m=[[0, 0, 0, .1, .1, .01]], rgb=[0, 0, 0],
                     display_m=[[0, 0, 0, .05, .1, .02]])
        self.assertAlmostEqual(ev._shape(dict(world=world)).area, .005)
        self.assertEqual({v[2] for v in m51_visual.build(world)["local"]}, {.02})

    def test_paired_planar_errors(self):
        shape = box(-.01, -.01, .01, .01)
        actual = [[0, 0, 0], [0, 0, 0]]
        result = ev.errors([[0, 0, 0], [.02, 0, 3.141592653589793]], actual,
                           shape, shape)
        self.assertAlmostEqual(result["final_mm"], 20)
        self.assertAlmostEqual(result["trajectory_rms_mm"], 14.14213562)
        self.assertAlmostEqual(result["yaw_deg"], 180)
        self.assertAlmostEqual(result["silhouette_loss"], 1)
        with self.assertRaises(ValueError):
            ev.errors(actual[:1], actual, shape, shape)

    def test_public_reset_and_frozen_identity(self):
        import os
        import tempfile
        from pathlib import Path
        panda = Path(os.environ["M4_PANDA"])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"bundle"
            pin = ev.baseline(path, "dev", panda)
            bundle = ev.bind(path, pin, "dev", panda)
            with self.assertRaisesRegex(ValueError, "object"):
                ev.bind(path, pin, "surrogate", panda)
            case = ev.suite()["cases"][4]
            obs = ev.observe("dev", case["initial"], panda)
            prediction = ev.preview(bundle, 0, obs, case["commands"])
            self.assertEqual(len(prediction["poses"]), 280)
            x, y, angle = prediction["reset"]
            self.assertAlmostEqual(x, -.01, delta=.01)
            self.assertAlmostEqual(y, .012, delta=.01)
            base = ev.preview(bundle, 0, ev.observe("dev", (0, 0, 0), panda), [])
            import math
            self.assertAlmostEqual(math.remainder(angle-base["reset"][2], 2*math.pi), .4, delta=.16)
            for key in ("motion", "truth", "score", "stop", "update"):
                with self.assertRaises(ValueError):
                    ev.preview(bundle, 0, {**obs, key: True}, case["commands"])

    def test_seal_rejects_feedback_and_early_stop(self):
        from pathlib import Path
        import tempfile
        import json
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"predictions.json"
            pin = ev.seal_predictions(path, [{"poses": [[0, 0, 0]]}])
            self.assertEqual(len(ev.read_predictions(path, pin)), 1)
            for changed in ([], [{"poses": [[0, 0, 0]], "update": 1}], [{"stop": True}]):
                path.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    ev.read_predictions(path, pin)

    def test_fixed_schedule_cannot_consume_scores(self):
        plan = {key: ("bundle", "pin") for key in ("dev", "surrogate")}
        for payload in ({"stop": True}, {"update": {"final_mm": 1}}, {"score": 0}):
            with self.assertRaises(ValueError):
                ev.schedule({**plan, **payload})
        with self.assertRaises(ValueError):
            ev.schedule({"dev": plan["dev"]})
        self.assertEqual(len(ev.schedule(plan)), 16)

    def test_paired_run(self):
        import json
        import os
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)/"run"
            ev.main([os.environ["M4_PANDA"], str(out)])
            report = json.loads((out/"report.json").read_text())
            rows = report["rows"]
            sealed = ev.read_predictions(out/"predictions.json", report["seal"])
            self.assertEqual(len(sealed), 16)
            self.assertEqual(len(rows), 16)
            self.assertEqual([r["direct_frames"] for r in rows[:8]],
                             [431, 391, 614, 411, 351, 1169, 0, 0])
            for row in rows:
                if row["stratum"] == "rejection":
                    self.assertEqual(row["status"], "failed")
                    self.assertNotIn("preview", row)
                else:
                    self.assertEqual(set(row["preview"]), set(row["replay"]))
                    self.assertIn("silhouette_loss", row["replay"])
                    self.assertEqual(row["status"] == "no_contact", row["stratum"] == "miss")

    def test_local_yaw_frame(self):
        shape = box(-1, -1, 1, 1)
        result = ev.errors([[0, 0, 1.2]], [[0, 0, .3]], shape, shape, yaw_offset=.9)
        self.assertAlmostEqual(result["yaw_deg"], 0)
