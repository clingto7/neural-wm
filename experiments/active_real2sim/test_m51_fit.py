import os
import unittest

import m51_fit


class FitTest(unittest.TestCase):
    @unittest.skipUnless(os.getenv("FIT_DATA"), "public dev sweep")
    def test_video_step(self):
        result = m51_fit.fit(os.environ["FIT_DATA"])
        self.assertTrue(result["short"]["stable"])
        self.assertGreater(len(result["switches"]), 2)
        self.assertEqual(result["long"]["decision"], "reject")
        self.assertEqual(result["fallback"], "short_only")
        self.assertFalse(result["trials"][0]["accepted"])
        self.assertGreater(result["geometry"]["max_m"], 0)
        self.assertLess(result["after"], result["before"])
        self.assertNotEqual(result["saved"]["belief"]["values"]["table_friction"],
                            result["initial"])

    @unittest.skipUnless(os.getenv("FIT_DATA"), "public dev sweep")
    def test_refuse_training_intervention(self):
        with self.assertRaisesRegex(ValueError, "independent"):
            m51_fit.evaluate({}, os.environ["FIT_DATA"])

    @unittest.skipUnless(os.getenv("FIT_DATA") and os.getenv("FIT_FROZEN"), "public fixture")
    def test_refuse_relabelled_training_video(self):
        # Synthetic protocol fixture only. Never report these scores as dev evidence.
        import json
        from pathlib import Path
        import tempfile
        from m51_fit_capture import VERSION, intervention

        source = Path(os.environ["FIT_DATA"])
        data = json.loads((source/"public.json").read_text())
        data.update(intervention=VERSION, actions=intervention(data["saved"]))
        frozen = json.loads(Path(os.environ["FIT_FROZEN"]).read_text())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"public.json").write_text(json.dumps(data))
            (root/"top.json").symlink_to(source.resolve()/"top.json")
            with self.assertRaisesRegex(ValueError, "reused"):
                m51_fit.evaluate(frozen, root)

    @unittest.skipUnless(os.getenv("FIT_DEV") and os.getenv("FIT_FROZEN"), "dev intervention")
    def test_paired_metrics_do_not_mutate_snapshot(self):
        import json
        from pathlib import Path

        frozen = json.loads(Path(os.environ["FIT_FROZEN"]).read_text())
        original = json.dumps(frozen)
        metrics = m51_fit.evaluate(frozen, os.environ["FIT_DEV"])
        self.assertEqual(original, json.dumps(frozen))
        self.assertEqual(metrics["frames"], list(range(4200, 5401, 200)))
        for key in ("before", "after"):
            self.assertTrue(0 <= metrics[key]["visible_iou"] <= 1)
