import json
import os
from pathlib import Path
import unittest

import m51_attribution as attribution


class Attribution(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("D"), "local #72 artifact")
    def test_only_dev_gets_pinned_fit(self):
        path = Path(os.environ["D"])/"p1-72/fit.x0QchT/frozen-v1.json"
        fit = attribution.read_fit(path)
        self.assertEqual(fit, {"before": .5, "after": .49})
        self.assertEqual(attribution.freeze_controls("dev", fit)["after"], .49)
        self.assertEqual(set(attribution.freeze_controls("surrogate", fit)), {"default", "random"})
        with self.assertRaises(ValueError):
            attribution.read_fit(Path(__file__))

    def test_detect_reversal_and_geometry_dependence(self):
        rows = {
            "estimated": {"truth": (0, 4, .1), "after": (.1, 2, .2)},
            "oracle": {"truth": (0, 1, .1), "after": (.1, 3, .1)},
        }
        report = attribution.diagnose(rows)
        self.assertEqual(report["equivalent_gain_mm"], {"after": 2})
        self.assertEqual(report["compensation_candidates"], ["after"])
        self.assertEqual(report["prediction_vs_operation"], [["after", "truth"]])

    @unittest.skipUnless(os.environ.get("M51_ATTRIBUTION"), "run CLI first")
    def test_public_matrix(self):
        out = Path(os.environ["M51_ATTRIBUTION"])
        report = json.loads((out/"report.json").read_text())
        for split, group in report["objects"].items():
            predicted = json.loads((out/f"{split}-predictions.json").read_text())
            actual = json.loads((out/f"{split}-actual.json").read_text())
            frozen = json.loads((out/"frozen.json").read_text())[split]
            for name, packets in frozen["actions"].items():
                frames = packets[-1]["points"][-1]["frame"]
                self.assertEqual(len(actual[name]["poses"])*10, frames)
            a, b = group["estimated"], group["oracle"]
            triples = {g: {k: (r["error"], r["mean_mm"], r["four"]["loss_mm"])
                           for k, r in group[g].items()} for g in ("estimated", "oracle")}
            self.assertEqual(group["diagnosis"], attribution.diagnose(triples))
            self.assertEqual(set(a), set(b))
            self.assertEqual("after" in a, split == "dev")
            self.assertAlmostEqual(a["plus30"]["mu"], 1.3*b["truth"]["mu"])
            self.assertLess(a["minus10"]["error"], a["plus30"]["error"])
            self.assertAlmostEqual(a["minus30"]["error"], 30.)
            self.assertAlmostEqual(a["plus10"]["error"], 10.)
            for key in a:
                self.assertEqual(a[key]["mu"], b[key]["mu"])
                for g in ("estimated", "oracle"):
                    row = group[g][key]
                    self.assertEqual(row["four"], attribution.choose(
                        row["four"]["predicted_mm"], row["four"]["actual_mm"]))
                    for name in actual:
                        self.assertEqual(len(predicted[g][key][name]["poses"]),
                                         len(actual[name]["poses"]))
                    self.assertEqual(row["pose"]["pairs"], 5)
                    self.assertGreater(row["rms_mm"], 0)
                    self.assertGreaterEqual(row["four"]["loss_mm"], 0)

    def test_four_way_ties(self):
        result = attribution.choose([1, 1, 3, 4], [2, 1, 3, 3])
        self.assertEqual(result["choice"], 0)
        self.assertEqual(result["loss_mm"], 1)
        self.assertEqual(result["inversion"], .1)

    def test_symmetric_perturbations_are_tied(self):
        rows = {"truth": (0., 1., 0.), "minus10": (10., 2., 0.),
                "plus10": (10.000000000000016, 1., 0.)}
        result = attribution.diagnose(dict(estimated=rows, oracle=rows))
        self.assertNotIn(["minus10", "plus10"], result["friction_vs_prediction"])
