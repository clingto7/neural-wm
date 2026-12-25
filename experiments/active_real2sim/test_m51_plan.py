import json
import os
import tempfile
import unittest
from pathlib import Path

import m51_plan as plan


class Plan(unittest.TestCase):
    def test_lock_is_private_instance_free_and_tamper_evident(self):
        with tempfile.TemporaryDirectory(dir=os.environ["D"]) as tmp:
            path = Path(tmp) / "lock"
            pin = plan.main(["lock", str(path), os.environ["M4_PANDA"]])
            data = json.loads(path.read_bytes())
            self.assertEqual(data["objects"], 100)
            self.assertNotIn("notched", path.read_text())
            with self.assertRaises(FileExistsError):
                plan.main(["lock", str(path), os.environ["M4_PANDA"]])
            path.write_text("{}")
            with self.assertRaises(ValueError):
                plan.main(["dry", str(path), os.environ["M4_PANDA"], pin, tmp])

    def test_paired_object_means_keep_failures_and_ignore_retry(self):
        rows = []
        for obj, values in enumerate(([2, 4], [6, 8])):
            for seed, value in enumerate(values):
                for arm in ("pre", "post"):
                    rows.append(dict(obj=obj, seed=seed, arm=arm, retry=False,
                                     status="ok", preview=value if arm == "pre" else 1,
                                     calls=2))
        rows[-1]["status"] = "timeout"
        rows.append(dict(rows[-1], retry=True, status="ok"))
        result = plan.compare(rows, "pre", "post", ["preview"])
        self.assertEqual(result["post"]["timeout"], 1)
        self.assertEqual(result["post"]["retry"], 1)
        self.assertEqual(result["post"]["calls"], 10)
        # pre mean 5, post mean (1+1+1+100)/4
        self.assertEqual(result["preview"]["gain"], -20.75)
        self.assertEqual(result["preview"]["ci95"], [-43.5, 2.0])
        with self.assertRaises(ValueError):
            plan.compare(rows[1:], "pre", "post", ["preview"])

    def test_public_dry_run_accounts_for_all_assignments(self):
        with tempfile.TemporaryDirectory(dir=os.environ["D"]) as tmp:
            root = Path(tmp)
            args = [str(root / "lock"), os.environ["M4_PANDA"]]
            pin = plan.main(["lock", *args])
            plan.main(["dry", *args, pin, str(root / "run")])
            report = json.loads((root / "run/private.json").read_bytes())
            self.assertEqual(report["rejected"], [1500, 1500])
            self.assertEqual(report["faults"]["post"]["accident"], 1)
            self.assertEqual(report["faults"]["post"]["unattempted"], 1)
            self.assertEqual(report["faults"]["post"]["timeout"], 1)
            self.assertEqual(report["faults"]["post"]["retry"], 1)
            primary = report["method/30000/pre-post"]
            self.assertEqual(primary["post"]["ok"], 6)
            self.assertIn("property", primary)
            self.assertIn("regret", primary)
            self.assertIn("motion", primary)
            equal = report["equal/30000/pre-post"]
            self.assertEqual(equal["post"]["calls"], 192)
            self.assertEqual(equal["pre"]["calls"], 192)

    def test_links_do_not_credit_an_improved_forecast_as_a_better_decision(self):
        rows = [dict(obj=1, seed=17, arm=arm, status="ok", retry=False,
                     calls=1, contact_ms=1000, fit_s=.125, property=p, preview=y, regret=r)
                for arm, p, y, r in [("pre", 20, 10, 5), ("post", 10, 8, 6)]]
        report = plan.compare(rows, "pre", "post", ["property", "preview", "regret"])
        self.assertEqual(report["property_to_preview"], "concordant")
        self.assertEqual(report["preview_to_regret"], "discordant")
        self.assertEqual(report["post"]["contact_ms"], 1000)

    def test_inventory_requires_distinct_eligible_unseen_objects_in_each_family(self):
        def item(i):
            return dict(kind="mesh" if i < 50 else "procedural", identity=str(i),
                        geometry=f"{i:064x}", eligible=True, unseen=True)
        inventory = list(map(item, range(100)))
        self.assertTrue(plan.readiness(inventory, [])["ready"])
        inventory[0]["eligible"] = False
        inventory[1]["unseen"] = False
        inventory[52]["geometry"] = inventory[51]["geometry"]
        inventory[53]["identity"] = inventory[54]["identity"]
        inventory.extend([dict(item(3), seed=i) for i in range(100)])
        result = plan.readiness(inventory, [item(2)])
        self.assertFalse(result["ready"])
        self.assertEqual(result["missing"], dict(mesh=3, procedural=2))

    def test_collision_proxy_cannot_supply_an_extra_mesh(self):
        rows = [dict(kind="mesh", identity=name, geometry=f"{i:064x}",
                     eligible=True, unseen=True)
                for i, name in enumerate(["plate/model.obj", "plate/plate_col.obj"])]
        self.assertEqual(plan.readiness(rows, [])["counts"]["mesh"], 1)

    def test_distinct_meshes_can_share_a_source_directory(self):
        rows = [dict(kind="mesh", identity="source/" + name, geometry=f"{i:064x}",
                     eligible=True, unseen=True)
                for i, name in enumerate(["cup.obj", "plate.obj", "cup_col.obj"])]
        self.assertEqual(plan.readiness(rows, [])["counts"]["mesh"], 2)
        self.assertEqual(plan.readiness(rows, rows[:1])["counts"]["mesh"], 1)
