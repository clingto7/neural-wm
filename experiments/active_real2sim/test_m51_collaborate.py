import os
import unittest
import json
from pathlib import Path

import m51_collaborate as collab


class Collaboration(unittest.TestCase):
    @unittest.skipUnless(os.getenv("M51_81"), "requires public capture and authored hypothesis")
    def test_preview(self):
        root = Path(os.environ["M51_81"])
        scene = json.loads((root/"capture24/public/scene.json").read_text())
        hypothesis = json.loads((root/"hypothesis.json").read_text())
        proposal = collab.propose(scene, os.environ["M4_PANDA"], hypothesis)
        public = json.loads(json.dumps(proposal.shortlist, allow_nan=False))
        self.assertEqual(public["hypothesis"], hypothesis)
        self.assertEqual(public["frame"], 0)
        self.assertEqual(public["scene_sha256"], collab.digest(scene))
        self.assertEqual(len(public["rows"]), 4)
        self.assertNotIn("actual", public)
        self.assertNotIn("failure", public["rows"][public["index"]])

    def test_abstain_without_station(self):
        proposal = collab.Proposal({}, {"rows": [], "budget_ticks": 5600}, {}, [])
        decision = dict(index=None, reason="test abstention")
        result = collab.resolve(None, proposal, decision)
        self.assertEqual(result["frame"], 0)
        self.assertEqual(result["decision"], decision)

    def test_invalid_reviews_never_reach_station(self):
        proposal = collab.Proposal({}, {"rows": [{"failure": "unsafe"}],
                                        "budget_ticks": 5600}, {}, [])
        for i in [True, -1, 0, 1, "0"]:
            with self.subTest(i=i), self.assertRaises(ValueError):
                collab.resolve(None, proposal, dict(index=i, reason="test"))
        with self.assertRaises(ValueError):
            collab.resolve(None, proposal, dict(index=None, reason=" "))

    def test_execution_requires_same_reset(self):
        from io import StringIO
        from target_client import TargetClient
        client = TargetClient(StringIO('{"version":"m5.1"}\n{"frame":1}\n'), StringIO())
        proposal = collab.Proposal({}, {"rows": [{}], "budget_ticks": 5600}, {}, [])
        with self.assertRaises(ValueError):
            collab.resolve(client, proposal, dict(index=0, reason="test"))
        self.assertNotIn("trajectory", client.requests.getvalue())

    @unittest.skipUnless(os.getenv("M51_RESULT"), "requires reviewed trial")
    def test_trial(self):
        root = Path(os.environ["M51_RESULT"])
        result = json.loads((root/"result.json").read_text())
        decision = json.loads((root/"decision.json").read_text())
        self.assertEqual(result["decision"], decision)
        if decision["index"] is None:
            self.assertEqual(result["frame"], 0)
            self.assertNotIn("replies", result)
            return
        self.assertEqual(result["frame"], 5600)
        reviewed = json.loads((root/"shortlist.json").read_text())
        scene = json.loads((root/"capture24/public/scene.json").read_text())
        self.assertEqual(result["scene_sha256"], collab.digest(scene))
        self.assertEqual(result["reviewed_sha256"], collab.digest(reviewed))
        self.assertEqual(result["actions"], reviewed["rows"][decision["index"]]["actions"])
        self.assertEqual([r["through"] for r in result["replies"]], [1800, 3600, 5200, 5600])
        self.assertEqual(result["selected"], min(result["first_m"], key=result["first_m"].get))
        self.assertEqual(set(result["next_m"]), {"base", "alternative"})

    def test_bad_friction_before_rendering(self):
        example = Path(__file__).parent/"m51_examples/collaborate/hypothesis.json"
        h = json.loads(example.read_text())
        for mu in [True, "1", float("nan"), 0, -1, 11, h["alternative_mu"]]:
            with self.subTest(mu=mu), self.assertRaises(ValueError):
                collab.propose({}, None, dict(h, base_mu=mu))

    def test_changed_candidates_rejected_before_io(self):
        public = {"rows": [{"actions": []}], "budget_ticks": 5600}
        proposal = collab.Proposal({}, public, {}, [])
        public["rows"][0]["actions"].append({})
        with self.assertRaises(ValueError):
            collab.resolve(None, proposal, dict(index=0, reason="test"))
