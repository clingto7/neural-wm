import unittest
from m51_loop import Session


class Station:
    def __init__(self):
        self.frame = 0

    def call(self, op, **args):
        if op == "trajectory":
            end = args["points"][-1]["frame"]
            if end <= self.frame:
                return dict(error="invalid_request")
            start, self.frame = self.frame, end
            return dict(ok=True, frame=start, through=end, replaced=0)
        return dict(frame=self.frame)


def point(end):
    return dict(op="trajectory", level="L0", points=[dict(frame=end, target=[0]*7)])


class Loop(unittest.TestCase):
    def test_reject_then_append_until_budget(self):
        session = Session(Station(), 300)
        for end in (100, 200, 300):
            self.assertIn("error", session.call(**point(301)))
            self.assertIn("error", session.call(**point(end-100)))
            session.call(**point(end))
            self.assertEqual(session.call("sense")["frame"], end)
        self.assertEqual(session.frame, 300)
        self.assertEqual(session.discarded, 3)

    def test_prefix_and_stop(self):
        from m51_loop import explore
        client = Session(Station(), 500)
        seen = []

        def step(s):
            if s.frame == 300:
                return "stop"
            s.call(**point(s.frame+100))
            s.call("sense")

        def seal(s, reason):
            seen.append((s.frame, len(s.history), reason))
            return len(seen)

        result = explore(client, [0, 99, 100, 250, 300, 500], step, seal)
        self.assertEqual(result["snapshots"], {0:1, 99:1, 100:2, 250:3, 300:5, 500:5})
        self.assertEqual(seen[-1], (300, 6, "stop"))

    def test_interruption_never_backdates_terminal_evidence(self):
        from m51_loop import explore
        class Interrupted(Station):
            def call(self, op, **args):
                if op == "sense":
                    return dict(error="invalid_request")
                return super().call(op, **args)

        def step(s):
            s.call(**point(300))
            s.call("sense")

        result = explore(Session(Interrupted(), 500), [100, 500], step,
                         lambda s, reason: len(s.history))
        self.assertEqual(result["snapshots"], {100:0, 500:2})
        self.assertEqual(result["reason"], "interrupted")

    def test_public_freeze(self):
        import os
        if not os.getenv("M51_LOOP_RUN"):
            self.skipTest("set M51_LOOP_RUN to a new station output path")
        from m51_loop import check
        result = check(os.environ["M51_LOOP_RUN"], [0, 100, 200, 500], "smoke")
        from pathlib import Path
        import json
        root = Path(os.environ["M51_LOOP_RUN"])
        self.assertEqual(json.loads((root/"isolation.json").read_text()),
                         ["station.audit", "budgets.json", "network", "parent"])
        self.assertEqual(result["frame"], 300)
        self.assertEqual(result["reason"], "stop")
        self.assertEqual(result["task"]["phase"], "development")

    def test_continuation_from_last_segment_and_short_budget(self):
        from m51_loop import continuation
        path = [dict(op="trajectory", level="L1", points=[
            dict(frame=t, target=[x, 0, .1, 0, 1, 0, 0])
            for t, x in [(5200, .10), (5600, .11)]])]
        action = continuation(path, 5800, .006)
        self.assertEqual(action["points"][0]["frame"], 5800)
        self.assertAlmostEqual(action["points"][0]["target"][0], .113)
        self.assertEqual(path[0]["points"][-1]["target"][0], .11)

    def test_disconnect_freezes_without_retry(self):
        from m51_loop import explore
        class Lost(Station):
            def call(self, op, **args):
                super().call(op, **args)
                raise EOFError
        station = Lost()
        result = explore(Session(station, 500), [0, 100, 500],
                         lambda s: s.call(**point(300)), lambda s, r: r or "prior")
        self.assertEqual(station.frame, 300)
        self.assertEqual(result["snapshots"], {0:"prior", 100:"prior", 500:"disconnect"})

    def test_terminal_audit(self):
        from m51_loop import costs
        for reason in ("timeout", "drop", "safety"):
            audit = [dict(event="tick", frame=i, velocity_cmd_rad_s=[int(i<4)])
                     for i in range(1, 6)]
            audit.append(dict(event="end_exploration", frame=5, reason=reason, contact_ticks=2))
            self.assertEqual(costs(audit), dict(reason=reason, frame=5, contact_ticks=2,
                                              noncontact_ticks=3, motion_ticks=3))

    def test_decision_rejection_and_recovery(self):
        from m51_loop import explore
        s = Session(Station(), 500)
        choices = iter(["reject", "continue", "stop"])

        def decide(client):
            choice = next(choices)
            if choice == "continue":
                client.call(**point(300))
                client.call("sense")
            return choice

        result = explore(s, [0, 500], decide, lambda client, reason: client.frame)
        self.assertEqual((result["final"], result["reason"]), (300, "stop"))

    def test_append_evidence_orders_worlds_only_after_fresh_exposure(self):
        from m51_loop import update
        import numpy as np
        videos = {"base": np.array([[[.02]]]), "rough": np.array([[[.04]]])}
        state = dict(members={"base":1, "rough":2}, worlds=[1, 2], notes={})
        update(state, videos, np.array([[[.039]]]), 5900, 6000)
        self.assertEqual(state["worlds"], [1, 2])
        update(state, videos, np.array([[[.039]]]), 6000, 6000)
        self.assertEqual(state["worlds"], [2, 1])
        self.assertAlmostEqual(state["notes"]["errors_m"]["rough"], .001)

    def test_followup_stop_never_moves(self):
        from m51_loop import followup
        s = Session(Station(), 8000)
        s.call(**point(5600))
        s.call("sense")
        state = dict(notes=dict(decisions=[], inference_wall_s=0.))
        def stop(prompt):
            self.assertEqual(prompt["remaining"], 2400)
            return dict(action="stop", reason="low gain")

        self.assertEqual(followup(s, state, stop), "stop")
        self.assertEqual(len(s.history), 2)

    def test_short_budget_discards_initial_search(self):
        from m51_loop import collaborate
        s = Session(Station(), 5000)
        state = dict(notes={})
        self.assertEqual(collaborate(s, state, None, None), "insufficient_budget")
        self.assertFalse(s.history)
        self.assertEqual(s.discarded, 1)

    def test_followup_rejects_unscorable_endpoint(self):
        from m51_loop import followup
        s = Session(Station(), 5650)
        s.call(**point(5600))
        s.call("sense")
        state = dict(notes=dict(decisions=[], inference_wall_s=0.))
        outcome = followup(s, state, lambda prompt: dict(action="continue"))
        self.assertEqual(outcome, "insufficient_budget")
        self.assertEqual(s.discarded, 1)

    def test_intermediate_endpoint_keeps_its_own_history(self):
        from m51_loop import explore
        s = Session(Station(), 500)

        def step(client):
            for end in (100, 200, 300):
                client.call(**point(end))
                client.call("sense")
            return "stop"

        result = explore(s, [0, 100, 250, 500], step, lambda client, r: len(client.history))
        self.assertEqual(result["snapshots"], {0:0, 100:2, 250:4, 500:6})

    def test_safety_and_drop_freeze_without_retry(self):
        import tempfile
        from pathlib import Path
        import os
        from m51_loop import run
        import json
        if not os.getenv("M51_LOOP_CAPTURE"):
            self.skipTest("requires public frame-zero capture")
        scene = json.loads(Path(os.environ["M51_LOOP_CAPTURE"]).read_text())

        class Incident(Station):
            def call(self, op, **args):
                if op == "capabilities":
                    return scene["capabilities"]
                if op == "sense":
                    return scene["initial"] if not self.frame else dict(error="invalid_request")
                if op == "end_exploration":
                    return reveal
                return super().call(op, **args)

        def step(s, state):
            s.call(**point(300))
            s.call("sense")

        for reveal in (dict(error="invalid_request"), dict(phase="development")):
            with tempfile.TemporaryDirectory() as tmp:
                result = run(Incident(), Path(tmp), [0, 500], step)
                self.assertEqual(result["task"], reveal)
                self.assertEqual(result["reason"], "interrupted")
                self.assertEqual(result["final"]["through"], 300)

    def test_reviewed_continuous_replay(self):
        import json
        import os
        from pathlib import Path
        from m51_freeze import load
        if not os.getenv("M51_LOOP_REPLAY"):
            self.skipTest("requires #81 decision and two extensions")
        root = Path(os.environ["M51_LOOP_REPLAY"])
        result = json.loads((root/"result.json").read_text())
        self.assertEqual(result["task"]["phase"], "development")
        self.assertEqual(result["frame"], 6400)
        self.assertEqual(result["snapshots"]["8000"], result["final"])
        for frame in (0, 5200, 5600, 6000, 6400):
            receipt = result["snapshots"][str(frame)]
            bundle = load(root/receipt["path"], receipt["sha256"])
            self.assertEqual(bundle.notes["frame"], frame)
            self.assertTrue(all(event["reply"].get("frame", 0) <= frame
                                for event in bundle.history))
            if frame == 5200:
                self.assertNotIn("resolution", bundle.notes)
            if frame >= 5600:
                self.assertEqual(len(bundle), 2)
                self.assertEqual(bundle.notes["resolution"]["decision"]["index"], 2)
                self.assertEqual(bundle.notes["order"][0], "base")
                self.assertLess(bundle.notes["errors_m"]["base"],
                                bundle.notes["errors_m"]["alternative"])
        audit = json.loads((root/"cost.json").read_text())
        self.assertEqual(audit["frame"], result["frame"])
        self.assertGreater(audit["contact_ticks"], 0)


class ReceiptReuse(unittest.TestCase):
    def test_duplicate_path_still_checks_digest_and_time(self):
        import json
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from m51_loop import verify

        valid = dict(path="prefix-1", frame=200, through=200, sha256="a"*64)
        with tempfile.TemporaryDirectory() as tmp, patch("m51_freeze.load") as load:
            def checked_load(path, sha):
                if sha != valid["sha256"]:
                    raise ValueError("invalid digest")
                return load.return_value

            load.side_effect = checked_load
            load.return_value.notes = valid
            load.return_value.history = []
            for budget, forged in [("0", dict(valid, frame=0, through=0)),
                                   ("300", dict(valid, sha256="b"*64))]:
                snapshots = {"200": valid, budget: forged, "400": valid}
                (Path(tmp)/"result.json").write_text(json.dumps(dict(snapshots=snapshots, final=valid)))
                (Path(tmp)/"budgets.json").write_text(json.dumps(list(map(int, snapshots))))
                (Path(tmp)/"receipts.json").write_bytes((Path(tmp)/"result.json").read_bytes())
                with self.subTest(budget=budget), self.assertRaises(ValueError):
                    verify(Path(tmp))

    def test_sensor_times_bounded_by_reply_even_with_later_budget(self):
        import json
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from m51_loop import verify

        receipt = dict(path="prefix-1", frame=100, through=100, sha256="a"*64)
        index = dict(snapshots={"500": receipt}, final=receipt)
        with tempfile.TemporaryDirectory() as tmp, patch("m51_freeze.load") as load:
            root = Path(tmp)
            (root/"budgets.json").write_text("[500]")
            for name in ("result", "receipts"):
                (root/f"{name}.json").write_text(json.dumps(index))
            load.return_value.notes = receipt
            for channel in ("top", "wrist", "encoder"):
                with self.subTest(channel=channel):
                    sample = dict(time_s=.10000000000000007)
                    reply = {"frame": 100, channel: sample}
                    load.return_value.history = [dict(reply=reply)]
                    verify(root)
                    sample["time_s"] = .2
                    with self.assertRaisesRegex(ValueError, "future"):
                        verify(root)

    def test_external_index_rejects_missing_or_substituted_middle(self):
        import json
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from m51_loop import verify

        a = dict(path="prefix-0", frame=0, through=0, sha256="a"*64)
        b = dict(path="prefix-1", frame=100, through=100, sha256="b"*64)
        with tempfile.TemporaryDirectory() as tmp, patch("m51_freeze.load") as load:
            root = Path(tmp)
            load.side_effect = lambda path, sha: type("Bundle", (list,), dict(
                notes=a if sha == a["sha256"] else b, history=[]))()
            index = dict(snapshots={"0": a, "100": b, "500": b}, final=b)
            (root/"receipts.json").write_text(json.dumps(index))
            (root/"budgets.json").write_text("[0,100,500]")
            for middle in ({}, {"100": a}):
                forged = dict(index, snapshots={"0": a, **middle, "500": b})
                (root/"result.json").write_text(json.dumps(forged))
                with self.subTest(middle=middle), self.assertRaises(ValueError):
                    verify(root)
            del index["snapshots"]["100"]
            for name in ("result", "receipts"):
                (root/f"{name}.json").write_text(json.dumps(index))
            with self.assertRaises(ValueError):
                verify(root)

    def test_substitution_before_bind_cannot_rewrite_online_index(self):
        import json
        import tempfile
        from pathlib import Path
        from m51_loop import bind, register_prefix
        from m4_world import digest

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            budgets = [0, 100, 200]
            (root/"budgets.json").write_text(json.dumps(budgets))
            index = {}
            for i, t in enumerate(budgets):
                path = root/"public"/f"prefix-{i}"
                path.mkdir(parents=True)
                file = path/"freeze.json"
                file.write_text(str(t))
                receipt = dict(path=path.name, frame=t, through=t, sha256=digest(file))
                register_prefix(index, budgets, receipt, t, t)
            with self.assertRaises(ValueError):
                register_prefix(index, budgets, receipt, 300, 300)
            result = root/"public/result.json"
            result.write_text(json.dumps(dict(snapshots=dict(index, **{"100": index["0"]}), final=receipt)))
            with self.assertRaisesRegex(ValueError, "online"):
                bind(root, index)
            result.write_text(json.dumps(dict(snapshots=index, final=receipt)))
            self.assertEqual(bind(root, index)["snapshots"], index)
