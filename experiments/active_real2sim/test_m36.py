import unittest
from test_m34 import start


class BlindTrial(unittest.TestCase):
    def test_strict_order_budget_and_binding(self):
        from m36 import Trial, verify
        from unittest.mock import Mock
        session = Mock()
        session.call.return_value = {"public": 1}
        def compute(job):
            if job["op"] == "compare":
                return {"gap": 0.1}
            self.assertEqual(len(job["lines"]), 4)
            return dict(models=job["models"], poses=job["poses"], diagnostics={"loss": .1})
        t = Trial(session, compute)
        t.world = start()["world"]
        t.invoke("initialize", dict(mass=.2, hypotheses=[{"table_friction": .3},{"table_friction": .6}],
                                    bounds={"table_friction":[.1,1.]}, reason="test"))
        p = dict(x=0, y=0, reason="test")
        with self.assertRaises(ValueError):
            t.invoke("push", p)
        with self.assertRaises(ValueError):
            t.freeze()
        for i in range(2):
            t.invoke("preview", p)
            with self.assertRaises(ValueError):
                t.invoke("push", dict(p,x=.1))
            t.invoke("push", p)
        self.assertEqual(sum(c.args[0]["op"]=="trajectory" for c in session.call.call_args_list),4)
        with self.assertRaises(ValueError):
            t.invoke("preview", p)
        frozen = t.freeze()
        verify(frozen)
        frozen["models"].pop()
        with self.assertRaises(ValueError):
            verify(frozen)

    def test_equal_weight_prediction_not_best_held_fit(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        from m36_score import predict
        from test_m33 import PublicSweep
        from m32 import snapshot, update
        a = start()
        b = snapshot(a['world'], update(a['belief'], {'table_friction':1.2}))
        clip = PublicSweep().clip()
        with torch.no_grad():
            result = predict(a,[a,b],clip)
            rev = predict(a,[b,a],clip)
        self.assertAlmostEqual(result['multi']['mask'],rev['multi']['mask'])
        self.assertEqual(result['single'],result['initial'])
        self.assertNotEqual(result['single'],rev['single'])
        self.assertLess(result['multi']['mask'],
                        .5*(result['single']['mask'] + rev['single']['mask']))

    def test_worker_revision_mismatch_stops_before_execution(self):
        from m36 import provenance
        from unittest.mock import patch
        with patch("m36.subprocess.check_output", side_effect=["a"*40, "b"*40]):
            with self.assertRaises(RuntimeError):
                provenance("station")

    def test_missing_audit_fails_closed(self):
        import io
        from m36_audit import compare
        with self.assertRaises(ValueError):
            compare([("request", {"op":"sense"})], io.StringIO())
