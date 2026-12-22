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
