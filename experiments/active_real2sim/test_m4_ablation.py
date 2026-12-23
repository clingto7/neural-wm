import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from m4_ablation import frozen, metrics, save
from m4_ablation_check import paired, prediction


class Ablation(unittest.TestCase):
    def test_pairing(self):
        rows = [dict(key=1,goal=[1]),dict(key=2,goal=[2])]
        reference = paired(rows,("key","goal"),2,None)
        for changed in (rows[:1],rows[::-1],rows[:1]+[dict(key=2,goal=[3])]):
            with self.assertRaises(ValueError):
                paired(changed,("key","goal"),2,reference)

    def test_failed_trials(self):
        row = dict(ok=False,reward=-100)
        self.assertIsNone(metrics([row])["xy_mm"])
        result = metrics([row,dict(ok=True,reward=0,goal=[0]*3,final=[0]*3)])
        self.assertEqual(result["mean_reward"],-50)
        self.assertEqual(result["failed"],1)
        self.assertEqual(result["within_30mm_15deg"],1)

    def test_source(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/"one").mkdir()
            save(p/"one"/"choice.json",dict(fixed=True,selected=dict(y_m=.042)))
            belief = dict(opened=["com_x","com_y","table_friction","tool_friction"],
                          values=dict(com_x=1))
            save(p/"frozen.json",dict(inputs=[{},dict(times_s=[14.6])],beliefs=[belief]*3))
            self.assertEqual(frozen(p,"initial")["beliefs"][0]["values"]["com_x"],0)
            self.assertEqual(frozen(p,"fixed")["beliefs"][0]["values"]["com_x"],1)
            with self.assertRaises(ValueError):
                frozen(p,"active")

    def test_prediction(self):
        rows = [dict(mjx=dict(objective=i),native=dict(objective=2*i)) for i in range(3)]
        ev = dict(initial=rows,joint=rows[1:]+rows[-1:])
        self.assertEqual(prediction(ev,"initial"),dict(mjx=1,native=2))
        self.assertEqual(prediction(ev,"active")["native"],10/3)

    def test_coverage_separate_from_reward(self):
        from m4_ablation_coverage import coverage
        def row(x, yaw):
            return dict(ok=True,reward=-((x/.05)**2+(yaw/.35)**2),goal=[0]*3,
                        final=[x,0,yaw])
        # A lower-reward option can still satisfy the joint threshold.
        result = coverage([[row(.031,0),row(.029,.24)],[row(.04,.3)]])
        self.assertEqual(result["reachable"],1)
        self.assertEqual(result["hindsight"]["within_30mm_15deg"],0)
