import math
import subprocess
import sys
import unittest

from geometry import solid
from m4_pose_diagnostic import scores
from m4_results import summarize
from m4_workspace_demo import shutdown


class PostRunTest(unittest.TestCase):
    def test_partial_session(self):
        rows = [dict(entry=4,task="pose",seconds=3.,exploration_s=None,peak_lag_s=None,
                     attempts=[dict(trial=1,case=0,reason="timeout",success=False,score=.9),
                               dict(trial=2,case=0,reason="stopped",success=True,score=.95)])]
        result = summarize(rows,3)
        self.assertEqual((result["n"],result["observed"],result["first"],result["at_k"]),(3,1,0,1))
        self.assertEqual(result["first_score"],.9)

    def test_turn_only(self):
        r = dict(object_xyz_m=[.02,.12,.02],object_quat_wxyz=[math.cos(.23),0,0,math.sin(.23)])
        a,b,c,d = scores(r,[.02,.12,-.12],solid("L"))
        self.assertAlmostEqual(a,b)
        self.assertLess(a,.8)
        self.assertAlmostEqual(c,1.)
        self.assertAlmostEqual(d,1.)

    def test_failure_shutdown_preserves_final_record(self):
        code = 'import sys; sys.stdin.read(); print("session_end")'
        with subprocess.Popen([sys.executable,"-c",code],stdin=-1,stdout=-1,text=True) as server:
            shutdown(server)
            self.assertEqual(server.stdout.read().strip(),"session_end")
            shutdown(server)
