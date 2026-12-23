import unittest
from unittest.mock import Mock, patch
from tempfile import TemporaryDirectory
from pathlib import Path


class Acceptance(unittest.TestCase):
    def test_requires_frozen_estimate_then_preview_and_two_separate_deployments(self):
        from acceptance import Run
        trial = Mock()
        trial.freeze.return_value = {"sha256":"a"*64}
        trial.models = []
        calls = []
        def call(q):
            calls.append(q["op"])
            if q["op"]=="end_exploration":
                return dict(task="pose")
            if q["op"]=="sense":
                return dict(top=dict(K=[],world_T_camera=[]))
            return {}
        trial.session.call.side_effect = call
        with TemporaryDirectory() as d, patch('acceptance.images',return_value=[]):
            r = Run(trial, Path(d))
            plan = dict(start=[0,-.15], end=[0,.03], origin=[0,0], reason="test")
            with self.assertRaises(ValueError):
                r.handle("plan",plan)
            r.handle("reveal",{})
            for i in range(2):
                if i:
                    r.handle('retry',{})
                with self.assertRaises(ValueError):
                    r.handle("deploy",{})
                r.handle("plan",plan)
                plan["start"][0]=.02
                r.handle("deploy",{})
            self.assertEqual(calls.count("deploy"),2)
            self.assertEqual(calls.count("trajectory"),4)
            self.assertEqual(calls.count("end_exploration"),1)
            with self.assertRaises(ValueError):
                r.handle("retry",{})
