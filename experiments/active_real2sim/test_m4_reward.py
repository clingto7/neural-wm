import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from m4_package import digest
from m4_reward import RewardWorkspace
from test_m4_workspace import Station


@unittest.skipUnless(sys.platform == "darwin", "requires macOS kernel sandbox")
class RewardTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        world, teacher = root/"world", root/"teacher"
        world.mkdir()
        teacher.mkdir()
        snapshot = world/"snapshot.json"
        snapshot.write_text(json.dumps(dict(world=dict(boxes_m=[]))))
        manifest = world/"manifest.json"
        manifest.write_text(json.dumps(dict(files={"snapshot.json":digest(snapshot)})))
        summary = teacher/"summary.json"
        summary.write_text(json.dumps(dict(n=64,seed=0,wall_s=1.,manifest_sha256=digest(manifest))))
        rng = np.random.default_rng(42)
        with (teacher/"train.jsonl").open("w") as f:
            for i in range(128):
                x = (i%64-32)/1000
                print(json.dumps(dict(start=[0,0,0],goal=rng.uniform(-.05,.05,3).tolist(),
                                      final=[x,0,0],ok=True,action=[10*x,0,0])),file=f)
        self.station = Station()
        self.events = []
        self.space = RewardWorkspace(self.station,root,lambda k,v:self.events.append(k),
                                     manifest,summary)
        self.addCleanup(self.space.close)
        self.space.prepare(root)
        self.summary = summary

    def train(self, code):
        return self.space.invoke("train",dict(code=code,reason="probe"))

    def test_limit_access_and_preserve_failures(self):
        for tool in ("view","run","move"):
            self.assertIn("error",self.space.handle(tool,{})[0]["text"])
        self.assertFalse(self.station.calls)
        self.space.invoke("reveal",{})
        self.assertIn("PermissionError", self.train(f"open({str(self.summary)!r})")["error"])
        self.assertIn("error", self.train("def reward(g,f,a): return float('nan')"))
        self.assertEqual(self.events.count("feedback"),2)
        self.assertEqual(self.space.versions,{})

    def test_reward_controls_fit(self):
        self.space.invoke("reveal",{})
        a = self.train("def reward(g,f,a): return -(g[0]-f[0])**2")
        self.assertGreater(a["distinct_actions"],1)
        self.assertIn("error",self.space.invoke("publish",dict(version=1,reason="early")))
        b = self.train("def reward(g,f,a): return 0")
        self.assertEqual(b["distinct_actions"],1)
        self.assertNotEqual(a["weights"],b["weights"])
