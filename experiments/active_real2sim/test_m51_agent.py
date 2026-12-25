import unittest

from m51_agent import packet


class AgentTest(unittest.TestCase):
    def test_only_reset_public_channels(self):
        cap = dict(version="m5.1", seed=9, task="private")
        row = dict(frame=0, encoder={}, top={}, wrist={}, goal={}, score=1)
        p = packet(cap, row)
        self.assertEqual(p["capabilities"], {"version": "m5.1"})
        self.assertEqual(set(p["initial"]), {"frame", "encoder", "top", "wrist"})
        with self.assertRaises(ValueError):
            packet(cap, dict(row, frame=1))


class StationTest(unittest.TestCase):
    def test_round_trip(self):
        import os
        import subprocess
        import sys
        import json
        from pathlib import Path
        if not os.getenv("M51_CHECK"):
            self.skipTest("set M51_CHECK to a fresh directory for graphical acceptance")
        root = Path(os.environ["M51_CHECK"])
        root.mkdir()
        program = root/"smoke.py"
        program.write_text("""import json, sys
p=json.load(sys.stdin)
q=p["initial"]["encoder"]["joint_rad"]
q[0]+=0.015
print(json.dumps(dict(hypothesis="encoder follows", parameters={"dq":.015},
    preview={"q0":q[0]}, command=dict(op="trajectory",level="L0",
    points=[dict(frame=300,target=q)]))))
""")
        images = []
        for seed in ("24", "91"):
            run = root/seed
            cli = [sys.executable, "-B", "m51_agent.py", str(run)]
            subprocess.run(cli + ["pack", seed], check=True, timeout=60)
            scene = json.loads((run/"public/scene.json").read_text())
            images.append(scene["initial"]["top"]["rgb"]["data"])
            offline = run/"offline"
            subprocess.run([sys.executable, "-B", str(run/"public/m51_dev.py"),
                            str(program), str(offline)], check=True, timeout=20)
            subprocess.run(cli + ["run", str(program)], check=True, timeout=60)
            self.assertEqual((offline/"plan.json").read_bytes(),
                             (run/"trial/plan.json").read_bytes())
            after = json.loads((run/"trial/actual.json").read_text())
            self.assertEqual(after["frame"], 300)
            self.assertGreater(after["encoder"]["joint_rad"][0] -
                               scene["initial"]["encoder"]["joint_rad"][0], .005)
        self.assertNotEqual(*images)
