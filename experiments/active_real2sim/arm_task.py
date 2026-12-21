"""Simulated Panda benchmark. Private target data only in capture and execution."""
import json
from pathlib import Path
import sys
import numpy as np
from panda import Panda
from protocol import commands
from multi_push import SHAPES, PROBES, probe, stroke, BANK, planar, summary, validate


def capture(path,source,root):
    root.mkdir(exist_ok=False)
    with (root/"tracking.jsonl").open("x") as f:
        for shape in SHAPES:
            folder = root/shape
            folder.mkdir()
            for i in range(2):
                theta = np.load(source/shape/f"private-{i}.npy")
                arm = Panda(path,shape,theta)
                try:
                    for j in range(len(PROBES)):
                        start,action = probe(j)
                        clip,_,q,xyz,audit,video = arm.simulate(
                            start,commands(start,action),record=True,wide=i==0 and j==0)
                        clip.save(folder/f"{i}-{j}.npz")
                        np.savez(folder/f"{i}-{j}-arm.npz",joints=q,tcp=xyz)
                        if video:
                            np.save(folder/"overview.npy",video)
                        row = dict(shape=shape,case=i,probe=j,**audit)
                        print(json.dumps(row,allow_nan=False),file=f,flush=True)
                        print(row,flush=True)
                finally:
                    arm.close()
                    arm.references.cache_clear()


class ArmEstimate:
    """Serial rollouts sharing a mutable MuJoCo model; no target state."""
    def __init__(self,path,asset):
        from scene import floor_pairs
        self.arm = Panda(path,asset,[.3,0.,0.])
        self.origin = self.arm.m.body("object").ipos.copy()
        self.pairs = floor_pairs(self.arm.m)
        self.joints = None

    def at_pose(self,pose,*,tool):
        from copy import copy
        engine = copy(self)
        engine.pose,engine.tool,engine.joints = pose,tool,None
        return engine

    def with_telemetry(self,file,motion):
        with np.load(file) as r:
            np.testing.assert_array_equal(r["tcp"][:,:2],motion.xy)
            self.joints = r["joints"]
        if self.joints.shape!=(len(motion.tick),14) or not np.isfinite(self.joints).all():
            raise ValueError("invalid joint log")

    def rollout(self,u,theta,joints):
        import mujoco as mj
        m = self.arm.m
        m.pair_friction[self.pairs,:2] = theta[0]
        m.body("object").ipos[:] = self.origin + np.r_[theta[1:],0.]
        mj.mj_setConst(m,self.arm.d)
        q = self.arm.simulate(self.tool,u,pose=self.pose,joints=joints)
        if not np.isfinite(q).all():
            raise FloatingPointError("invalid Panda prediction")
        return q

    def forecast(self,u,theta):
        return self.rollout(u,theta,None)

    def replay(self,motion,theta):
        if self.joints is None:
            raise ValueError("missing measured arm states")
        return None,self.rollout(motion.command,theta,self.joints)


def execute(path,source,root):
    import subprocess
    rows = list(map(json.loads,(root/"plans.jsonl").read_text().splitlines()))
    validate(rows)
    with (root/"tasks.jsonl").open("x") as f:
        for r in rows:
            shape,i = r["shape"],r["case"]
            theta = np.load(source/shape/f"private-{i}.npy")
            arm = Panda(path,shape,theta)
            try:
                for t in r["tasks"]:
                    start,act = stroke(t["side"],BANK[t["index"]])
                    demo = i==0 and t["mode"]=="active" and t["goal_id"]==0
                    clip,truth,q,xyz,audit,video = arm.simulate(
                        start,commands(start,act),record=True,wide=demo)
                    t.update(actual=planar(truth[-1]).tolist(),tracking=audit)
                    if demo:
                        name = root/f'{shape}-{t["side"]}.mp4'
                        subprocess.run(["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","rgb24",
                            "-s","640x480","-r","30","-i","-","-threads","2","-c:v","libx264",
                            "-pix_fmt","yuv420p","-crf","16",str(name)],
                            input=np.stack(video).tobytes(),check=True)
                print(json.dumps(r,allow_nan=False),file=f,flush=True)
            finally:
                arm.close()
                arm.references.cache_clear()


if __name__=="__main__":
    from multi_push import plan
    stage,path,source,root,assets = sys.argv[1:]
    path,source,root,assets = map(Path,(path,source,root,assets))
    if stage=="capture":
        capture(path,source,root)
    elif stage=="plan":
        plan(root,root,mesh=True,factory=lambda obj:ArmEstimate(path,obj),assets=assets)
    elif stage=="execute":
        execute(path,source,root)
    elif stage=="summary":
        summary(root)
    else:
        raise ValueError(stage)
