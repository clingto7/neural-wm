"""Reproducible, independently resettable estimates. SI, Panda state, no target calls."""
import copy
import math

import mujoco as mj
import numpy as np

from m32 import validate, COM, INERTIA
from m4_batch import NativeBatch, STATE, state
from m4_world import World


MODES = ("single", "multiple", "perturbed", "combined")


def apply(model, values):
    """Update an isolated copy using M32's inertial and pair convention."""
    body = model.body("estimate")
    body.mass[0] = values["mass"]
    body.ipos[:] = [values[n] for n in COM]
    a,b,c,d,e,f = [values[n] for n in INERTIA]
    mj.mju_eig3(body.inertia, np.empty(9), body.iquat, np.array([a,d,e,d,b,f,e,f,c]))
    for i, geoms in enumerate(zip(model.pair_geom1, model.pair_geom2)):
        partner = "table" if model.geom("table").id in geoms else "tool"
        model.pair_friction[i,:2] = values[partner+"_friction"]
        bounce = values[partner+"_restitution"]
        ratio = -math.log(bounce)/math.hypot(math.pi, math.log(bounce)) if bounce else 1.
        model.pair_solref[i] = [-2500., -100.*ratio]
    mj.mj_setConst(model, mj.MjData(model))


class Cousins:
    """One reconstructed geometry, multiple full M32 beliefs. Goals are x,y,yaw."""
    def __init__(self, path, count, mode="single", hypotheses=None, seed=0, task="pose",
                 horizon=16000, workers=2):
        if mode not in MODES or task not in ("pose", "region") or count < 1 or horizon < 1:
            raise ValueError("invalid batch")
        base = World(path)
        self.mode, self.seed, self.task, self.horizon = mode, seed, task, horizon
        self.beliefs = [validate(base.saved["belief"])]
        for belief in hypotheses or []:
            self.beliefs.append(validate(copy.deepcopy(belief)))
        if mode in ("multiple", "combined") and len(self.beliefs) < 2:
            raise ValueError("supply at least one additional M32 belief")
        self.models = [copy.copy(base.model) for _ in range(count)]
        self.batch = NativeBatch(self.models, workers)
        self.metadata = [None]*count
        self.episodes = np.zeros(count, dtype=int)
        self.initial = state(base.model, base.data)
        self.states = np.empty((count,28))
        self.done = np.zeros(count, dtype=bool)
        self.goals = np.empty((count,3))
        self.reset()

    def reset(self, indices=None):
        slots = range(len(self.models)) if indices is None else list(indices)
        if len(set(slots)) != len(slots) or any(not 0 <= i < len(self.models) for i in slots):
            raise ValueError("invalid reset slots")
        for i in slots:
            episode = int(self.episodes[i])
            key = [self.seed, int(i), episode]
            rng = np.random.default_rng(key)
            goal = rng.uniform([-.05,.11,-.35], [.05,.16,.35])
            if self.task == "region":
                goal[2] = 0.
            self.goals[i] = goal
            self.states[i] = self.initial
            self.states[i,8:10] = rng.uniform(-.025,.025,2)
            source = int(rng.integers(len(self.beliefs))) if self.mode in ("multiple","combined") else 0
            belief = copy.deepcopy(self.beliefs[source])
            if self.mode in ("perturbed","combined"):
                for n in ("table_friction","tool_friction"):
                    belief["values"][n] = float(np.clip(belief["values"][n]*rng.uniform(.8,1.2),
                                                        *belief["bounds"][n]))
            values = validate(belief)["values"]
            apply(self.models[i], values)
            self.metadata[i] = dict(seed=key, mode=self.mode, hypothesis=source, values=values,
                                    initial_xy_m=self.states[i,8:10].tolist(),
                                    task=self.task, goal=goal.tolist())
            self.done[i] = False
            self.episodes[i] += 1
        return self.states.copy()

    def step(self, inputs):
        """Batched controls [slot,tick,20]. Freeze terminal slots until explicit reset."""
        trajectory = self.batch.run(self.states, inputs)
        for i, m in enumerate(self.models):
            if self.done[i]:
                continue
            ticks = np.rint(trajectory[i,:,0]/m.opt.timestep)
            terminal = np.flatnonzero((ticks >= self.horizon) | (trajectory[i,:,10] < -.04))
            self.done[i] = bool(len(terminal))
            self.states[i] = trajectory[i, terminal[0] if self.done[i] else -1]
        return self.states.copy(), self.done.copy()

    def act(self, target_joints, ticks=20):
        """Hold joint targets with M2 proportional feedback and bias compensation."""
        target = np.asarray(target_joints, float)
        if target.shape != (len(self.models),7) or not np.isfinite(target).all() or ticks < 1:
            raise ValueError("invalid joint target")
        for i,m in enumerate(self.models):
            if self.done[i]:
                continue
            d = self.batch.data[0]
            mj.mj_resetData(m,d)
            mj.mj_setState(m,d,self.states[i], STATE)
            for _ in range(ticks):
                mj.mj_step1(m,d)
                d.ctrl[:] = np.clip(35*(target[i]-d.qpos[:7]), -1., 1.)
                d.qfrc_applied[:7] = d.qfrc_bias[:7]
                mj.mj_step2(m,d)
                if round(d.time/m.opt.timestep) >= self.horizon or d.qpos[9] < -.04:
                    self.done[i] = True
                    break
            if any(w.number for w in d.warning):
                raise RuntimeError(f"simulation warning in slot {i}")
            self.states[i] = state(m,d)
        return self.states.copy(), self.done.copy()

    def close(self):
        self.batch.close()


def demo(path, out, seed, count, episodes):
    """Developer diagnostic. Additional hand-set belief is not a fitted posterior."""
    import json
    from contextlib import closing

    from m4_world import digest
    from m4_world_check import push

    base = World(path)
    other = copy.deepcopy(base.saved["belief"])
    other["values"].update(table_friction=.25, tool_friction=.6, com_x=-.02, com_y=.025)
    controls = []
    def record(*_):
        controls.append(np.r_[base.data.ctrl,base.data.qfrc_applied])
    for req in push():
        base.execute(req,record=record)
    inputs = np.tile(np.array(controls), (count,1,1))
    with out.open("x") as f:
        for mode in MODES:
            with closing(Cousins(path,count,mode,[other],seed,horizon=len(controls))) as c:
                for ep in range(episodes):
                    if ep:
                        c.reset()
                    final, done = c.step(inputs)
                    if not done.all():
                        raise RuntimeError("missed terminal tick")
                    row = dict(manifest_sha256=digest(path/"manifest.json"), mode=mode,
                               episode=ep, metadata=c.metadata, final=final.tolist())
                    print(json.dumps(row, allow_nan=False),file=f)
                    print(mode,ep,"mean displacement (m)",np.mean(np.linalg.norm(
                        final[:,8:10]-np.array([a["initial_xy_m"] for a in c.metadata]),axis=1)))


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--seed",type=int,default=53)
    p.add_argument("--count",type=int,default=4)
    p.add_argument("--episodes",type=int,default=2)
    demo(**vars(p.parse_args()))
