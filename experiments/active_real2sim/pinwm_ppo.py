"""PIN-WM simulation Push-T, independent RGB PPO baseline (#42).

No reference poses, evaluation scores or learned target parameters enter PPO.
A fixed goal and per-body tint are development approximations (see PINWM.md).
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
import pybullet as p
from pybullet_utils.bullet_client import BulletClient
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from pinwm_eval import verify_materials

GOAL = np.array([-.045, -.025])
TICKS = 10
SIZE = 48
REWARDS = ("paper", "balanced", "progress")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Push(gym.Env):
    """Fixed goal. No proprioception or labels on the observation channel."""
    observation_space = gym.spaces.Box(0, 255, (3, SIZE, SIZE), np.uint8)
    action_space = gym.spaces.Box(-1., 1., (2,), np.float32)

    def __init__(self, assets, materials=None, delta=.1, color_delta=None, reward="paper"):
        if not 0 <= delta <= .1:
            raise ValueError("expected perturbation in [0, .1]")
        self.assets = assets
        self.materials = materials
        self.delta = delta
        self.color_delta = delta if color_delta is None else color_delta
        self.reward = reward
        if not 0 <= self.color_delta <= .1 or reward not in REWARDS:
            raise ValueError("invalid color delta or reward")
        self.client = BulletClient(connection_mode=p.DIRECT)
        self.view = p.computeViewMatrix([.3, -.3, .4], [0, -.1, 0], [0, 0, 1])
        self.proj = p.computeProjectionMatrixFOV(45, 1, .01, 100)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        c = self.client
        c.resetSimulation()
        c.setPhysicsEngineParameter(deterministicOverlappingPairs=1)
        c.setTimeStep(1/240)
        c.setGravity(0, 0, -9.8)
        x, y, yaw = self.np_random.uniform([-0.008, -.008, -.1], [.008, .008, .1])
        table = c.loadURDF(str(self.assets/"plane/plane.urdf"), [0, 0, -5])
        self.ee = c.loadURDF(str(self.assets/"ee/ee.urdf"), [.05, .05, .05])
        variant = "target" if self.materials is None else "source"
        self.obj = c.loadURDF(str(self.assets/f"cube_t/cube_t_{variant}.urdf"),
                              [x, y, .025], p.getQuaternionFromEuler([0, 0, yaw]))
        for _ in range(100):
            if not c.getClosestPoints(self.obj, self.ee, .0002):
                break
            x, y, yaw = self.np_random.uniform([-0.008, -.008, -.1], [.008, .008, .1])
            c.resetBasePositionAndOrientation(self.obj, [x, y, .025],
                                              p.getQuaternionFromEuler([0, 0, yaw]))
        else:
            raise RuntimeError("no non-overlapping initial configuration")
        self.count = 0
        self.origin = [x, y, yaw]
        self.cost = np.linalg.norm([x, y]-GOAL)/.05 + .3*abs(yaw)
        self.sample = []
        if self.materials is not None:
            def vary(v):
                v = np.asarray(v)
                return v*self.np_random.uniform(1-self.delta, 1+self.delta, v.shape)

            for i, (body, link) in enumerate([(table, -1), (self.obj, -1), (self.ee, 1)]):
                mat = self.materials[i]
                params = dict(lateralFriction=float(vary(mat["friction_coefficient"])),
                              restitution=float(min(1., vary(mat["restitution"]))))
                if body == self.obj:
                    params.update(mass=float(vary(mat["mass"])),
                                  localInertiaDiagonal=vary(np.diag(mat["inertia"])).tolist())
                c.changeDynamics(body, link, **params)
                self.sample.append(params)
            tint = self.np_random.uniform(1-self.color_delta, 1+self.color_delta, 3)
            color = (tint*[.8, 0, 0]).tolist() + [1.]
            c.changeVisualShape(self.obj, -1, rgbaColor=color)
            self.sample.append(color)
        return self.observe(), dict(initial=self.origin, sample=self.sample)

    def observe(self):
        image = self.client.getCameraImage(SIZE, SIZE, self.view, self.proj,
                                           renderer=p.ER_TINY_RENDERER)[2]
        return np.asarray(image, dtype=np.uint8).reshape(SIZE, SIZE, 4)[:, :, :3].transpose(2, 0, 1).copy()

    def step(self, action):
        c = self.client
        self.count += 1
        xy = np.asarray(c.getBasePositionAndOrientation(self.ee)[0][:2])
        offset = np.clip(xy+.01*np.clip(action, -1, 1), -.15, .15) - xy
        c.resetBaseVelocity(self.ee, [*(offset*240/TICKS), 0], [0, 0, 0])
        for _ in range(TICKS):
            c.stepSimulation()
        pos, quat = c.getBasePositionAndOrientation(self.obj)
        distance = float(np.linalg.norm(pos[:2]-GOAL))
        angle = abs(p.getEulerFromQuaternion(quat)[2])
        success = distance < .015 and angle < .15
        info = dict(m=distance, rad=angle, success=success, xy=pos[:2])
        score = -distance-angle
        cost = distance/.05 + .3*angle
        if self.reward == "balanced":
            score = -cost + 5.*success
        elif self.reward == "progress":
            score = 10.*(self.cost-cost) + 5.*success
        self.cost = cost
        return self.observe(), score, success, self.count >= 100, info

    def close(self):
        self.client.disconnect()


def train(args):
    state = json.loads(args.estimate.read_text())
    verify_materials(state)
    if min(args.envs, args.updates) <= 0:
        raise ValueError("positive environment count and update count required")
    args.run.mkdir()
    env = DummyVecEnv([lambda: Push(args.assets, state["active"], args.delta, args.color_delta, args.reward)]*args.envs)
    try:
        model = PPO("CnnPolicy", env, device="cpu", seed=args.seed, n_steps=64,
                    policy_kwargs=dict(log_std_init=args.log_std),
                    batch_size=64, n_epochs=4, learning_rate=.0003, verbose=0)
        start = time.monotonic()
        model.learn(total_timesteps=args.updates*64*args.envs, callback=recorder(args.run))
        model.save(args.run/"policy")
        manifest = dict(seed=args.seed, environments=args.envs, steps=model.num_timesteps,
                        delta=args.delta, color_delta=env.envs[0].color_delta, reward=args.reward,
                        log_std_init=args.log_std, estimate_sha256=sha(args.estimate),
                        policy_sha256=sha(args.run/"policy.zip"), seconds=time.monotonic()-start)
        (args.run/"manifest.json").write_text(json.dumps(manifest, allow_nan=False))
        print(manifest)
    finally:
        env.close()


def recorder(run):
    from stable_baselines3.common.callbacks import BaseCallback

    class Curve(BaseCallback):
        def _on_rollout_start(self):
            self.returns = []
            self.successes = []
            self.resets = list(self.training_env.reset_infos)

        def _on_step(self):
            self.returns.extend(self.locals["rewards"].tolist())
            for done, info in zip(self.locals["dones"], self.locals["infos"]):
                if done:
                    self.successes.append(info["success"])
            return True

        def _on_rollout_end(self):
            row = dict(steps=self.num_timesteps, mean_step_reward=np.mean(self.returns),
                       reset_info=self.resets, episodes=len(self.successes), successes=sum(self.successes))
            with (run/"curve.jsonl").open("a") as out:
                print(json.dumps(row, allow_nan=False), file=out)
    return Curve()


def evaluate(args):
    if args.episodes < 1:
        raise ValueError("positive episode count required")
    policy = args.run/"policy.zip"
    before = sha(policy)
    if json.loads((args.run/"manifest.json").read_text())["policy_sha256"] != before:
        raise ValueError("policy digest mismatch")
    model = PPO.load(policy, device="cpu")
    env = Push(args.assets)
    methods = ["random", "sampled"] if args.sampled else ["zero", "ppo"]
    suffix = "-sampled" if args.sampled else ""
    path = args.run/f"deployment-{args.seed}{suffix}.jsonl"
    try:
        with path.open("x") as out:
            for seed in range(args.seed, args.seed+args.episodes):
                for method in methods:
                    torch.manual_seed(seed)
                    rng = np.random.default_rng(seed)
                    obs, _ = env.reset(seed=seed)
                    steps = []
                    while True:
                        if method == "zero":
                            act = np.zeros(2)
                        elif method == "random":
                            act = rng.uniform(-1, 1, 2)
                        else:
                            act = model.predict(obs, deterministic=method == "ppo")[0]
                        obs, _, success, timeout, info = env.step(act)
                        steps.append(dict(action=act.tolist(), **info))
                        if success or timeout:
                            break
                    row = dict(seed=seed, method=method, initial=env.origin, steps=steps,
                               policy_sha256=before, success=success, timeout=timeout)
                    print(json.dumps(row, allow_nan=False), file=out, flush=True)
    finally:
        env.close()
    if sha(policy) != before:
        raise ValueError("policy changed")
    print(summary(path, before, methods, args.seed, args.episodes))


def summary(path, policy_digest, methods, seed, episodes):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != episodes*2:
        raise ValueError("incomplete deployment")
    for index, row in enumerate(rows):
        if (row["policy_sha256"] != policy_digest or row["seed"] != seed + index//2
                or row["method"] != methods[index % 2]
                or row["initial"] != rows[index//2*2]["initial"]):
            raise ValueError("unmatched deployment")
        steps = row["steps"]
        if not 1 <= len(steps) <= 100 or not (row["success"] or len(steps) == 100):
            raise ValueError("invalid horizon")
        for t, step in enumerate(steps, 1):
            m = np.linalg.norm(np.asarray(step["xy"])-GOAL)
            if (not np.isclose(step["m"], m) or not np.isfinite(step["rad"])
                    or (m < .015 and step["rad"] < .15) != (row["success"] and t == len(steps))):
                raise ValueError("invalid score")
    return {name: dict(successes=sum(r["success"] for r in rows[i::2]),
                       episodes=episodes,
                       mean_steps=np.mean([len(r["steps"]) for r in rows[i::2]]),
                       mean_mm=1000*np.mean([r["steps"][-1]["m"] for r in rows[i::2]]),
                       mean_rad=np.mean([r["steps"][-1]["rad"] for r in rows[i::2]]))
            for i, name in enumerate(methods)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("run", type=Path)
    sub = parser.add_subparsers(dest="phase", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("estimate", type=Path)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--envs", type=int, default=2)
    fit.add_argument("--updates", type=int, default=4)
    fit.add_argument("--delta", type=float, default=.1)
    fit.add_argument("--color-delta", type=float, default=None)
    fit.add_argument("--reward", choices=REWARDS, default="paper")
    fit.add_argument("--log-std", type=float, default=0.)
    test = sub.add_parser("evaluate")
    test.add_argument("--sampled", action="store_true")
    test.add_argument("--seed", type=int, default=10000)
    test.add_argument("--episodes", type=int, default=4)
    args = parser.parse_args()
    (train if args.phase == "train" else evaluate)(args)
