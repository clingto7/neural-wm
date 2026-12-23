"""Short horizon latent-state Bullet PPO with observation-space centroid noise."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
import torch

from pinwm_actor import endpoints, features, predict
from pinwm_identify import Bullet


class Stroke(gym.Env):
    action_space = gym.spaces.Box(-1.,1.,(2,),np.float32)
    observation_space = gym.spaces.Box(-1.5,1.5,(2,),np.float32)

    def __init__(self, snapshot):
        self.physics = Bullet(snapshot["shape"])
        self.params = snapshot["best"]["config"]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.obj = rng.uniform(-.025,.025,2)
        self.goal = rng.uniform([-.05,.11],[.05,.16])
        self.measurement = self.obj+rng.normal(0,.003,2)
        goal = self.goal+rng.normal(0,.008,2)
        params = {k:v*rng.uniform(.9,1.1) for k,v in self.params.items()}
        self.physics.reset(self.obj, params)
        return features(self.measurement,goal), dict(params=params)

    def step(self, action):
        start, end = endpoints(self.measurement, action)
        arm = np.linspace([*start,.029],[*end,.029],401)
        for previous, xyz in zip(arm,arm[1:]):
            self.physics.tick(previous,xyz)
        high = np.array([*end,.19])
        for _ in range(40):
            self.physics.tick(high,high)
        xy, yaw = self.physics.pose()
        error = float(np.linalg.norm(xy-self.goal))
        reward = -error/.04 - abs(yaw)
        return np.zeros(2,np.float32),reward,True,False,dict(error=error, yaw=yaw)

    def close(self):
        self.physics.close()


def train(snapshot, out, steps):
    out.mkdir()
    torch.set_num_threads(1)
    raw = snapshot.read_bytes()
    (out/"world").write_bytes(raw)
    env = Stroke(json.loads(raw))
    start = time.monotonic()
    try:
        model = PPO("MlpPolicy",env,seed=42,device="cpu",n_steps=64,batch_size=32,
                    n_epochs=6,learning_rate=.001,policy_kwargs=dict(log_std_init=-1.2))
        with (out/"curve.jsonl").open("x") as stream:
            def save(locals_, globals_):
                info = locals_["infos"][0]
                print(json.dumps(dict(error=info["error"],yaw=info["yaw"])),file=stream)
                return True
            model.learn(total_timesteps=steps,callback=save)
        model.save(out/"policy")
        layers = model.policy.mlp_extractor.policy_net
        weights = {}
        for i, layer in enumerate((layers[0],layers[2],model.policy.action_net)):
            weights[f"w{i}"] = layer.weight.detach().numpy()
            weights[f"b{i}"] = layer.bias.detach().numpy()
        for x in np.random.default_rng(42).uniform(-1.5,1.5,(64,2)).astype(np.float32):
            np.testing.assert_allclose(predict(weights,x),model.predict(x,deterministic=True)[0],atol=1e-5)
        with (out/"weights").open("xb") as f:
            np.savez(f,**weights)
        manifest = dict(numpy_weights_sha256=hashlib.sha256((out/"weights").read_bytes()).hexdigest(),
                        snapshot_sha256=hashlib.sha256(raw).hexdigest(), steps=model.num_timesteps,
                        seconds=time.monotonic()-start,seed=42)
        (out/"manifest").write_text(json.dumps(manifest))
        print(manifest)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--steps",type=int,default=2048)
    args = parser.parse_args()
    train(args.snapshot,args.out,args.steps)
