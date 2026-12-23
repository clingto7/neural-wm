"""Export with the independent PPO environment, then deploy with the M4 runner."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import shutil

import numpy as np


def export(run, out):
    import torch
    from stable_baselines3 import PPO
    from pinwm_bridge import predict
    from pinwm_ppo import sha

    torch.set_num_threads(1)
    data = json.loads((run/"manifest.json").read_text())
    path = run/"policy.zip"
    if sha(path) != data["policy_sha256"]:
        raise ValueError("unrecognized PPO checkpoint")
    model = PPO.load(path, device="cpu")
    layers = model.policy.features_extractor
    weights = {}
    for i, layer in enumerate([layers.cnn[0], layers.cnn[2], layers.cnn[4],
                               layers.linear[0], model.policy.action_net]):
        weights[f"w{i}"] = layer.weight.detach().numpy()
        weights[f"b{i}"] = layer.bias.detach().numpy()
    rng = np.random.default_rng(42)
    for _ in range(32):
        image = rng.integers(0, 256, (3, 48, 48), dtype=np.uint8)
        np.testing.assert_allclose(predict(weights, image),
                                   model.predict(image, deterministic=True)[0], atol=1e-5)
    out.mkdir()
    with (out/"weights").open("xb") as f:
        np.savez(f, **weights)
    data.update(numpy_weights_sha256=sha(out/"weights"))
    (out/"manifest").write_text(json.dumps(data))


def package(run, out):
    from m4_package import digest, freeze

    manifest = json.loads((run/"manifest").read_text())
    if digest(run/"weights") != manifest["numpy_weights_sha256"]:
        raise ValueError("changed actor")
    out.mkdir()
    src = out/"src"
    src.mkdir()
    world = None
    if "snapshot_sha256" in manifest:
        if digest(run/"world") != manifest["snapshot_sha256"]:
            raise ValueError("changed Bullet world")
        world = src/"world"
        shutil.copyfile(run/"world", world)
    entry = "pinwm_actor.py" if world else "pinwm_bridge.py"
    shutil.copyfile(Path(__file__).with_name(entry), src/"policy.py")
    shutil.copyfile(Path(__file__).with_name("target_client.py"), src/"target_client.py")
    for name in ("weights", "manifest"):
        shutil.copyfile(run/name, src/name)
    cfg = dict(entry="policy.py", dependencies=dict(numpy=version("numpy")),
               permissions=["L1"], feedback="closed_loop", agent=None)
    (src/"policy.json").write_text(json.dumps(cfg))
    return freeze(src, out/"actor.zip"), world


def deploy(run, out, panda):
    from m4_rgb_deploy import run as station

    tag, world = package(run, out)
    for task in ("pose", "region"):
        station(out/"actor.zip", tag, out/task, panda, 24, 3, task_name=task, k=2, snapshot=world)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--panda", type=Path, help="Deploy an exported actor. Omit for export.")
    args = parser.parse_args()
    if args.panda:
        deploy(args.run, args.out.resolve(), args.panda)
    else:
        export(args.run, args.out)
