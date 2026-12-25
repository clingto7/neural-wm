"""CPU-only synthesis of pinned public development runs."""
import argparse
import hashlib
import math
import json
from pathlib import Path
from types import SimpleNamespace

import shapely as sh
import numpy as np


def paired(baseline, candidate):
    if not baseline or baseline.keys() != candidate.keys():
        raise ValueError("unmatched objects")
    delta = {k: baseline[k] - candidate[k] for k in sorted(baseline)}
    values = list(delta.values())
    interval = None
    if len(values) > 1:
        draws = np.random.default_rng(8916).choice(values, (10000, len(values)))
        interval = np.percentile(draws.mean(axis=1), [2.5, 97.5]).tolist()
    return dict(delta=delta, mean=float(np.mean(values)), descriptive95=interval)


PINS = {
    "paired/report.json": "aea4a8b4ce79c6816bfe7329828d0ea5e769a5c6ec31fecaf9ad0a3f55485ba5",
    "paired/dev-actual.json": "53e34621f6bdcd5c2e295c237670ac895b699e1434a266b06407fad1ff3135b5",
    "paired/frozen.json": "64d7eac11e9f094fe5ba72171d3c1d55b0673aa58802671b090ba84f385f5c05",
    "paired/dev-estimated/snapshot.json": "5a862ca79b8af85affe6b7e303c3f7c474a708fb154ad21737fc2c9443bd67a9",
    "paired/dev-oracle/snapshot.json": "ec4bdd4dbf6b8356fd1202781079628a8d40bae9fbd00171bcb806aa9a7e11a2",
    "paired/surrogate-estimated/snapshot.json": "90e60172ae6def5a65ecfca0ad708f1bab22731f544b208dd09eab4bfd368614",
    "paired/surrogate-oracle/snapshot.json": "d6f2db3de376e5a9ed73c9065d01fac2430706f8441ccf4488f2c5f59d8e800e",
    "run.gbdvas/dev.json": "6f07f6075658410494fc3b1cf9782ec87e2bc76778ca0b0e8607e54a05ef54ee",
    "run.gbdvas/frozen.json": "c9e019260b2a82967191ccd3c7be00ccce8fc09c52fb60479251303bd32498ac",
    "run.iYjk8s/result.json": "123db530d7f0dc8a56dce31de6738ca83f6d9734b7b1ef24fbb929cdd2a1ddf2",
}


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"digest mismatch: {path}")
    return json.loads(data)


def pinned(folder, name):
    return checked(folder/name, PINS[f"{folder.name}/{name}"])


def collision(saved):
    return sh.union_all([sh.box(x, y, u, v)
                         for x, y, _, u, v, _ in saved["world"]["boxes_m"]])


def iou(a, b):
    return a.intersection(b).area / a.union(b).area


def metrics(row):
    return dict(friction_pp=row["error"], mean_mm=row["mean_mm"],
                four_mm=row["four"]["loss_mm"], inversion=row["four"]["inversion"],
                mpc_first_mm=row["mpc_loss_mm"], pose_regret=row["pose"]["regret"],
                region_regret=row["region"]["regret"],
                **{k+"_mm": e["mean_mm"] for k, e in row["errors"].items()})


def compare(left, right):
    return {metric: paired({k: r[metric] for k, r in left.items()},
                           {k: r[metric] for k, r in right.items()})
            for metric in next(iter(left.values()))}


def replacements(folder):
    source = pinned(folder, "report.json")
    objects = source["objects"]
    result = dict(suite=source["suite"], fit=source["fit"], mujoco=source["mujoco"],
                  adverse={k: o["diagnosis"] for k, o in objects.items()},
                  collision_iou={}, estimated={}, oracle={}, geometry={})
    for k in objects:
        result["collision_iou"][k] = iou(*[
            collision(pinned(folder, f"{k}-{g}/snapshot.json")) for g in ("estimated", "oracle")])
    for arm in objects["dev"]["estimated"]:
        members = [k for k, o in objects.items() if arm in o["estimated"]]
        rows = {}
        for g in ("estimated", "oracle"):
            rows[g] = {k: metrics(objects[k][g][arm]) for k in members}
            base = "before" if arm == "after" else "default"
            result[g][arm] = compare({k: metrics(objects[k][g][base]) for k in members}, rows[g])
        result["geometry"][arm] = compare(rows["estimated"], rows["oracle"])
    return result


def optimizer_digest(data):
    """Pin scientific inputs and outputs independently of measured runtime costs."""
    def stable(value):
        if isinstance(value, dict):
            normalized = {}
            for key, item in value.items():
                if key in ("seconds", "shared_forward_seconds", "peak_rss"):
                    if type(item) not in (int, float) or not math.isfinite(item) or item < 0:
                        raise ValueError(f"invalid measurement: {key}")
                    normalized[key] = 0
                else:
                    normalized[key] = stable(item)
            return normalized
        if isinstance(value, list):
            return [stable(v) for v in value]
        return value

    raw = json.dumps(stable(data), sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


OPTIMIZER_PINS = {'frozen.json': '669b88c6d8c1ebaa19ca505a2505febc89c32c7939f15e547c5d18a583fada0d', 'dev.json': 'e33ec9a70fe202415d4e6ca09c79e578c63470b5962f03bf81a963a340097217'}


def diagnostics(root, replay=None):
    def source(name):
        if replay is None:
            return pinned(root/"p1-73/run.gbdvas", name)
        data = (replay/name).read_bytes()
        value = json.loads(data)
        if optimizer_digest(value) != OPTIMIZER_PINS[name]:
            raise ValueError(f"optimizer replay mismatch: {name}")
        result.setdefault("replay_sha256", {})[name] = hashlib.sha256(data).hexdigest()
        return value

    result = dict(equal={}, proposals={},
                  probability=pinned(root/"p1-76/run.iYjk8s", "result.json"))
    for fit, test in zip(source("frozen.json")["runs"],
                         source("dev.json")["results"], strict=True):
        if any(fit[k] != test[k] for k in ("method", "equal", "seed")):
            raise ValueError("unmatched optimizer")
        before, after = test["before"], test["after"]
        key = f'{fit["method"]}-{fit["seed"]}'
        group = result["equal" if fit["equal"] else "proposals"]
        group[key] = dict(calls=fit["calls"], seconds=fit["seconds"], mu=fit["mu"],
                          fit_mse=fit["loss"], mse_gain=before["loss"]-after["loss"],
                          visible_iou_gain=after["visible_iou"]-before["visible_iou"])
    return result


def evaluate_estimate(saved, panda, work, folder):
    import m51_scene
    from m4_world import World

    m51_scene.export(saved, panda, work)
    return evaluate_world(World(work, budget_s=6.), folder)


def evaluate_world(world, folder):
    import m51_attribution as attr
    from shapely.affinity import rotate

    try:
        frozen = pinned(folder, "frozen.json")["dev"]
        reset = frozen["saved"]["world"]
        shape = collision(world.saved)
        target = collision(frozen["saved"])
        # Same two-degree public shape search as #85. No oracle registration.
        angle = max(range(-180, 180, 2), key=lambda a:
                    rotate(shape, a, origin=(0, 0)).intersection(target).area)
        origin = reset["origin_m"]
        pose = [*origin[:2], np.deg2rad(angle)]
        boxes = np.asarray(world.saved["world"]["boxes_m"])
        lo, hi = boxes[:, :3], boxes[:, 3:]
        asset = attr.MeshAsset([], [], np.c_[lo[:, :2]+hi[:, :2], hi[:, :2]-lo[:, :2]]/2, hi[0, 2])
        pred = attr.rollout(world, world.system0, frozen["actions"], asset, asset.height/2,
                            lambda: world.reset(pose, reset["joint_rad"]))
        mu = world.saved["belief"]["values"]["table_friction"]
    finally:
        world.close()
    truth = pinned(folder, "report.json")["objects"]["dev"]["estimated"]["truth"]["mu"]
    oracle = collision(pinned(folder, "dev-oracle/snapshot.json"))
    score = attr.score(pred, pinned(folder, "dev-actual.json"), shape,
                       SimpleNamespace(shape=oracle), origin)
    score["error"] = 100*abs(mu-truth)/truth
    # The local yaw reference differs, so omit the auxiliary shape ranking.
    values = metrics(score)
    del values["pose_regret"], values["region_regret"]
    return dict(metrics=values, collision_iou=iou(rotate(shape, angle, origin=(0, 0)), oracle),
                registration_deg=angle, four=score["four"], mpc_choice=score["mpc_choice"], mu=mu)


def clean_load(root, loop=None):
    import m51_freeze

    folder = loop or root/"p1-84/run1/live1"
    result = json.loads((folder/"result.json").read_bytes())
    if result["reason"] not in ("stop", "budget") or not result.get("task"):
        raise ValueError("unsuccessful terminal loop")
    final = result["final"]
    if Path(final["path"]).name != final["path"] or final["frame"] != result["frame"]:
        raise ValueError("bad terminal receipt")
    with (folder/"station.audit").open() as stream:
        session = json.loads(next(stream))["lifecycle"]
        expected = dict(event="session", fixture="m5.1", seed=24, split="dev",
                        profile="B", engine="mujoco", mujoco="4.1.0")
        if not expected.items() <= session.items() or session["asset"]["generator"] != "notched-1":
            raise ValueError("wrong loop block")
        sequence = []
        for line in stream:
            event = json.loads(line)
            if event.get("event") == "request":
                request = json.loads(event["data"])
                if request.get("op") == "end_exploration":
                    sequence.append(request["snapshot_sha256"])
            life = event.get("lifecycle", {})
            if life.get("event") == "end_exploration":
                sequence.append(life["frame"])
            if life.get("event") == "task_reveal":
                sequence.append(life["reply"])
    if sequence != [final["sha256"], final["frame"], result["task"]]:
        raise ValueError("unbound freeze")
    bundle = m51_freeze.load(folder/final["path"], final["sha256"])
    return dict(frame=final["frame"], sha256=final["sha256"], path=final["path"],
                members=len(bundle),
                evaluations=[evaluate_world(bundle.world(i), root/"p1-88/main.qbT46k/paired")
                             for i in range(len(bundle))])


def budgets(root, panda, out):
    import tempfile

    source = root/"p1-90/paired90"
    panda_hash = hashlib.sha256(panda.read_bytes()).hexdigest()
    runs, cache, gains = {}, {}, {}
    from m51_ablation_report import build, SEEDS

    for audit in build(source, SEEDS, [])["rows"]:
        seed, limit, arm = audit["seed"], audit["budget_ms"], audit["arm"]
        key = f"{seed}-{limit}/{arm}"
        if audit["status"] != "ok":
            runs[key] = {k: audit[k] for k in ("status", "failure") if k in audit}
            continue
        path = source/key
        digest = audit["sha256"]
        x = checked(path/"result.json", digest)
        if (x["seed"], x["budget_ms"], x["arm"], x["block"], x["panda"]) != (
                seed, limit, arm, "m5.1/B/dev/notched-1/24/mujoco", panda_hash):
            raise ValueError(f"wrong block {key}")
        fields = ("arm", "budget_ms", "seed", "frame", "block", "actor", "code",
                  "menu_sha256", "panda", "wall_s", "total_s", "allowed", "used")
        row = runs[key] = {k: x[k] for k in fields if k in x}
        row.update(sha256=digest, status=run_status(x))
        if row["status"] != "available":
            continue
        if not 0 <= x["frame"] <= limit:
            raise ValueError(f"invalid frame {key}")
        saved = x["estimate"]
        if saved["belief"]["values"]["table_friction"] != x["mu"]:
            raise ValueError(f"wrong friction {key}")
        signature = json.dumps(saved, sort_keys=True)
        if signature not in cache:
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                cache[signature] = evaluate_estimate(
                    saved, panda, Path(tmp)/"world", root/"p1-88/main.qbT46k/paired")
        row.update(cache[signature], status="scored")
        if limit:
            base = runs[f"{seed}-0/{arm}"]
            if base["status"] == "scored" and all(
                    base[k] == row[k] for k in ("actor", "menu_sha256", "code")):
                gains[key] = {k: base["metrics"][k]-v for k, v in row["metrics"].items()}
    contrasts = {}
    for key, row in runs.items():
        block, arm = key.split("/")
        if arm in ("D", "E", "F", "G", "traditional") and row.get("budget_ms"):
            gain = arm_gain(runs[block+"/C"], row)
            if gain is not None:
                contrasts[key] = gain
    return dict(runs=runs, gain_vs_zero=gains, gain_vs_C=contrasts)


def arm_gain(base, row):
    if base["status"] != "scored" or row["status"] != "scored":
        return None
    if any(base[k] != row[k] for k in ("actor", "code", "menu_sha256", "seed", "budget_ms", "frame")):
        return None
    return {k: base["metrics"][k]-v for k, v in row["metrics"].items()}


def verdict(replacements, diagnostics):
    est = replacements["estimated"]
    truth = est["truth"]["mean_mm"]["delta"]["dev"]
    choice = est["after"]["four_mm"]["delta"]["dev"]
    grad = [v["mse_gain"] for k, v in diagnostics["equal"].items() if k.startswith("grad-")]
    coverage = diagnostics["probability"][1]["weighted"]["coverage"]
    return dict(blind="not_run", engineering="public_freeze_and_replay_only",
                geometry_generalization="insufficient", identifiability="insufficient",
                truth_always_improves_prediction="negative_dev24" if truth < 0 else "insufficient",
                after_improves_choice="no_gain_dev24" if choice <= 0 else "gain_dev24",
                active_agent="insufficient", formal_equal_compute="missing",
                equal_grad_transfer="negative_dev24" if max(grad) < 0 else "inconclusive",
                weighted_short_coverage="negative" if coverage == 0 else "inconclusive",
                budget_generalization="insufficient")


def run_status(row):
    if (any(row.get(k) for k in ("error", "failed", "failure", "timeout", "aborted"))
            or row.get("ok") is False or row.get("success") is False
            or row.get("status", "ok") not in ("ok", "success", "completed")):
        return "failed"
    return "available" if row.get("estimate") else "no_estimate"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "panda", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--loop", type=Path)
    parser.add_argument("--optim-replay", type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    r = replacements(args.root/"p1-88/main.qbT46k/paired")
    d = diagnostics(args.root, args.optim_replay)
    report = dict(version="m5.1-public-91-v1", pins=PINS, verdict=verdict(r, d),
                  replacements=r, diagnostics=d, frozen84=clean_load(args.root, args.loop),
                  budget90=budgets(args.root, args.panda, args.out))
    (args.out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
