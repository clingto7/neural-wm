"""Fit matched data/epoch controls with a fixed, disjoint validation set on CPU."""
import argparse
import csv
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from experiments.dynamics.model import CHECKPOINT, LocalImpulseGNN
from experiments.dynamics.scene import DATA, load_scene
from experiments.dynamics.train import batch_loss, frames, sample


HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text())


def selected_frames(scene, row):
    impact = row["impact_frame"]
    if impact is None:
        # Passing the strongest existing peak adds no extra frames.
        dv = np.diff(scene.arrays["velocities"], axis=0) - scene.gravity * scene.dt
        impact = int(np.argmax(np.linalg.norm(dv, axis=2).max(1)))
    return frames(scene, impact)


class Samples:
    """One memory-mapped cache per dtype; retain tensor views for shuffled access."""
    def __init__(self, path, rows, data, cfg):
        cache = {kind: (path / f"{kind}.bin").open("wb") for kind in ("float32", "int64")}
        specs = []
        self.counts = {}
        self.body_counts = []
        try:
            for row in rows:
                scene = load_scene(data / row["path"], cfg["count"])
                self.dt = scene.dt
                chosen = selected_frames(scene, row)
                n = len(specs)
                for t in chosen:
                    item = sample(scene, t)
                    if item is None:
                        continue
                    self.body_counts.append(len(item[-1]))
                    desc = []
                    for tensor in (*item[0], *item[1:]):
                        array = tensor.numpy()
                        f = cache[array.dtype.name]
                        offset = f.tell() // array.itemsize
                        desc.append((array.dtype.name, offset, array.size, array.shape))
                        f.write(array.tobytes())
                    specs.append(desc)
                self.counts[row["scene"]] = {"sampled": len(chosen), "with_edges": len(specs)-n}
        finally:
            for f in cache.values():
                f.close()
        maps = {}
        for kind, file in cache.items():
            size = Path(file.name).stat().st_size // np.dtype(kind).itemsize
            maps[kind] = torch.from_file(file.name, shared=False, size=size, dtype=getattr(torch, kind))
        self.items = []
        for desc in specs:
            fields = [maps[kind].narrow(0, offset, size).view(shape)
                      for kind, offset, size, shape in desc]
            self.items.append((fields[:5], *fields[5:]))


def loss_pass(model, dataset, cfg, order, optimizer=None, after_update=None):
    total_loss, total_bodies, batch_means = 0., 0, []
    for start in range(0, len(order), cfg["batch_size"]):
        ids = order[start:start+cfg["batch_size"]]
        batch = [dataset.items[i] for i in ids]
        loss = batch_loss(model, batch, cfg["angular_weight"])
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
            if after_update is not None:
                after_update(1 + start // cfg["batch_size"])
        value = loss.item()
        if not math.isfinite(value):
            raise ValueError(f"nonfinite loss at batch offset {start}")
        bodies = sum(dataset.body_counts[i] for i in ids)
        total_loss += value * bodies
        total_bodies += bodies
        batch_means.append(value)
    return total_loss / total_bodies, float(np.mean(batch_means))


def fit(name, manifest_path):
    cfg = read_json(HERE / "config.json")
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    manifest = read_json(manifest_path)
    data = manifest_path.parent
    train_rows = [r for r in manifest["scenes"] if r["split"] == "train"]
    val_rows = [r for r in read_json(DATA / "manifest.json")["scenes"]
                if r["scene"] in cfg["validation_scenes"] and r["split"] == "validation"]
    if {r["scene"] for r in train_rows} & {r["scene"] for r in val_rows}:
        raise ValueError("validation/training scene overlap")
    required = 6 if name == "six" else 64
    if len(train_rows) != required or len({r["scene"] for r in train_rows}) != required:
        raise ValueError(f"{name} requires exactly {required} unique training scenes")
    output = HERE / "results" / name
    output.mkdir(parents=True, exist_ok=True)
    begun = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="neural-wm-samples-") as tmp:
        train = Samples(Path(tmp), train_rows, data, cfg)
        val_dir = Path(tmp) / "validation"
        val_dir.mkdir()
        val = Samples(val_dir, val_rows, DATA, cfg)
        print(name, len(train.items), "training samples and", len(val.items), "validation", flush=True)
        setup_seconds = time.monotonic() - begun
        metadata = dict(train=train.counts, validation=val.counts, setup_seconds=setup_seconds,
                        sample_cache_bytes=sum(p.stat().st_size for p in Path(tmp).rglob("*.bin")),
                        train_active_bodies=sum(train.body_counts), validation_active_bodies=sum(val.body_counts))
        (output / "samples.json").write_text(json.dumps(metadata, indent=2) + "\n")
        model = LocalImpulseGNN(cfg["width"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
        limit = cfg["control_epochs"] if name == "six" else cfg["maximum_expanded_epochs"]
        val_order = np.arange(len(val.items))
        best, patience_reference, improved_epoch, best_epoch = np.inf, np.inf, 0, 0
        with (output / "curve.csv").open("w") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["epoch", "optimizer_updates", "train_loss", "validation_loss",
                             "train_batch_mean", "elapsed_seconds"])
            for epoch in range(1, limit + 1):
                model.train()
                per_epoch = math.ceil(len(train.items) / cfg["batch_size"])

                def save_matched(local_step):
                    update = (epoch-1) * per_epoch + local_step
                    if update in (1170, 4680):
                        torch.save(dict(state_dict=model.state_dict(), width=cfg["width"], dt=train.dt,
                                        revision=manifest["revision"], epoch=epoch, updates=update),
                                   output / f"update{update:06d}.pt")

                train_loss, batch_mean = loss_pass(model, train, cfg, rng.permutation(len(train.items)),
                                                   optimizer, save_matched if name == "expanded" else None)
                model.eval()
                with torch.no_grad():
                    val_loss, _ = loss_pass(model, val, cfg, val_order)
                updates = epoch * math.ceil(len(train.items) / cfg["batch_size"])
                writer.writerow([epoch, updates, train_loss, val_loss, batch_mean, time.monotonic()-begun])
                f.flush()
                checkpoint = dict(state_dict=model.state_dict(), width=cfg["width"], dt=train.dt,
                                  revision=manifest["revision"], epoch=epoch, validation_loss=val_loss)
                if epoch in (18, 72):
                    torch.save(checkpoint, output / f"epoch{epoch:03d}.pt")
                if val_loss < best:
                    best, best_epoch = val_loss, epoch
                    torch.save(checkpoint, output / "best.pt")
                if val_loss < patience_reference * (1 - cfg["patience_relative_improvement"]):
                    improved_epoch, patience_reference = epoch, val_loss
                if epoch == 1 or epoch % 6 == 0:
                    print(name, epoch, train_loss, val_loss, updates, flush=True)
                if (name == "expanded" and epoch >= cfg["minimum_expanded_epochs"] and
                        epoch - improved_epoch >= cfg["patience_epochs"]):
                    break
        print(name, "best epoch", best_epoch, "validation", best, "last epoch", epoch, flush=True)


@torch.no_grad()
def score_checkpoints(manifest_path, full=False):
    """Report one-step body-weighted loss without using the additional validation rows for selection."""
    cfg = read_json(HERE / "config.json")
    torch.set_num_threads(cfg["threads"])
    manifest = read_json(manifest_path)
    rows = [r for r in manifest["scenes"] if r["split"] == "validation"]
    if len(rows) != 12:
        raise ValueError("the scale comparison uses exactly 12 validation scenes")
    results = HERE / "results"
    if full:
        paths = sorted((results / "full").glob("*.pt"))
        out = results / "full" / "validation.csv"
    else:
        paths = [CHECKPOINT, *sorted((results / "expanded").glob("*.pt")),
                 *sorted((results / "six").glob("*.pt"))]
        out = results / "validation.csv"
    metrics = []
    with tempfile.TemporaryDirectory(prefix="neural-wm-score-") as tmp:
        samples = Samples(Path(tmp), rows, manifest_path.parent, cfg)
        for path in paths:
            label = "original/epoch018" if path == CHECKPOINT else f"{path.parent.name}/{path.stem}"
            checkpoint = torch.load(path, weights_only=True, map_location="cpu")
            model = LocalImpulseGNN(checkpoint["width"])
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            start = 0
            grouped = {"original2": [], "additional10": [], "all12": []}
            for row in rows:
                scene = row["scene"]
                stop = start + samples.counts[scene]["with_edges"]
                loss, _ = loss_pass(model, samples, cfg, range(start, stop))
                count = sum(samples.body_counts[start:stop])
                metrics.append([label, scene, stop-start, count, loss])
                group = "original2" if scene in cfg["validation_scenes"] else "additional10"
                for key in (group, "all12"):
                    grouped[key].append((stop-start, count, loss))
                start = stop
            for key, values in grouped.items():
                graphs, counts, losses = np.array(values).T
                metrics.append([label, key, int(graphs.sum()), int(counts.sum()), np.average(losses, weights=counts)])
    with out.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["checkpoint", "scene_or_subset", "graphs", "active_bodies", "one_step_loss"])
        writer.writerows(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("six", "expanded", "score", "score-full"))
    parser.add_argument("--manifest", type=Path, default=DATA / "manifest.json")
    args = parser.parse_args()
    if args.name in ("score", "score-full"):
        score_checkpoints(args.manifest.resolve(), full=args.name=="score-full")
    else:
        fit(args.name, args.manifest.resolve())
