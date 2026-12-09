"""Full 960-scene breadth run. Train samples stay on disk; memory holds only the batch."""
import argparse
from array import array
import csv
import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import struct
import tempfile
import time

import numpy as np
import torch

from experiments.dynamics.model import LocalImpulseGNN
from experiments.dynamics.scene import load_scene
from experiments.dynamics.train import batch_loss, sample
from .fit import HERE, Samples, loss_pass, read_json, selected_frames


class DiskGraphs:
    """A record holds integer fields followed by float fields, with a shape header."""
    def __init__(self, path):
        self.file = path.open("w+b")
        self.offsets = array("q", [0])
        self.fields = None

    def append(self, item):
        tensors = (*item[0], *item[1:])
        if self.fields is None:
            self.fields = sorted(((i, t.dtype, t.ndim) for i, t in enumerate(tensors)),
                                 key=lambda spec: spec[1] != torch.int64)
            dims = sum(ndim for _, _, ndim in self.fields)
            # Round the header length up to a multiple of eight bytes.
            self.header = struct.Struct("<" + "I" * dims + ("4x" if dims % 2 else ""))
        shape = [d for i, _, _ in self.fields for d in tensors[i].shape]
        self.file.write(self.header.pack(*shape))
        for i, _, _ in self.fields:
            self.file.write(tensors[i].numpy().tobytes())
        self.offsets.append(self.file.tell())

    def __len__(self):
        return len(self.offsets)-1

    def __getitem__(self, i):
        start, stop = self.offsets[i], self.offsets[i+1]
        self.file.seek(start)
        raw = bytearray(stop-start)
        if self.file.readinto(raw) != len(raw):
            raise OSError("incomplete sample cache record")
        dims = iter(self.header.unpack_from(raw))
        fields = [None] * len(self.fields)
        offset = self.header.size
        for ix, dtype, ndim in self.fields:
            shape = tuple(next(dims) for _ in range(ndim))
            size = math.prod(shape)
            view = torch.frombuffer(raw, dtype=dtype, count=size, offset=offset)
            fields[ix] = view.view(shape)
            offset += size * view.element_size()
        return (fields[:5], *fields[5:])


def validate(model, fixed, diagnostic, cfg):
    model.eval()
    with torch.no_grad():
        selected, _ = loss_pass(model, fixed, cfg, range(len(fixed.items)))
        extra, _ = loss_pass(model, diagnostic, cfg, range(len(diagnostic.items)))
    model.train()
    return selected, extra


def run_full(root):
    cfg = read_json(HERE / "config.json")
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    manifest = read_json(root / "manifest.json")
    train_rows = [r for r in manifest["scenes"] if r["split"] == "train"]
    val_rows = [r for r in manifest["scenes"] if r["split"] == "validation" and r["row"] < 12]
    fixed = [r for r in val_rows if r["scene"] in cfg["validation_scenes"]]
    extra = [r for r in val_rows if r["scene"] not in cfg["validation_scenes"]]
    if (len(train_rows), len(fixed), len(extra)) != (960, 2, 10):
        raise ValueError("need 960 train / two original and ten independent validation scenes")
    if len({r["scene"] for r in train_rows + val_rows}) != 972:
        raise ValueError("repeated scene in training or validation")
    expanded = torch.load(HERE / "results/expanded/best.pt", weights_only=True)
    with (HERE / "results/expanded/curve.csv").open() as f:
        curve = list(csv.DictReader(f))
    expanded_best_update = int(curve[expanded["epoch"]-1]["optimizer_updates"])
    milestones = set(cfg["full_matched_updates"]) | {expanded_best_update}
    # Guarantee a same-update comparison with the smaller run's best checkpoint.
    min_updates = max(cfg["full_min_updates"], min(expanded_best_update, cfg["full_max_updates"]))
    output = HERE / "results/full"
    output.mkdir(exist_ok=True, parents=True)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="neural-wm-full-") as work:
        tmp = Path(work)
        store = DiskGraphs(tmp / "training.bin")
        counts, active_counts = {}, array("H")
        for i, row in enumerate(train_rows):
            scene = load_scene(root / row["path"], cfg["count"])
            chosen = selected_frames(scene, row)
            before = len(store)
            for t in chosen:
                item = sample(scene, t)
                if item is not None:
                    active_counts.append(len(item[-1]))
                    store.append(item)
            counts[row["scene"]] = {"sampled": len(chosen), "with_edges": len(store)-before}
            if (i+1) % 120 == 0:
                print("cache scenes", i+1, "graphs", len(store), flush=True)
        for group in ("fixed", "diagnostic"):
            (tmp / group).mkdir()
        val = Samples(tmp / "fixed", fixed, root, cfg)
        diagnostic = Samples(tmp / "diagnostic", extra, root, cfg)
        meta = dict(train=counts, validation=val.counts, diagnostic_validation=diagnostic.counts,
                    train_active_bodies=sum(active_counts), validation_active_bodies=sum(val.body_counts),
                    diagnostic_active_bodies=sum(diagnostic.body_counts), expanded_best_update=expanded_best_update,
                    minimum_updates=min_updates, matched_updates=sorted(milestones),
                    sample_cache_bytes=sum(p.stat().st_size for p in tmp.rglob("*.bin")),
                    setup_seconds=time.monotonic()-started)
        (output / "samples.json").write_text(json.dumps(meta, indent=2)+"\n")
        model = LocalImpulseGNN(cfg["width"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
        step, epoch, improved_step = 0, 0, 0
        best, patience_reference = np.inf, np.inf
        weighted_loss, body_count, seen = 0., 0, 0
        with (output / "curve.csv").open("w") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["epoch", "epoch_equivalent", "optimizer_updates", "examples_seen",
                             "train_active_bodies", "train_loss", "validation_loss", "additional10_loss",
                             "elapsed_seconds"])
            while step < cfg["full_max_updates"]:
                epoch += 1
                order = rng.permutation(len(store))
                for start in range(0, len(order), cfg["batch_size"]):
                    ids = order[start:start+cfg["batch_size"]]
                    loss = batch_loss(model, [store[i] for i in ids], cfg["angular_weight"])
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
                    optimizer.step()
                    step += 1
                    seen += len(ids)
                    value = loss.item()
                    if not math.isfinite(value):
                        raise ValueError(f"nonfinite train loss at update {step}")
                    bodies = sum(active_counts[i] for i in ids)
                    weighted_loss += value*bodies
                    body_count += bodies
                    if step in milestones or step % cfg["full_validation_interval"] == 0:
                        checkpoint = dict(state_dict=model.state_dict(), width=cfg["width"], dt=scene.dt,
                                          revision=manifest["revision"], epoch=epoch, updates=step)
                    if step in milestones:
                        torch.save(checkpoint, output / f"update{step:06d}.pt")
                    if step % cfg["full_validation_interval"] == 0:
                        val_loss, diagnostic_loss = validate(model, val, diagnostic, cfg)
                        writer.writerow([epoch, seen/len(store), step, seen, body_count,
                                         weighted_loss/body_count, val_loss, diagnostic_loss,
                                         time.monotonic()-started])
                        f.flush()
                        if val_loss < best:
                            best, best_step = val_loss, step
                            torch.save(dict(**checkpoint, validation_loss=val_loss), output / "best.pt")
                        if val_loss < patience_reference*(1-cfg["patience_relative_improvement"]):
                            improved_step, patience_reference = step, val_loss
                        print("full", step, val_loss, diagnostic_loss, flush=True)
                        weighted_loss, body_count = 0., 0
                        if step >= min_updates and step-improved_step >= cfg["full_patience_updates"]:
                            break
                    if step >= cfg["full_max_updates"]:
                        break
                else:
                    continue
                break
        store.file.close()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        summary = dict(optimizer_updates=step, examples_seen=seen, epoch_equivalent=seen/len(store),
                       best_update=best_step, best_validation_loss=best,
                       elapsed_seconds=time.monotonic()-started,
                       peak_rss_bytes=rss if sys.platform=="darwin" else rss*1024,
                       trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                       last_patience_reset_update=improved_step,
                       stop_reason="max_updates" if step==cfg["full_max_updates"] else "validation_patience",
                       sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.glob("*.pt"))})
        (output / "run.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    run_full(parser.parse_args().data_root)
