"""Check validation epoch selection across adjacent seeds on the original six scenes."""
import csv
import math
from pathlib import Path
import tempfile

import numpy as np
import torch

from experiments.dynamics.model import LocalImpulseGNN
from experiments.dynamics.scene import DATA
from experiments.scale.fit import HERE, Samples, loss_pass, read_json


def repeat(seed, cfg, train, val):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = LocalImpulseGNN(cfg["width"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    batches = math.ceil(len(train.items) / cfg["batch_size"])
    order = np.arange(len(val.items))
    rows = []
    for epoch in range(1, cfg["control_epochs"] + 1):
        model.train()
        train_loss, _ = loss_pass(model, train, cfg, rng.permutation(len(train.items)), optimizer)
        model.eval()
        with torch.no_grad():
            validation_loss, _ = loss_pass(model, val, cfg, order)
        rows.append(dict(seed=seed, epoch=epoch, optimizer_updates=epoch*batches,
                         train_loss=train_loss, validation_loss=validation_loss))
    return rows


def write_csv(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    cfg = read_json(HERE / "config.json")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    records = read_json(DATA / "manifest.json")["scenes"]
    train_rows = [r for r in records if r["split"] == "train"]
    val_rows = [r for r in records if r["split"] == "validation" and r["scene"] in cfg["validation_scenes"]]
    if len(train_rows) != 6 or len(val_rows) != 2:
        raise ValueError("This control requires the original six train and two validation scenes")
    base_seed = cfg["seed"]
    with (HERE / "results/six/curve.csv").open() as source:
        baseline = [dict(seed=base_seed, epoch=int(r["epoch"]), optimizer_updates=int(r["optimizer_updates"]),
                         train_loss=float(r["train_loss"]), validation_loss=float(r["validation_loss"]))
                    for r in csv.DictReader(source)]
    if [r["epoch"] for r in baseline] != list(range(1, cfg["control_epochs"]+1)):
        raise ValueError("Incomplete six-scene reference curve")
    output = HERE / "results/seed-control"
    output.mkdir(exist_ok=True, parents=True)
    curves = [baseline]
    with tempfile.TemporaryDirectory(prefix="neural-wm-seed-control-") as work:
        root = Path(work)
        val_path = root / "validation"
        val_path.mkdir()
        train = Samples(root, train_rows, DATA, cfg)
        val = Samples(val_path, val_rows, DATA, cfg)
        for seed in (base_seed+1, base_seed+2):
            rows = repeat(seed, cfg, train, val)
            curves.append(rows)
            print(f"Finished {seed}, {len(rows)} epochs", flush=True)
    write_csv(output / "curves.csv", [r for rows in curves for r in rows])
    summary = []
    for rows in curves:
        best = min(rows, key=lambda r: r["validation_loss"])
        for name, row in (("epoch18", rows[17]), ("best", best), ("epoch72", rows[-1])):
            summary.append(dict(selection=name, **row))
    write_csv(output / "summary.csv", summary)


if __name__ == "__main__":
    main()
