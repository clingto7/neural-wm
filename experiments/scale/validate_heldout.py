"""Score frozen checkpoints on the 108 official validation scenes unused in training diagnostics."""
import argparse
import csv
from pathlib import Path
import tempfile

import numpy as np
import torch

from experiments.dynamics.model import CHECKPOINT, LocalImpulseGNN
from experiments.scale.fit import HERE, Samples, loss_pass, read_json


@torch.inference_mode()
def score(root, weights, output):
    cfg = read_json(HERE / "config.json")
    torch.set_num_threads(1)
    records = [r for r in read_json(root / "manifest.json")["scenes"]
               if r["split"] == "validation" and 12 <= r["row"] < 120]
    if sorted(r["row"] for r in records) != list(range(12, 120)):
        raise ValueError("expected validation rows 12 through 119")
    models = {}
    for method, path in weights.items():
        state = torch.load(path, weights_only=True, map_location="cpu")
        model = LocalImpulseGNN(state["width"])
        model.load_state_dict(state["state_dict"])
        models[method] = model.eval()
    fields = ("checkpoint", "scene", "graphs", "active_bodies", "one_step_loss")
    rows = []
    for record in records:
        with tempfile.TemporaryDirectory() as work:
            data = Samples(Path(work), [record], root, cfg)
            for name, model in models.items():
                loss, _ = loss_pass(model, data, cfg, range(len(data.items)))
                rows.append([name, record["scene"], len(data.items), sum(data.body_counts), loss])
    for name in models:
        sample_rows = [r for r in rows if r[0] == name]
        graphs, bodies, losses = np.asarray([r[2:] for r in sample_rows]).T
        rows.append([name, "all108", int(graphs.sum()), int(bodies.sum()),
                     np.average(losses, weights=bodies)])
    with output.open("w") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    args = parser.parse_args()
    results = HERE / "results"
    if not (results / "full/run.json").is_file():
        raise ValueError("finish full training before scoring the selected checkpoint")
    matched = read_json(results / "full/samples.json")["expanded_best_update"]
    weights = {"released": CHECKPOINT, "six_best": results / "six/best.pt",
               "expanded_best": results / "expanded/best.pt",
               "full_equal_updates": results / "full" / f"update{matched:06d}.pt",
               "full_best": results / "full/best.pt"}
    score(args.data_root, weights, results / "validation-heldout.csv")
