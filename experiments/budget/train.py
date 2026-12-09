"""Fixed-exposure MOVi-A training. Use prepare, bench, then fit (automatically resumes)."""
import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from experiments.budget.cache import GraphCache, prepare
from experiments.dynamics.model import LocalImpulseGNN


CONFIG = Path(__file__).with_name("config.json")


class GraphOrder:
    """A seeded permutation per pass, with graph batches continuing across pass boundaries."""
    def __init__(self, total, seed):
        self.total, self.seed, self.pass_number = total, seed, -1

    def take(self, seen, n):
        blocks = []
        while n:
            epoch, offset = divmod(seen, self.total)
            if epoch != self.pass_number:
                self.order = np.random.default_rng(np.random.SeedSequence([self.seed, epoch])).permutation(self.total)
                self.pass_number = epoch
            take = min(n, self.total-offset)
            blocks.append(self.order[offset:offset+take])
            seen += take
            n -= take
        return np.concatenate(blocks)


def error_sums(model, batch, angular_weight, precision):
    node, index, edge, owners, body = batch
    with torch.autocast(device_type=node.device.type, dtype=torch.bfloat16, enabled=precision=="bf16"):
        impulse = model(node, index, edge[:, :10], edge[:, 10:19].reshape(-1,3,3), edge[:, 19])
    impulse = impulse.float()
    i, j = owners
    momentum = torch.zeros_like(body[:, :3]).index_add(0, i, -impulse).index_add(0, j, impulse)
    torque = torch.zeros_like(momentum).index_add(0, i, torch.cross(edge[:,20:23], -impulse, dim=1))
    torque = torque.index_add(0, j, torch.cross(edge[:,23:26], impulse, dim=1))
    dv = momentum*body[:, :1] - body[:,10:13]
    dw = torch.bmm(body[:,1:10].reshape(-1,3,3), torque[:, :, None]).squeeze(2) - body[:,13:16]
    active = body[:,16:17]
    sse = ((dv.square()+angular_weight*dw.square())*active).sum()
    return sse, active.sum()*3


@torch.no_grad()
def score(model, data, cfg, precision):
    model.eval()
    totals = torch.zeros(2, dtype=torch.float64, device=data.device)
    for start in range(0, len(data.sizes), cfg["batch_size"]):
        ids = np.arange(start, min(start+cfg["batch_size"], len(data.sizes)))
        totals += torch.stack(error_sums(model, data.batch(ids), cfg["angular_weight"], precision)).double()
    model.train()
    return (totals[0]/totals[1]).item()


def atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        write(temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save(path, state):
    atomic(path, lambda dest: torch.save(state, dest))


def cpu_weights(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def public_outputs(output, recovery):
    for name in ("best", "last", "matched"):
        if recovery[name] is not None:
            save(output / f"{name}.pt", recovery[name])
    def curve(path):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=recovery["history"][0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(recovery["history"])
    if recovery["history"]:
        atomic(output / "curve.csv", curve)


def learning_rate(cfg, step):
    if step <= cfg["matched_update"]:
        return cfg["learning_rate"]
    total = cfg["graph_presentations"] // cfg["batch_size"]
    progress = (step - cfg["matched_update"]) / (total - cfg["matched_update"])
    return cfg["final_learning_rate"] + .5 * (cfg["learning_rate"] - cfg["final_learning_rate"]) * (
        1 + math.cos(math.pi * progress))


def run(args):
    cfg = json.loads(CONFIG.read_text())
    meta = json.loads((args.cache / "meta.json").read_text())
    device = torch.device(args.device)
    if args.precision=="bf16" and (device.type!="cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("bf16 requires a CUDA device with bfloat16 support")
    if args.strict:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    torch.set_float32_matmul_precision("high" if device.type=="cuda" and args.precision=="tf32" else "highest")
    model = LocalImpulseGNN(args.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    resident = device.type=="cuda" and args.cache_mode=="resident"
    graphs = GraphCache(args.cache / "train", device, resident)
    order = GraphOrder(len(graphs.sizes), cfg["seed"])
    batch_size = cfg["batch_size"]
    target = cfg["graph_presentations"]
    assert target % batch_size == 0
    steps = target // batch_size
    mode = args.command
    if mode=="bench":
        steps = args.warmup + args.measure
    else:
        selection = GraphCache(args.cache / "select", device, resident)
        diagnostic = GraphCache(args.cache / "diagnostic", device, resident)
    output = args.output / f"w{args.width}" if mode=="fit" else None
    signature = dict(config=cfg, width=args.width, precision=args.precision, strict=args.strict,
                     manifest_sha256=meta["manifest_sha256"], schema=meta["schema"])
    history, best, last, matched = [], None, None, None
    start, elapsed = 0, 0.
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    if mode=="fit" and (output / "resume.pt").is_file():
        state = torch.load(output / "resume.pt", map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("resume settings differ from requested run")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best, last, matched = (state[k] for k in ("history","best","last","matched"))
        start, elapsed = state["update"], state["elapsed_seconds"]
        totals.copy_(state["interval_totals"])
        public_outputs(output, state)
        print("resume", start, "updates", start*batch_size, "graphs", flush=True)
    if mode=="fit" and start==steps:
        return
    began = time.monotonic()
    for step in range(start+1, steps+1):
        lr = learning_rate(cfg, step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        ids = order.take((step-1)*batch_size, batch_size)
        sse, denom = error_sums(model, graphs.batch(ids), cfg["angular_weight"], args.precision)
        optimizer.zero_grad(set_to_none=True)
        (sse/denom).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_norm"])
        optimizer.step()
        totals += torch.stack((sse.detach(), denom)).double()
        if mode=="bench":
            if step==args.warmup:
                if device.type=="cuda":
                    torch.cuda.synchronize(device)
                began = time.monotonic()
            continue
        select = (step % cfg["selection_interval"] == 0 or step in (steps,cfg["matched_update"]))
        stopping = args.stop_after is not None and step >= args.stop_after
        recover = select or step % cfg["recovery_interval"] == 0 or stopping
        if not recover:
            continue
        wall = elapsed + time.monotonic()-began
        mean = (totals[0]/totals[1]).item()
        if not math.isfinite(mean):
            raise ValueError(f"nonfinite train loss at update {step}")
        if select:
            selected = score(model, selection, cfg, args.precision)
            diagnostic_loss = score(model, diagnostic, cfg, args.precision)
            if not all(math.isfinite(x) for x in (selected,diagnostic_loss)):
                raise ValueError(f"nonfinite validation at update {step}")
            history.append(dict(update=step, exposure=step*batch_size, learning_rate=lr, passes=step*batch_size/len(graphs.sizes),
                                train_loss=mean, selection_loss=selected, additional10_loss=diagnostic_loss,
                                elapsed_seconds=wall))
            last = dict(state_dict=cpu_weights(model), width=args.width, dt=meta["dt"],
                        revision=meta["revision"], update=step, exposure=step*batch_size,
                        validation_loss=selected)
            if best is None or selected < best["validation_loss"]:
                best = last
            if step==cfg["matched_update"]:
                matched = last
            totals.zero_()
        recovery = dict(signature=signature, model=cpu_weights(model), optimizer=optimizer.state_dict(),
                        update=step, elapsed_seconds=wall, history=history, interval_totals=totals.cpu(),
                        best=best, last=last, matched=matched)
        save(output / "resume.pt", recovery)
        if select:
            public_outputs(output, recovery)
        print(f"w{args.width} update={step}/{steps} exposure={step*batch_size} train={mean:.6f} lr={lr:.7g} seconds={wall:.1f}",
              flush=True)
        if stopping:
            return
    if mode=="bench":
        if device.type=="cuda":
            torch.cuda.synchronize(device)
        seconds = time.monotonic()-began
        print(json.dumps(dict(width=args.width, device=str(device), precision=args.precision,
            steps=args.measure, seconds=seconds, graphs_per_second=args.measure*batch_size/seconds,
            projected_fit_hours=seconds/args.measure*(target/batch_size)/3600,
            gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
            mean_loss=(totals[0]/totals[1]).item())), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("--data", type=Path, required=True)
    prep.add_argument("--cache", type=Path, required=True)
    for mode in ("fit", "bench"):
        p = subs.add_parser(mode)
        p.add_argument("--cache", type=Path, required=True)
        p.add_argument("--width", type=int, choices=[48,96], required=True)
        p.add_argument("--device", default="cuda")
        p.add_argument("--precision", choices=["tf32","fp32","bf16"], default="tf32")
        p.add_argument("--strict", action="store_true", help="enforce PyTorch deterministic operators")
        p.add_argument("--cache-mode", choices=["resident","host"], default="resident")
        if mode=="bench":
            p.add_argument("--warmup", type=int, default=5)
            p.add_argument("--measure", type=int, default=30)
        else:
            p.add_argument("--output", type=Path, required=True)
            p.add_argument("--stop-after", type=int, help="checkpoint and exit after this absolute update")
    args = parser.parse_args()
    if args.command=="prepare":
        prepare(args.data, args.cache)
    elif args.command=="fit":
        folder = args.output / f"w{args.width}"
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / ".writer.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args)
    else:
        if args.warmup < 1 or args.measure < 1:
            parser.error("benchmark requires positive warmup and measurement counts")
        run(args)


if __name__=="__main__":
    main()
