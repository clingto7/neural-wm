"""Measure CUDA precision drift against a CPU FP32 gradient on the same cached graphs."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from experiments.budget.cache import GraphCache, SCHEMA
from experiments.budget.train import CONFIG, error_sums
from experiments.dynamics.model import LocalImpulseGNN


def loss_gradient(model, batch, angular_weight, precision):
    torch.set_float32_matmul_precision("high" if precision == "tf32" else "highest")
    model.zero_grad(set_to_none=True)
    sse, count = error_sums(model, batch, angular_weight, precision)
    loss = sse / count
    loss.backward()
    grad = torch.cat([p.grad.detach().flatten() for p in model.parameters()]).cpu().double()
    if not torch.isfinite(loss) or not torch.isfinite(grad).all():
        raise ValueError(f"Nonfinite loss or gradient for {precision}")
    return loss.item(), grad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--width", type=int, choices=(48, 96), default=48)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cpu-only", action="store_true", help="print the CPU reference only")
    args = parser.parse_args()
    if not args.cpu_only and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --cpu-only for the reference.")
    cfg = json.loads(CONFIG.read_text())
    meta = json.loads((args.cache / "meta.json").read_text())
    data = GraphCache(args.cache / "train", torch.device("cpu"), resident=False)
    if meta["schema"] != SCHEMA or meta["graphs"]["train"] != len(data.sizes):
        parser.error("The training cache does not match its metadata.")
    if not 1 <= args.batch_size <= len(data.sizes):
        parser.error("--batch-size must be between 1 and the training graph count")
    ids = np.random.default_rng(cfg["seed"]).choice(len(data.sizes), args.batch_size, replace=False)
    cpu_batch = data.batch(ids)
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    model = LocalImpulseGNN(args.width)
    loss, grad = loss_gradient(model, cpu_batch, cfg["angular_weight"], "fp32")
    print(json.dumps(dict(device="cpu", precision="fp32", torch_version=str(torch.__version__),
                          manifest_sha256=meta["manifest_sha256"], seed=cfg["seed"], width=args.width,
                          graph_ids=ids.tolist(), loss=loss, gradient_l2=grad.norm().item())), flush=True)
    if args.cpu_only:
        return
    gpu_batch = tuple(t.cuda() for t in cpu_batch)
    gpu_model = copy.deepcopy(model).cuda()
    for precision in ("fp32", "tf32", "bf16"):
        result = dict(device=torch.cuda.get_device_name(), precision=precision,
                      capability=list(torch.cuda.get_device_capability()), cuda_version=torch.version.cuda)
        if ((precision == "tf32" and result["capability"][0] < 8)
                or (precision == "bf16" and not torch.cuda.is_bf16_supported())):
            print(json.dumps(dict(**result, skipped="unsupported precision")))
            continue
        value, gpu_grad = loss_gradient(gpu_model, gpu_batch, cfg["angular_weight"], precision)
        diff = gpu_grad - grad
        print(json.dumps(dict(**result, loss=value, loss_abs_delta=abs(value-loss),
                              loss_relative_delta=abs(value-loss)/max(abs(loss), 1e-30),
                              grad_max_abs_delta=diff.abs().max().item(),
                              grad_relative_l2=(diff.norm()/grad.norm().clamp_min(1e-30)).item())), flush=True)


if __name__ == "__main__":
    main()
