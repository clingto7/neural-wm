"""Single-object SAM2.1 masks, Hunyuan3D 2.1 and low-poly mesh in local metres."""

import argparse
import hashlib
from pathlib import Path

import numpy as np



def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def select(masks, confidence, prior):
    area = masks.sum((1, 2))
    overlap = (masks & prior).sum((1, 2))
    iou = overlap / np.maximum(area + prior.sum() - overlap, 1)
    valid = (area > prior.sum() * 0.35) & (area < prior.sum() * 2.5) & (iou > 0.25)
    if not valid.any():
        raise ValueError("SAM lost the foreground")
    return masks[np.where(valid, iou + confidence * 0.25, -np.inf).argmax()]


def segment(obs, weights, device, *, seed=None):
    import torch
    import torch.nn.functional as fn
    from transformers import Sam2Model

    model = (
        Sam2Model.from_pretrained(str(weights), local_files_only=True).to(device).eval()
    )
    rgb = obs["rgb"]
    h, w = rgb.shape[2:4]
    if seed is None:
        y, x = np.mgrid[:h, :w]
        rays = (
            np.stack([x + 0.5, y + 0.5, np.ones_like(x)], -1)
            @ np.linalg.inv(obs["k"]).T
        )
        z = (obs["eye"] + obs["depth"][..., None] * (rays @ obs["camera"]))[..., 2]
        seed = z > np.nanmedian(z) + 0.005
        if not seed.any():
            raise ValueError("no object above support")
    with torch.inference_mode():

        def frame(image, prior):
            # Prompt from initial depth, then previous SAM mask only.
            yy, xx = np.nonzero(prior)
            uv = np.stack(
                [np.quantile(xx, [0.25, 0.5, 0.75]), np.full(3, np.median(yy))], 1
            )
            pts = torch.as_tensor(
                uv / [w, h] * 1024, dtype=torch.float32, device=device
            )
            pixels = (
                torch.as_tensor(image.copy(), device=device)
                .permute(2, 0, 1)[None]
                .float()
                / 255
            )
            pixels = fn.interpolate(
                pixels, (1024, 1024), mode="bilinear", align_corners=False
            )
            mean = pixels.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            std = pixels.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            out = model(
                pixel_values=(pixels - mean) / std,
                input_points=pts[None, :, None, :],
                multimask_output=True,
            )
            logits = out.pred_masks[0].flatten(0, 1)
            masks = (
                fn.interpolate(
                    logits[None].float(), (h, w), mode="bilinear", align_corners=False
                )[0]
                > 0
            )
            return select(
                masks.cpu().numpy(),
                out.iou_scores.flatten().float().cpu().numpy(),
                prior,
            )

        first = frame(rgb[0, 0], seed)
        tracks = []
        for clip in rgb:
            track = [first]
            for image in clip[1:]:
                track.append(frame(image, track[-1]))
            tracks.append(track)
    return np.stack(tracks)


def shape(obs, masks, weights, output):
    import torch
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
    from PIL import Image

    torch.manual_seed(42)
    rgba = Image.fromarray(
        np.dstack((obs["rgb"][0, 0], masks[0, 0].astype("uint8") * 255))
    )
    rgba.save(output / "input.png")
    model = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(str(weights.resolve()))
    mesh = model(
        image=rgba, num_inference_steps=30, guidance_scale=5.0, octree_resolution=256
    )[0]
    mesh.export(output / "raw.glb")


def build(obs, masks, mesh):
    from geometry import align
    # Hunyuan GLB is Y-up. Box prior chooses the thinnest OBB axis as vertical.
    import trimesh

    # GLB splits vertices at normal/UV seams. Antialias needs shared edge IDs.
    mesh.merge_vertices(merge_norm=True, merge_tex=True)
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise ValueError("expected a closed, consistently wound box mesh")
    transform, _ = trimesh.bounds.oriented_bounds(mesh)
    mesh.apply_transform(transform)
    mesh.vertices = np.asarray(mesh.vertices)[:, [2, 1, 0]] * [-1, 1, 1]
    result = align(
        obs["depth"],
        masks[0, 0],
        obs["k"],
        obs["eye"],
        obs["camera"],
        np.asarray(mesh.vertices),
    )
    result["faces"] = np.asarray(mesh.faces, dtype=np.int32)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sam", "shape", "build"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = args.root
    path = root / "observations.npz"
    obs = np.load(path)
    if set(obs.files) != {"rgb", "depth", "k", "eye", "camera"}:
        raise ValueError("unexpected observation keys")
    if args.stage == "sam":
        masks = segment(obs, args.weights, args.device)
        np.savez_compressed(
            root / "sam.npz",
            mask=masks,
            source=digest(path),
            weights=digest(args.weights / "model.safetensors"),
        )
        return
    sam = np.load(root / "sam.npz")
    if sam["source"] != digest(path):
        raise ValueError("SAM input mismatch")
    if args.stage == "shape":
        shape(obs, sam["mask"], args.weights, root)
        return
    import trimesh

    mesh = trimesh.load(root / "low.glb", force="mesh", process=True)
    data = build(obs, sam["mask"], mesh)
    np.savez_compressed(
        root / "body.npz",
        **data,
        source=digest(path),
        sam=digest(root / "sam.npz"),
        raw=digest(root / "raw.glb"),
        low=digest(root / "low.glb"),
    )
    print(data["half"], data["center"], data["yaw"], len(mesh.faces))


if __name__ == "__main__":
    main()
