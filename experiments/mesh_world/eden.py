"""EdenLive offline only. Keep the 11 GB UMT5 text tower on CPU for 24 GB GPUs."""

import argparse
import shutil
from pathlib import Path
from time import perf_counter

import edenlive
import torch
from edenlive.core.config import load_config
from edenlive.data.recording_manifest import RecordingManifestDataset
from edenlive.inference.offline import run_offline_inference
from edenlive.models import MODEL_ADAPTERS
from edenlive.models.adapters.wan22_diffusers import Wan22DiffusersAdapter


class TextPlaceholder(torch.nn.Identity):
    """Expose the dtype/device Diffusers inspects during pipeline placement."""

    def __init__(self, dtype):
        super().__init__()
        self.register_buffer("marker", torch.empty(0, dtype=dtype))

    @property
    def dtype(self):
        return self.marker.dtype

    @property
    def device(self):
        return self.marker.device


class CpuText(Wan22DiffusersAdapter):
    def _assemble_pipeline(self, **kwargs):
        pipe = super()._assemble_pipeline(**kwargs)
        self.cpu_text = pipe.text_encoder.cpu().eval().requires_grad_(False)
        pipe.text_encoder = TextPlaceholder(self.cpu_text.dtype)
        pipe.vae.enable_tiling()
        return pipe

    @torch.no_grad()
    def encode_prompts(self, prompts, runtime_context=None):
        self.load_components(runtime_context)
        pipe = self.components["pipeline"]
        previous = pipe.text_encoder
        try:
            pipe.text_encoder = self.cpu_text
            vectors, _ = pipe.encode_prompt(
                prompt=prompts,
                negative_prompt=None,
                do_classifier_free_guidance=False,
                device=torch.device("cpu"),
                dtype=self.dtype,
                max_sequence_length=int(self.config.max_sequence_length),
            )
        finally:
            pipe.text_encoder = previous
        return vectors.to(device=self.device, dtype=self.dtype)


def main(root, check, weights):
    root = root.resolve()
    folder = root / "video"
    config = load_config(
        Path(edenlive.__file__).parent / "configs/wan22_5b_720p_few_step.yaml"
    )
    MODEL_ADAPTERS.register("mesh_cpu_text", CpuText)
    config["model"].update(
        adapter="mesh_cpu_text",
        pretrained_dir=str((weights or root / "models/eden").resolve()),
    )
    params = config["data"]["dataset"]["params"]
    params.update(
        path=str(folder / "manifest.csv"),
        root=str(folder),
        width=640,
        height=384,
        max_frames=25,
    )
    config["inference"].update(width=640, height=384, num_frames=25)
    dataset = RecordingManifestDataset(**params)
    item = dataset[0]
    if item["metadata"]["input"]["num_frames"] != 25:
        raise ValueError("incomplete V2V input")
    print(item["metadata"]["input"], flush=True)
    if check:
        return
    out = root / "generation"
    start = perf_counter()
    run_offline_inference(config, output_dir=out)
    torch.cuda.synchronize()
    print(
        "offline seconds",
        perf_counter() - start,
        "peak GPU GB",
        torch.cuda.max_memory_allocated() / 1e9,
    )
    video = out / "save/inference/base/slide.mp4"
    shutil.copyfile(video, root / "eden.mp4")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--weights", type=Path)
    args = p.parse_args()
    main(args.root, args.check, args.weights)
