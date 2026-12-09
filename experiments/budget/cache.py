"""Pack node, edge and body arrays once; gather arbitrarily shuffled graph batches."""
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from experiments.dynamics.scene import load_scene
from experiments.dynamics.train import sample
from experiments.scale.fit import selected_frames


SCHEMA = 1
FIELDS = {"node": (np.float32, 14), "edge": (np.float32, 26),
          "endpoints": (np.int32, 4), "body": (np.float32, 17)}


def pack(item):
    (nodes, index, features, basis, scale), owners, arms, invmass, inertia, dv, dw, active = item
    nbody = len(invmass)
    active_mask = torch.zeros(nbody, 1)
    active_mask[active] = 1
    return dict(node=nodes.numpy(),
                endpoints=np.asarray(torch.cat((index.T, owners.T), dim=1), dtype=np.int32),
                edge=np.asarray(torch.cat((features, basis.flatten(1), scale[:, None],
                                           arms[0], arms[1]), dim=1)),
                body=np.asarray(torch.cat((invmass, inertia.flatten(1), dv, dw, active_mask), dim=1)))


def prepare(data, cache):
    contents = (data / "manifest.json").read_bytes()
    fingerprint = hashlib.sha256(contents).hexdigest()
    if (cache / "meta.json").is_file():
        meta = json.loads((cache / "meta.json").read_text())
        if (meta["schema"], meta["manifest_sha256"]) != (SCHEMA, fingerprint):
            raise ValueError(f"cache schema/manifest mismatch at {cache}")
        print("reusing", cache, flush=True)
        return
    manifest = json.loads(contents)
    train = [r for r in manifest["scenes"] if r["split"] == "train"]
    validation = [r for r in manifest["scenes"] if r["split"] == "validation" and r["row"] < 12]
    groups = {"train": train, "select": [r for r in validation if r["scene"] in ("movi_15","movi_27")],
              "diagnostic": [r for r in validation if r["scene"] not in ("movi_15","movi_27")]}
    if [len(g) for g in groups.values()] != [960, 2, 10] or len({r["scene"] for r in train+validation}) != 972:
        raise ValueError("need frozen 960 train / 2 selection / 10 diagnostic scenes")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent, prefix=".budget-cache-") as work:
        root = Path(work) / "ready"
        root.mkdir()
        counts = {}
        for group, rows in groups.items():
            dest = root / group
            dest.mkdir()
            sizes = []
            streams = {k: (dest / f"{k}.bin").open("wb") for k in FIELDS}
            try:
                for i, row in enumerate(rows):
                    scene = load_scene(data / row["path"], 128)
                    for frame in selected_frames(scene, row):
                        item = sample(scene, frame)
                        if item is None:
                            continue
                        fields = pack(item)
                        for name, value in fields.items():
                            streams[name].write(value.tobytes())
                        sizes.append([len(fields[k]) for k in ("node","edge","body")])
                    if (i+1) % 120 == 0:
                        print("packed", group, i+1, "scenes", len(sizes), "graphs", flush=True)
            finally:
                for stream in streams.values():
                    stream.close()
            np.save(dest / "sizes.npy", np.array(sizes, dtype=np.int32))
            counts[group] = len(sizes)
        if counts != {"train":86108,"select":181,"diagnostic":922}:
            raise ValueError(f"graph counts disagree with frozen experiment: {counts}")
        (root / "meta.json").write_text(json.dumps(dict(schema=SCHEMA, manifest_sha256=fingerprint,
            revision=manifest["revision"], graphs=counts, dt=1/240, count=128), indent=2)+"\n")
        root.rename(cache)
    print("prepared", cache, counts, flush=True)


def ragged_rows(starts, counts):
    """Expand selected contiguous ranges into flattened source row IDs."""
    ends = np.cumsum(counts, dtype=np.int64)
    offsets = ends-counts
    rows = np.arange(ends[-1], dtype=np.int32) + np.repeat(starts-offsets, counts)
    return rows.astype(np.int32), offsets.astype(np.int32)


class GraphCache:
    def __init__(self, path, device, resident):
        self.device = device
        self.sizes = np.load(path / "sizes.npy").astype(np.int64)
        self.starts = np.cumsum(self.sizes, axis=0)-self.sizes
        self.fields = {}
        for name, (dtype, columns) in FIELDS.items():
            values = np.memmap(path / f"{name}.bin", dtype=dtype, mode="c").reshape(-1, columns)
            self.fields[name] = torch.from_numpy(values).to(device) if resident else torch.from_numpy(values)
        self.resident = resident

    def batch(self, ids):
        sizes = self.sizes[ids]
        gathered = [ragged_rows(start, count) for start, count in zip(self.starts[ids].T, sizes.T)]
        (ni, no), (ei, _), (bi, bo) = gathered
        # These offsets turn sample-local primitive and body IDs into batch IDs.
        offsets = np.stack((np.repeat(no, sizes[:,1]), np.repeat(bo, sizes[:,1])), axis=0)
        tensors = {}
        for name, ix in (("node",ni),("edge",ei),("endpoints",ei),("body",bi)):
            data = self.fields[name]
            indices = torch.from_numpy(ix).to(data.device)
            tensors[name] = data.index_select(0, indices).to(self.device)
        endpoints = tensors["endpoints"].T.long()
        node_offset, body_offset = torch.from_numpy(offsets).to(self.device)
        index = endpoints[:2] + node_offset
        owners = endpoints[2:] + body_offset
        return tensors["node"], index, tensors["edge"], owners, tensors["body"]
