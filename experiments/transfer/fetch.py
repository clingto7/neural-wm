"""Fetch the pinned MOVi-B validation split outside the checkout."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen
import time

import numpy as np

from experiments.data.fetch import REV, REPO, extract
from experiments.scale.data import validate


def fetch(url, revision=False):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=30) as response:
                if revision and response.headers.get("x-revision") != REV:
                    raise ValueError("unexpected rows API revision")
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / "meshes").mkdir(exist_ok=True)
    (root / "validation").mkdir(exist_ok=True)

    def download(start):
        payload = fetch(f"https://datasets-server.huggingface.co/rows?dataset={REPO}&config=movi_b"
                        f"&split=validation&offset={start}&length=10&revision={REV}", True)
        page = json.loads(payload)
        if page["num_rows_total"] != 120 or len(page["rows"]) != 10:
            raise ValueError(f"incomplete validation page {start}")
        records = []
        for index, record in enumerate(page["rows"], start):
            row = record["row"]
            if record["row_idx"] != index or row["split"] != "validation" or record["truncated_cells"]:
                raise ValueError(f"invalid validation row {index}")
            arrays = extract(row)
            validate(arrays)
            dest = root / "validation" / (row["scene"] + ".npz")
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
                np.savez_compressed(tmp, **arrays)
            Path(tmp.name).replace(dest)
            records.append(dict(row=index, scene=row["scene"], sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                                shapes=sorted(set(row["shape"]))))
        return records

    with ThreadPoolExecutor(max_workers=2) as pool:
        records = [row for page in pool.map(download, range(0, 120, 10)) for row in page]
    meshes = {}
    for shape in sorted({s for row in records for s in row["shapes"]}):
        body = fetch(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/assets/kubasic/{shape}/collision_geometry.obj")
        (root / "meshes" / f"{shape}.obj").write_bytes(body)
        meshes[shape] = hashlib.sha256(body).hexdigest()
    manifest = dict(revision=REV, config="movi_b", split="validation", scenes=records, meshes=meshes)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    prepare(parser.parse_args().destination)
