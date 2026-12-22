"""Offline diagnostic only. Replay the same frozen hypotheses with measured arm states."""
import json
from pathlib import Path
import sys
import numpy as np
from geometry import MeshAsset
from vip_loop import make, rollout, HYP, planar, center, BLOCK


def replay(path,root):
    asset = MeshAsset.load(root)
    sims = [make(path,asset,w,mu,False) for mu,w in HYP]
    # Completion marker only; no target state used for replay.
    if not (root/"score.json").is_file():
        raise ValueError("incomplete trial")
    count = len(list(root.glob("push-*.npz")))
    for k in range(count):
        with np.load(root/f"forecast-{k}.npz") as f, np.load(root/f"push-{k}.npz") as push:
            ref,pose,joints = f["ref"],f["pose"],push["joints"]
            np.testing.assert_array_equal(ref,push["reference"])
            def endpoints(measured):
                return np.stack([center(planar(rollout(m,pose,ref,measured)[-1]),BLOCK)
                                 for m in sims])
            # Verify reproducibility before changing the arm input.
            np.testing.assert_allclose(endpoints(None),f["pred"],rtol=0,atol=1e-5)
            data = dict(step=k,action=int(f["action"]),pred=endpoints(joints).tolist())
            print("REPLAY "+json.dumps(data,allow_nan=False),flush=True)


if __name__=="__main__":
    replay(*map(Path,sys.argv[1:]))
