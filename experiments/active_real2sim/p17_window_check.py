"""Public A2 acceptance with paired uninterrupted reference, independent of station truth."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

import numpy as np
import m32
import m51_replay
from p17_clock import receipt
from p17_window import calibrate, replay


def load(root):
    root = Path(root)
    data = json.loads((root/"public.json").read_text())
    video = json.loads((root/"top.json").read_text())
    path = m51_replay.motion(data["rows"], os.environ["M4_PANDA"])
    return data, video, path


def check(root):
    data, video, path = load(root)
    saved = data["saved"]
    rows = data["rows"] + video
    ends = [receipt(r, r["reply"]["frame"])["endpoints_ms"][-1] for r in data["receipts"]]
    if ends != [1500, 2800, 3800]:
        raise ValueError("wrong continuous case")
    model = m51_replay.model(saved, full=True)
    windows = []
    for t, end in zip([0]+ends[:-1], ends):
        start = calibrate(saved["world"], rows, t, received=t)
        prefix = [r for r in rows if r["frame"] <= t]
        changed = prefix + [dict(frame=t+1, top={"invalid": True}, encoder=None)]
        if calibrate(saved["world"], changed, t, received=t) != start:
            raise ValueError("future leakage")
        poses, speeds, hits = replay(model, path, start, end)
        if not t:
            whole, _, _ = replay(model, path, start, ends[-1])
            native, _ = m51_replay.native(model, path)
            np.testing.assert_allclose(whole, native, atol=1e-10, rtol=0)
        else:
            cosine = np.dot(windows[-1]["predicted"][3:], start.xyz_wxyz[3:])
            windows[-1]["boundary_angle_rad"] = float(2*np.arccos(np.clip(abs(cosine), 0, 1)))
            windows[-1]["boundary_twist"] = (np.array(windows[-1]["end_twist"])-start.twist).tolist()
            windows[-1]["boundary_xyz_m"] = (np.array(windows[-1]["predicted"][:3])
                                              - start.xyz_wxyz[:3]).tolist()
        values = saved["belief"]["values"]
        other = dict(saved, belief=m32.update(saved["belief"], {"com_x": values["com_x"]+.001}))
        variant = m51_replay.model(other, full=True)
        for candidate in (model, variant):
            q, v, _ = replay(candidate, path, start, t+1)
            np.testing.assert_array_equal(q[0], poses[0])
            np.testing.assert_array_equal(v[0], speeds[0])
        windows.append(dict(start=asdict(start), pin=start.pin, predicted=poses[-1].tolist(),
                            end_twist=speeds[-1].tolist(),
                            open_start=whole[t].tolist(), open_end=whole[end].tolist(),
                            direct_estimated_contact_ms=hits))
    try:
        calibrate(saved["world"], rows, ends[-1], received=ends[-1])
    except ValueError as exc:
        if str(exc) != "insufficient visible surface":
            raise
        return dict(windows=windows, rejected_terminal=str(exc))
    raise AssertionError("expected terminal occlusion")


if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1]), allow_nan=False))
