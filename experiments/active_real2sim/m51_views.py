"""Offline exposure joins and public System 0 exploration for M5.1."""
import time

import numpy as np

from target_client import decode_camera


def align(rows, encoder_tolerance_ms=20):
    """Index a single reset epoch. Age includes polling delay, in station ticks."""
    if not rows or rows[0]["frame"] != 0:
        raise ValueError("need reset snapshot for clock origins")
    samples = {name: {} for name in ("top", "wrist", "encoder")}
    for i, row in enumerate(rows):
        for name, channel in samples.items():
            if name in row:
                t = row[name]["time_s"] - rows[0][name]["time_s"]
                tick = round(1000 * t)
                if not 0 <= tick <= row["frame"]:
                    raise ValueError("sample outside epoch")
                channel.setdefault(tick, i)

    result = []
    for frame in range(0, rows[-1]["frame"] + 1, 100):
        indices, age = {}, {}
        skew = None
        for name, channel in samples.items():
            tick = frame
            if name == "encoder":
                tick = min(channel, key=lambda t: abs(t - frame))
                if abs(tick - frame) > encoder_tolerance_ms:
                    tick = None
                else:
                    skew = tick - frame
            i = indices[name] = channel.get(tick)
            age[name] = None if i is None else rows[i]["frame"] - tick
        result.append(dict(frame=frame, indices=indices, age_ms=age,
                           encoder_skew_ms=skew))
    return result


def capture(client, plan):
    """Run sequential (absolute frame, L0 target) pairs or a reset -> pairs function."""
    start = time.monotonic()
    cap = client.call("capabilities")
    if cap.get("version") != "m5.1":
        raise ValueError("expected M5.1")
    rows = [client.call("sense")]
    align(rows)
    actions = []
    if callable(plan):
        plan = plan(rows[0])
    failure = None
    for frame, target in plan:
        request = dict(op="trajectory", level="L0", points=[dict(frame=frame, target=target)])
        reply = client.call(**request)
        actions.append(dict(request=request, reply=reply, before=rows[-1]["frame"]))
        accepted = reply.get("ok", False)
        deadline = time.monotonic() + 5
        while True:
            if accepted:
                time.sleep(max(.01, (frame - rows[-1]["frame"]) / 1000))
            row = client.call("sense")
            if "frame" not in row:
                failure = row
                break
            rows.append(row)
            if not accepted or row["frame"] >= frame:
                break
            if time.monotonic() > deadline:
                failure = "stalled"
                break
        if failure is not None:
            break
    return dict(capabilities=cap, rows=rows, actions=actions, failure=failure,
                interaction_s=rows[-1]["frame"]/1000, wall_s=time.monotonic()-start,
                aligned=align(rows))


def compare(rows):
    """Wrist support on the reset top depth grid, using simultaneous depth checks."""
    _, reference = decode_camera(rows[0]["top"])
    valid = np.isfinite(reference) & (reference > 0) & (reference < 2)
    covered = np.zeros_like(valid)
    errors = []
    pairs = 0
    origins = []
    for item in align(rows):
        ids = item["indices"]
        if ids["wrist"] is not None:
            origins.append(np.array(rows[ids["wrist"]]["wrist"]["world_T_camera"])[:3, 3])
        if None in ids.values():
            continue
        pairs += 1
        top = rows[ids["top"]]["top"]
        wrist = rows[ids["wrist"]]["wrist"]
        _, depth = decode_camera(wrist)
        _, check = decode_camera(top)
        y, x = np.where(np.isfinite(depth) & (depth > 0) & (depth < 2))
        pixels = np.stack((x + .5, y + .5, np.ones_like(x)))
        xyz = np.linalg.inv(wrist["K"]) @ pixels * depth[y, x]
        transform = np.linalg.inv(top["world_T_camera"]) @ wrist["world_T_camera"]
        uvz = np.asarray(top["K"]) @ (transform[:3, :3] @ xyz + transform[:3, 3:4])
        u, v, z = uvz[:, uvz[2] > 0]
        x, y = np.floor([u/z, v/z]).astype(int)
        h, w = check.shape
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x, y, z = x[inside], y[inside], z[inside]
        # Keep only the nearest wrist return per top pixel.
        front = np.full(check.shape, np.inf)
        np.minimum.at(front, (y, x), z)
        mask = valid & np.isfinite(front) & (check > 0) & (check < 2)
        residual = np.abs(front - check)
        errors.extend(residual[mask])
        covered |= mask & (residual <= .01) & (np.abs(check-reference) <= .01)
    path = np.linalg.norm(np.diff(origins, axis=0), axis=1).sum()
    errors = np.asarray(errors)
    return dict(
        wrist_path_m=float(path),
        pairs=pairs,
        covered_px=int(covered.sum()),
        reference_px=int(valid.sum()),
        coverage=float(covered.sum() / valid.sum()) if valid.any() else None,
        overlap_samples=len(errors),
        over_10mm=int(np.count_nonzero(errors > .01)),
        median_mm=float(np.median(errors) * 1000) if errors.size else None,
        mae_mm=float(np.mean(errors) * 1000) if errors.size else None,
    )
