"""Public M5.1 B records, one reset epoch. No station or audit access."""
import numpy as np


def tick(value):
    if type(value) is not int or value < 0:
        raise ValueError("invalid station frame")
    return value


def sample_ms(packet):
    ms = 1000 * packet["time_s"]
    if not np.isfinite(ms) or abs(ms - round(ms)) > 1e-5:
        raise ValueError("sample off 1 ms grid")
    return tick(round(ms))


def rigid(matrix):
    t = np.asarray(matrix, float)
    if (t.shape != (4, 4) or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-7, rtol=0)
            or np.linalg.det(t[:3, :3]) < 0):
        raise ValueError("invalid rigid transform")
    return t


def visible(rows, decision_ms, *, exposure_ms=None):
    """Latest samples as of a completed sense. Pass only received rows for same-tick calls."""
    limit = tick(decision_ms)
    cutoff = limit if exposure_ms is None else tick(exposure_ms)
    if cutoff > limit:
        raise ValueError("future exposure")
    chosen = {}
    packets = {}
    for row in rows:
        read = tick(row["frame"])
        arrival = tick(row.get("received_ms", read))
        if arrival > limit:
            continue
        if read > arrival:
            raise ValueError("arrival before sense")
        for name in ("top", "wrist", "encoder"):
            if name not in row:
                continue
            data = row[name]
            t = sample_ms(data)
            if t > read:
                raise ValueError(f"{name} future sample at {read}")
            if t > cutoff:
                continue
            if packets.setdefault((name, t), data) != data:
                raise ValueError(f"conflicting {name} sample at {t}")
            old = chosen.get(name)
            if old is None or (t, -arrival) > (old["sample_ms"], -old["received_ms"]):
                chosen[name] = dict(sample_ms=t, received_ms=arrival, packet=data)
    return chosen


def world_points(camera, uv, depth_m):
    """Optical-axis depth and continuous pixel centres (i+.5,j+.5) to world metres."""
    k = np.asarray(camera["K"], float)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k.diagonal()) <= 0
            or not np.allclose(k[2], [0, 0, 1])):
        raise ValueError("camera intrinsics")
    t = rigid(camera["world_T_camera"])
    rays = np.linalg.solve(k, np.c_[uv, np.ones(len(uv))].T).T
    return (rays * np.asarray(depth_m)[:, None]) @ t[:3, :3].T + t[:3, 3]


def receipt(action, decision_ms):
    """Accepted command visible after its synchronous reply, not before submission."""
    reply = action["reply"]
    start = tick(reply["frame"])
    if tick(action.get("received_ms", start)) > tick(decision_ms):
        return None
    if not reply["ok"] or not tick(action["before"]) <= start <= action.get("received_ms", start):
        raise ValueError("command acknowledgement")
    frames = [tick(p["frame"]) for p in action["request"]["points"]]
    if not frames or any(b <= a for a, b in zip([start]+frames, frames)) or frames[-1] != reply["through"]:
        raise ValueError("command endpoints")
    return dict(submitted_after_ms=action["before"], accepted_ms=start,
                received_ms=action.get("received_ms", start), endpoints_ms=frames)
