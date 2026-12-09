"""Held-out autonomous rollouts and geometry diagnostics for the first MOVi-A experiment."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .metrics import MeshMeasurements, state_errors
from .model import load_response
from .physics import analytical, graph, step
from .scene import load_scene

DATA = Path(__file__).resolve().parents[1] / "data"
RESULTS = Path(__file__).resolve().parent / "results"


def trace(scene, meshes, name, phase, first, last, ids, count, network, movie=None, impact_frame=None):
    """Both predictors get the observed initial state exactly once per window."""
    initial = scene.state(first)
    states = {"GNN": initial, "Analytical": initial}
    response = {"GNN": network, "Analytical": analytical}
    rows = []
    video = None
    try:
        for frame in range(first, last + 1):
            truth = scene.state(frame)
            panels = []
            for method, state in list(states.items()) + [("Reference", truth)]:
                g = graph(scene.bodies, state, margin=scene.margin, gravity=scene.gravity)
                mask = np.isin(g.owner[g.i], ids) & np.isin(g.owner[g.j], ids)
                if phase in ("support", "rest"):
                    entities = np.sort(np.stack((g.owner[g.i], g.owner[g.j])), axis=0)
                    mask = np.isin(entities[0], ids) & (entities[1] == len(scene.bodies)-1)
                errors = state_errors(state, truth, ids)
                metrics = {k: float(v.mean()) for k, v in errors.items()}
                table_depth, pair_depth = meshes.penetration(state, ids)
                displacement = np.linalg.norm(state.position[ids] - initial.position[ids], axis=1)
                spin = Rotation.from_quat(initial.quaternion[ids]).inv() * Rotation.from_quat(state.quaternion[ids])
                rows.append(dict(scene=name, phase=phase, count=count, method=method,
                                 first=first, frame=frame, elapsed_s=(frame-first)*scene.dt,
                                 edges=int(mask.sum()), **metrics, table_depth_m=table_depth,
                                 pair_vertex_depth_m=pair_depth, displacement_m=float(displacement.max()),
                                 angular_displacement_rad=float(spin.magnitude().max())))
                if movie:
                    if video is None:
                        from .replay import Replay
                        video = Replay(movie, g, ids, 12, name, impact_frame)
                    panels.append((method, g, state, metrics["position_m"], metrics["rotation_rad"]))
                if method in response and frame < last:
                    states[method] = step(scene.bodies, state, scene.dt, response=response[method],
                                          gravity=scene.gravity, margin=scene.margin)
            if video:
                video.draw(frame, panels)
    finally:
        if video:
            video.close()
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    summaries = []
    for key in dict.fromkeys((r["scene"], r["phase"], r["count"], r["method"]) for r in rows):
        clip = [r for r in rows if (r["scene"], r["phase"], r["count"], r["method"]) == key]
        last = clip[-1]
        summary = {k:last[k] for k in ("scene", "phase", "count", "method", "first", "frame", "elapsed_s")}
        after_init = clip[1:]
        for metric in ("position_m", "rotation_rad", "velocity_m_s", "omega_rad_s"):
            summary["mean_"+metric] = np.mean([r[metric] for r in after_init])
            summary["final_"+metric] = last[metric]
        for metric in ("table_depth_m", "pair_vertex_depth_m", "displacement_m", "angular_displacement_rad"):
            summary["max_"+metric] = max(r[metric] for r in clip)
        summary["edge_frame_sum"] = sum(r["edges"] for r in clip[:-1])
        summaries.append(summary)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--counts", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if min(args.counts) < 1 or len(args.counts) != len(set(args.counts)):
        parser.error("--counts requires distinct positive integers")
    args.out.mkdir(exist_ok=True, parents=True)
    records = json.loads((DATA / "manifest.json").read_text())["scenes"]
    network = load_response()
    rows = []
    has_movie = False
    for record in records:
        if record["split"] != "test":
            continue
        path = DATA / record["path"]
        meshes = MeshMeasurements(path)
        for count in args.counts:
            scene = load_scene(path, count=count)
            for phase, first, last, ids in windows(record):
                movie = None
                if phase == "impact" and not has_movie and not args.no_video:
                    movie = args.out / "replay.mp4"
                    has_movie = True
                rows.extend(trace(scene, meshes, record["scene"], phase, first, last, ids,
                                  count, network, movie, record["impact_frame"]))
    if not rows:
        raise ValueError("No held-out windows in the dataset manifest")
    write_csv(args.out / "frames.csv", rows)
    write_csv(args.out / "summary.csv", summarize(rows))


def windows(record):
    impact = record["impact_frame"]
    if impact is not None:
        yield "impact", max(0, impact-8), min(479, impact+40), record["pair"]
    for window in record["windows"]:
        if window["phase"] in ("support", "rest"):
            yield window["phase"], window["start"], window["end"], window["bodies"]


if __name__ == "__main__":
    main()
