"""Audit MOVi-A frames 40–54. Run with Python 3 and NumPy."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "fixture/window.json").read_text())
PAIR = (0, 1)
CUTOFF = 0.15  # meters, sum of two identical finite envelope radii


def surface_centers(count, seed):
    vertices, faces = [], []
    for line in (ROOT / "fixture/cube.obj").read_text().splitlines():
        fields = line.split()
        if fields[:1] == ["v"]:
            vertices.append(list(map(float, fields[1:])))
        elif fields[:1] == ["f"]:
            faces.append([int(index) - 1 for index in fields[1:]])
    triangles = np.asarray(vertices)[faces]
    a, b, c = triangles.transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(areas), count, p=areas / areas.sum())
    u, v = rng.random((2, count, 1))
    u = np.sqrt(u)
    return (1 - u) * a[ids] + u * ((1 - v) * b[ids] + v * c[ids])


def world_centers(local, frame, body):
    q = np.asarray(DATA["quaternions"][frame][body])
    w, xyz = q[0], q[1:]
    assert abs(np.linalg.norm(q) - 1) < 1e-5
    points = local * DATA["size"][body]
    rotated = points + 2 * np.cross(xyz, np.cross(xyz, points) + w * points)
    return rotated + DATA["positions"][frame][body]


def main():
    velocity = np.array(DATA["velocities"])
    omega = np.array(DATA["angular_velocities"])
    mass = np.array(DATA["mass"])[:, None]
    gravity_step = np.array(DATA["gravity"]) / DATA["frame_rate"]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["frame", "samples_per_body", "min_distance_m", "edges",
                     "J0_Ns", "J1_Ns", "pair_residual_Ns", "other_max_Ns",
                     "delta_omega0_rad_s", "delta_omega1_rad_s"])
    for count in (128, 512):
        local = [surface_centers(count, 100 + body) for body in PAIR]
        for frame in range(len(velocity) - 1):
            a, b = [world_centers(local[i], frame, i) for i in PAIR]
            distances = np.linalg.norm(a[:, None] - b, axis=2)
            # Outcomes for t -> t+1 are computed separately from the graph at t.
            impulses = mass * (velocity[frame+1] - velocity[frame] - gravity_step)
            spin = np.linalg.norm(omega[frame+1] - omega[frame], axis=1)
            norms = np.linalg.norm(impulses, axis=1)
            values = [norms[0], norms[1], np.linalg.norm(impulses[:2].sum(axis=0)),
                      max(norms[2:]), spin[0], spin[1]]
            writer.writerow([frame + DATA["first_frame"], count, f"{distances.min():.6f}",
                             np.count_nonzero(distances <= CUTOFF),
                             *[f"{value:.6f}" for value in values]])


if __name__ == "__main__":
    main()
