"""Public RGB-D fusion for upright objects on the m5.1 table (SI)."""

import numpy as np
import shapely as sh
from shapely import affinity


def footprint(boxes):
    return sh.union_all([sh.box(x, y, u, v) for x, y, _, u, v, _ in boxes])


def register(reference, current):
    """Align local silhouettes around their observed origins. Prefer small yaw ties."""
    target = footprint(reference["boxes_m"])
    source = footprint(current["boxes_m"])

    def quality(angle):
        overlap = target.intersection(affinity.rotate(source, angle, (0, 0))).area
        return overlap / (target.area + source.area - overlap)

    angle = max(sorted(range(-180, 180, 10), key=abs), key=quality)
    angle = max(
        sorted(range(angle - 5, angle + 6), key=lambda a: abs(a - angle)), key=quality
    )
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    transform = np.eye(4)
    transform[:2, :2] = [[c, -s], [s, c]]
    transform[:3, 3] = reference["origin_m"] - transform[:3, :3] @ current["origin_m"]
    return transform, quality(angle)


def classify(points, camera, depth, tolerance=0.004):
    """-1 free, +1 surface band, 0 unknown including behind a return."""
    pose = np.asarray(camera["world_T_camera"])
    xyz = (points - pose[:3, 3]) @ pose[:3, :3]
    u, v, z = camera["K"] @ xyz.T
    h, w = depth.shape
    valid = (z > 0) & (u >= 0) & (v >= 0) & (u < w * z) & (v < h * z)
    x, y = (np.array([u[valid], v[valid]]) / z[valid]).astype(int)
    d = depth[y, x]
    labels = np.zeros(len(z), dtype=np.int8)
    gap = d - z[valid]
    labels[valid] = np.select(
        [~np.isfinite(d) | (d <= 0), gap > tolerance, abs(gap) <= tolerance], [0, -1, 1]
    )
    return labels


def fuse(rows):
    """Join one reset epoch, retaining ray counts in the initial body frame."""
    import m51_scene
    from m51_views import align
    from target_client import decode_camera

    saved = m51_scene.estimate(rows[0])
    ref = saved["world"]
    shape = footprint(ref["boxes_m"])
    h = ref["boxes_m"][0][5]
    step = 0.003
    a, b, c, d = shape.bounds
    xs = np.arange(a - step * 2, c + step * 2, step) + step / 2
    ys = np.arange(b - step * 2, d + step * 2, step) + step / 2
    x, y = np.meshgrid(xs, ys)
    inside = sh.contains_xy(shape, x, y)
    grid = np.stack(
        [np.stack([x, y, np.full_like(x, z)], -1) for z in (0.35 * h, 0.7 * h, h)], 0
    )
    points = grid.reshape(-1, 3) + ref["origin_m"]
    hits = np.zeros(grid.shape[:-1], int)
    free = np.zeros_like(hits)
    views = []
    for item in align(rows):
        ids = item["indices"]
        view = dict(frame=item["frame"])
        views.append(view)
        if None in ids.values():
            view["skip"] = "missing"
            continue
        top = rows[ids["top"]]["top"]
        encoder = rows[ids["encoder"]]["encoder"]
        # Rebase a paired sample for the stateless #67 single-frame estimator.
        try:
            current = m51_scene.estimate(
                dict(frame=0, top=dict(top, time_s=0), encoder=dict(encoder, time_s=0))
            )["world"]
        except ValueError as exc:
            view["skip"] = str(exc)
            continue
        transform, score = register(ref, current)
        view.update(iou=score, initial_T_current=transform.tolist())
        if score < 0.75:
            view["skip"] = "poor alignment"
            continue
        camera = rows[ids["wrist"]]["wrist"]
        _, depth = decode_camera(camera)
        xyz = (points - transform[:3, 3]) @ transform[:3, :3]
        labels = classify(xyz, camera, depth).reshape(hits.shape)
        hits += labels == 1
        free += labels == -1
        view.update(surface=int((labels == 1).sum()), free=int((labels == -1).sum()))

    def boxes(mask):
        return [
            [
                xs[l] - step / 2,
                ys[t] - step / 2,
                0.0,
                xs[r - 1] + step / 2,
                ys[u - 1] + step / 2,
                h,
            ]
            for t, u, l, r in m51_scene._rectangles(mask)
        ]

    # A visible side supports display. Require repeated through-rays across
    # every sampled height to cut a collision column.
    support = (hits >= 2).any(0)
    clear = (free >= 2).all(0) & ~hits.any(0)
    visual = (inside & ~clear) | support
    solid = inside & ~clear
    base = ref["boxes_m"]
    top = rows[0]["top"]
    initial = classify(points, top, decode_camera(top)[1]).reshape(hits.shape)
    known = (hits + free > 0) | (initial != 0)
    return dict(
        initial=saved,
        views=views,
        probes_m=grid.tolist(),
        top_labels=initial.tolist(),
        top_known=int(np.count_nonzero(initial)),
        combined_known=int(known.sum()),
        total=int(known.size),
        hits=hits.tolist(),
        free=free.tolist(),
        covered=int(np.count_nonzero(hits + free)),
        display=boxes(visual) if visual.any() and (support.any() or (inside & clear).any()) else base,
        collision=boxes(solid) if solid.any() and (inside & clear).any() else base,
    )


def select(result, display=True, collision=True):
    """Rebuild uniform inertia only for a changed collision proxy."""
    import m32

    saved = result["initial"]
    w = dict(saved["world"])
    w["display_m"] = result["display"] if display else w["boxes_m"]
    belief = saved["belief"]
    if collision and result["collision"] != w["boxes_m"]:
        w["boxes_m"] = result["collision"]
        belief = m32.initialize(w, mass=belief["values"]["mass"], opened=m32.NAMES)
    return m32.snapshot(w, belief)


def export(saved, panda_path, out):
    """Keep #67's explicit contact pairs and attach zero-mass visual geometry."""
    import json
    from pathlib import Path
    import xml.etree.ElementTree as ET
    import m32
    import m4_world
    import m51_scene

    out = Path(out)
    manifest = m51_scene.export(saved, panda_path, out)
    xml = out / "world.xml"
    tree = ET.parse(xml)
    body = tree.find(".//body[@name='estimate']")
    color = body.find("geom").get("rgba")
    for geom in body.findall("geom"):
        geom.set("rgba", "0 0 0 0")
    for i, box in enumerate(saved["world"]["display_m"]):
        low, high = np.reshape(box, (2, 3))
        ET.SubElement(
            body,
            "geom",
            name=f"display_{i}",
            type="box",
            mass="0",
            contype="0",
            conaffinity="0",
            rgba=color,
            pos=m32.numbers((low + high) / 2),
            size=m32.numbers((high - low) / 2),
        )
    tree.write(xml, encoding="utf-8")
    manifest["files"]["world.xml"] = m4_world.digest(xml)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
