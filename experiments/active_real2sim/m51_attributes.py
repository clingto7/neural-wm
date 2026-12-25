"""Fresh, independently replayable variants of a public m51_scene capture."""
from copy import deepcopy
from pathlib import Path
import json
import tempfile
from numbers import Real
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

import m32
import m4_world
import m51_params
import m51_scene


def local_overrides(saved):
    attrs = saved.get("attributes", {})
    overrides = []
    for name in ("y_scale", "table_mu"):
        values = {}
        for key, value in attrs.get(name, {}).items():
            i = int(key)
            if (str(i) != str(key) or not 0 <= i < len(saved["world"]["boxes_m"])
                    or i in values or not np.isfinite(value) or value <= 0):
                raise ValueError("invalid local override")
            if name == "table_mu":
                m32.update(saved["belief"], {"table_friction": value})
            values[i] = value
        overrides.append(values)
    return overrides


def apply_overrides(tree, scales, friction, *, keep_visual):
    body = tree.find(".//body[@name='estimate']")
    for i, scale in scales.items():
        geom = body.find(f"geom[@name='solid_{i}']")
        if keep_visual:
            visual = deepcopy(geom)
            visual.set("name", f"visual_{i}")
            body.append(visual)
        size = list(map(float, geom.get("size").split()))
        size[1] *= scale
        geom.set("size", m32.numbers(size))
        geom.set("rgba", "0 0 0 0")
    for i, mu in friction.items():
        pair = tree.find(f"contact/pair[@geom1='table'][@geom2='solid_{i}']")
        if pair is None:
            raise ValueError("missing table pair")
        pair.set("friction", m32.numbers([mu, mu, 0, 0, 0]))


def _patch(out, manifest, scales, friction):
    path = out/"world.xml"
    tree = ET.parse(path)
    apply_overrides(tree, scales, friction, keep_visual=True)
    tree.write(path, encoding="utf-8")
    model = mj.MjModel.from_xml_path(str(path))
    data = mj.MjData(model)
    data.qpos[:] = manifest["qpos"]
    mj.mj_forward(model, data)
    if any(c.dist < -1e-6 for c in data.contact):
        raise ValueError("initial penetration")
    manifest["files"]["world.xml"] = m4_world.digest(path)
    (out/"manifest.json").write_text(json.dumps(manifest, allow_nan=False))


def _composite(saved, masses):
    boxes = np.asarray(saved["world"]["boxes_m"])
    weights = np.asarray(masses, dtype=float)
    if weights.shape != (len(boxes),) or not np.isfinite(weights).all() or min(weights) <= 0:
        raise ValueError("one positive mass per box required")
    sizes = boxes[:, 3:] - boxes[:, :3]
    centers = boxes[:, :3] + sizes/2
    com = np.average(centers, axis=0, weights=weights)
    # Second moment about the aggregate COM, including within-box variance.
    offsets = centers - com
    moment = offsets.T @ (weights[:, None]*offsets) + np.diag(weights @ (sizes**2)/12)
    inertia = np.eye(3)*moment.trace() - moment
    entries = inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    changes = dict(zip(("mass", *m32.COM, *m32.INERTIA), [weights.sum(), *com, *entries]))
    if "parameters" not in saved:
        b = saved["belief"]
        saved["parameters"] = m51_params.initialize(
            saved["world"], mass=b["values"]["mass"], opened=b["opened"],
            values=b["values"], bounds=b["bounds"])["parameters"]
    return m51_params.update(saved, changes, source="composite box masses")


def export(base, panda, out, *, x_m=None, top_m=None, y_scale=None, masses_kg=None, table_mu=None):
    """Absolute world coordinates, local y size multipliers and table pair overrides."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    if "attributes" in base:
        raise ValueError("use the original scene and submit all changes together")
    saved = deepcopy(base)
    w = saved["world"]
    n = len(w["boxes_m"])

    def scalar(value):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError("expected finite scalar")
        return float(value)

    def local(values):
        if values is None:
            return {}
        if not isinstance(values, dict):
            raise ValueError("expected box index map")
        for i, value in values.items():
            if type(i) is not int or not 0 <= i < n or scalar(value) <= 0:
                raise ValueError("invalid box index or nonpositive value")
        return {i: float(v) for i, v in values.items()}

    scales = local(y_scale)
    friction = local(table_mu)
    if any(mu < 1e-5 or mu > 10 for mu in friction.values()):
        raise ValueError("table friction outside [1e-5,10]")
    for mu in set(friction.values()):
        m32.update(saved["belief"], {"table_friction": mu})
    if x_m is not None:
        w["origin_m"][0] = scalar(x_m)
    if top_m is not None:
        w["table"]["top_m"] = scalar(top_m)
    if masses_kg is not None:
        masses_kg = [scalar(m) for m in masses_kg]
        saved = _composite(saved, masses_kg)
    if scales or friction or any(v is not None for v in (x_m, top_m, masses_kg)):
        saved["attributes"] = dict(table_mu=friction, y_scale=scales, masses_kg=masses_kg,
                                   x_m=x_m, top_m=top_m)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/"world"
        manifest = export_snapshot(saved, panda, stage)
        stage.rename(out)
    return manifest


def export_snapshot(saved, panda, out):
    """Restore local overrides without re-applying already baked mass and pose edits."""
    exporter = m51_scene
    if "display_m" in saved["world"]:
        import m51_fusion as exporter
    overrides = local_overrides(saved)
    manifest = exporter.export(saved, panda, out)
    if any(overrides):
        _patch(Path(out), manifest, *overrides)
    return manifest


def compare(capture, out, panda):
    """Use only the portable estimate and its original System 0 packets."""
    base = json.loads((capture/"world/snapshot.json").read_text())
    actions = json.loads((capture/"actions.json").read_text())
    w = base["world"]
    boxes = np.asarray(w["boxes_m"])
    sizes = boxes[:, 3:] - boxes[:, :3]
    front = min((i for i, b in enumerate(boxes) if b[0] <= 0 <= b[3]),
                key=lambda i: boxes[i, 1])
    right = [i for i, b in enumerate(boxes) if b[0]+b[3] > 0]
    weights = sizes.prod(axis=1)
    weights[right] *= 4
    masses = weights/weights.sum()*base["belief"]["values"]["mass"]
    cases = dict(baseline={}, registration=dict(x_m=w["origin_m"][0]+.01),
                 table=dict(top_m=w["table"]["top_m"]-.005),
                 collision=dict(y_scale={front: 1+.04/sizes[front, 1]}),
                 composite=dict(masses_kg=masses.tolist()),
                 material=dict(table_mu={i: .08 for i in right}))
    out.mkdir()
    results = {}
    for name, changes in cases.items():
        path = out/name
        export(base, panda, path, **changes)
        result = m51_scene.replay(path, actions)
        results[name] = result
        delta = np.subtract(result["delta_m"], results["baseline"]["delta_m"])
        result.update(changes=changes, displacement_difference_m=float(np.linalg.norm(delta)))
        print(name, result["frame"], result["tip_frames"], result["table_frames"],
              result["displacement_difference_m"], flush=True)
        if result["frame"] != 5400 or not result["tip_frames"] or not result["table_frames"]:
            raise ValueError(f"{name}: incomplete sweep")
        if changes and result["displacement_difference_m"] <= 1e-6:
            raise ValueError(f"{name}: no measurable effect")
    if results["baseline"]["table_frames"] == results["table"]["table_frames"]:
        raise ValueError("unchanged support contact duration")
    (out/"results.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    import os
    import sys

    capture, out = map(Path, sys.argv[1:])
    compare(capture, out, os.environ["M4_PANDA"])
