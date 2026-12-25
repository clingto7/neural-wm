"""Agent-selected SI parameters on portable M32 estimates."""
from copy import deepcopy
from numbers import Real

import numpy as np

import m32


def _scalar(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("expected real scalar")
    return float(value)


def _check_center(saved):
    boxes = np.asarray(saved["world"]["boxes_m"])
    center = [saved["belief"]["values"][key] for key in m32.COM]
    if np.any(center < boxes[:, :3].min(axis=0)) or np.any(center > boxes[:, 3:].max(axis=0)):
        raise ValueError("center outside estimated box envelope")
    return saved


def initialize(world, *, mass, opened, values=None, bounds=None, sources=None,
               identifiability=None):
    for labels in (sources or {}, identifiability or {}):
        for key, label in labels.items():
            if key not in m32.NAMES or not isinstance(label, str) or not label.strip():
                raise ValueError(f"invalid metadata for {key}")
    mass = _scalar(mass)
    values = {k: _scalar(v) for k, v in (values or {}).items()}
    bounds = {k: [_scalar(lo), _scalar(hi)] for k, (lo, hi) in (bounds or {}).items()}
    belief = m32.initialize(world, mass=values.get("mass", mass), opened=opened,
                            values=values, bounds=bounds)
    saved = m32.snapshot(world, belief)
    parameters = {}
    for name in m32.NAMES:
        if name == "mass":
            unit, mapping = "kg", "body_mass"
        elif name in m32.COM:
            unit, mapping = "m", "body_ipos"
        elif name in m32.INERTIA:
            unit, mapping = "kg m^2", "fullinertia -> body_inertia, body_iquat"
        else:
            partner, kind = name.split("_")
            field = "pair_friction[:2]" if kind == "friction" else "pair_solref (effective)"
            unit, mapping = "1", f"{partner}: {field}"
        default = "M32 default" if name in m32.CONTACT else "uniform density"
        if name == "mass" or name in values:
            default = "agent"
        parameters[name] = dict(unit=unit, mapping=mapping,
                                source=(sources or {}).get(name, default),
                                identifiability=(identifiability or {}).get(name, "untested"))
        parameters[name].update(initial=belief["values"][name],
                                initial_source=parameters[name]["source"])
    saved["parameters"] = parameters
    return _check_center(saved)


def update(saved, changes, *, source="agent update"):
    """Reject atomically with ValueError. Retry from the unchanged input."""
    changes = {k: _scalar(v) for k, v in changes.items()}
    belief = m32.update(saved["belief"], changes)
    if not isinstance(source, str) or not source.strip():
        raise ValueError("missing proposal source")
    result = _check_center(deepcopy(dict(saved, belief=belief)))
    for key in changes:
        result["parameters"][key]["source"] = source
    return result


def compile_model(saved):
    """Compile fresh replay constants for MuJoCo or subsequent mjx.put_model."""
    import mujoco as mj

    return mj.MjModel.from_xml_string(m32.model_xml(_check_center(saved)))


def example():
    world = dict(version="m31-rgbd-2", origin_m=[0, 0, 0],
                 boxes_m=[[-.05, -.08, 0, .05, .08, .04]])
    changes = dict(mass=.25, com_x=.002, com_y=-.003, com_z=.018,
                   Ixy=.00001, table_friction=.4, tool_restitution=.5)
    start = initialize(world, mass=.2, opened=list(changes),
                       values={"table_friction": .55}, bounds={"mass": [.1, .4]})
    return start, update(start, changes, source="synthetic proposal")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from mujoco import mjx
    from m4_world import World, export

    parser = argparse.ArgumentParser()
    parser.add_argument("--panda", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    start, end = example()
    replay = compile_model(end)
    device = mjx.put_model(replay)
    for field in ("body_mass", "body_ipos", "body_inertia", "body_iquat",
                  "pair_friction", "pair_solref"):
        np.testing.assert_allclose(getattr(device, field), getattr(replay, field), rtol=1e-6)
    export(end, args.panda, args.out)
    world = World(args.out)
    np.testing.assert_equal(world.saved, end)
    body = world.model.body("estimate")
    np.testing.assert_allclose(body.mass, [.25])
    servo = world.system0
    servo.submit(dict(op="trajectory", level="L0",
                      points=[dict(frame=100, target=world.data.qpos[:7].tolist())]))
    for _ in range(100):
        servo.tick(lambda *_: None)
    np.testing.assert_equal(servo.frame, 100)
    print("MJX mapping OK, frame", servo.frame, "mass kg", body.mass,
          "COM m", body.ipos, "pair_solref", world.model.pair_solref)
    world.close()
