"""Random single-packet exploration in a current M5.1 scene estimate."""
import mujoco as mj
import numpy as np


def plan(world, obs, seed, deadline, clearance_m=.028, *, light_contact=False):
    """Return the first feasible random L0 packet or None. Deadline is absolute."""
    if obs["frame"] + 500 > deadline:
        return None
    q = np.asarray(obs["encoder"]["joint_rad"])
    rng = np.random.default_rng(seed)
    for _ in range(12):
        target = q + rng.uniform(-.25, .25, 7)
        packet = dict(op="trajectory", level="L0",
                      points=[dict(frame=obs["frame"] + 500, target=target.tolist())])
        if safe(world, obs, packet, deadline, clearance_m, light_contact=light_contact):
            return packet
    return None


def safe(world, obs, packet, deadline, clearance_m=.028, *, light_contact=False):
    """Use a scratch estimate reset to the observed state, with local clock zero."""
    if not clearance_m >= .024:
        return False
    if not packet["points"] or packet["points"][-1]["frame"] > deadline:
        return False
    points = [dict(p, frame=p["frame"] - obs["frame"]) for p in packet["points"]]
    try:
        world.reset(joints=obs["encoder"]["joint_rad"])
        world.system0.submit(dict(packet, points=points))
    except ValueError:
        return False
    model, data = world.model, world.data
    table = model.geom("table")
    floor = data.geom(table.id).xpos[2] + table.size[2] + clearance_m
    body = model.body("estimate").id
    tip = model.geom("tip").id
    solids = np.flatnonzero(model.geom_bodyid == body)
    sizes = model.geom_size[solids]
    center = data.geom(table.id).xpos[:2]
    limit = table.size[:2] - .02
    previous = data.site("tcp").xpos.copy()
    force = np.empty(6)
    # Check the reset frame and the final state as well as every intervening tick.
    while True:
        axes = data.geom_xmat[solids].reshape(-1, 3, 3)
        radius = np.einsum("ijk,ik->ij", np.abs(axes[:, :2]), sizes)
        offset = np.abs(data.geom_xpos[solids, :2] - center)
        if not np.all(offset + radius <= limit):
            return False
        tcp = data.site("tcp").xpos
        speed = np.linalg.norm(tcp - previous) / model.opt.timestep
        previous[:] = tcp
        if (not np.isfinite(data.qpos).all() or any(w.number for w in data.warning)
                or not tcp[2] >= floor):
            return False
        if not np.linalg.norm(data.qvel[7:10]) <= .15:
            return False
        load = 0.
        for i, contact in enumerate(data.contact):
            a, b = contact.geom
            if model.geom_bodyid[a] == body:
                a, b = b, a
            if model.geom_bodyid[b] != body:
                return False
            if a == table.id:
                continue
            if not light_contact or a != tip or not speed <= .08:
                return False
            mj.mj_contactForce(model, data, i, force)
            load += np.linalg.norm(force[:3])
            if not load <= 10.:
                return False
        if not world.system0.pending:
            return True
        try:
            world.system0.tick(lambda *_: None)
        except (ValueError, RuntimeError):
            return False
        mj.mj_forward(model, data)



if __name__ == "__main__":
    import json
    import os
    from pathlib import Path
    import sys

    import m51_scene
    import m51_views
    from m4_world import World
    from target_client import TargetClient

    out = Path(sys.argv[1])
    seed, deadline = map(int, sys.argv[2:])

    def motion(obs):
        saved = m51_scene.estimate(obs, panda_path=os.environ["M4_PANDA"])
        directory = out / "estimate"
        m51_scene.export(saved, os.environ["M4_PANDA"], directory)
        packet = plan(World(directory), obs, seed, deadline)
        if packet is not None:
            point, = packet["points"]
            yield point["frame"], point["target"]

    run = m51_views.capture(TargetClient(sys.stdin, sys.stdout), motion)
    if run["failure"] is not None:
        raise RuntimeError(run["failure"])
    with (out / "result.json").open("x") as stream:
        json.dump(dict(seed=seed, deadline=deadline, actions=run["actions"],
                       frame=run["rows"][-1]["frame"]), stream, allow_nan=False)
