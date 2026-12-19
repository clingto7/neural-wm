"""Mesh world v1. SI, z up, wxyz. Frame 0 is the release frame."""

import numpy as np

HZ, FPS, N = 240, 30, 31
W, H, F = 256, 160, 280.0
EYE = np.array([0.54, -1.05, 0.86])
TARGET = np.array([0.02, 0.04, 0.0])
Z = (EYE - TARGET) / np.linalg.norm(EYE - TARGET)
X = np.cross([0, 0, 1], Z)
X /= np.linalg.norm(X)
CAM = np.stack([X, np.cross(X, Z), -Z])
HALF = np.array([0.11, 0.065, 0.035])
START = np.array([-0.12, 0.0, HALF[2]])
ACTIONS = {
    "train": (0.95, 0),
    "slow": (0.6, 0),
    "fast": (1.15, 0),
    "side": (0, 0.85),
    "diagonal": (0.65, 0.65),
    "still": (0, 0),
}
MATERIALS = (0.18, 0.32)
INITIAL = (0.11, 0.42)


def bullet(mu, action, *, hz=HZ, slab=False):
    import pybullet as p

    client = p.connect(p.DIRECT)
    try:
        p.setGravity(0, 0, -9.81)
        if hz <= 0 or hz % FPS:
            raise ValueError("simulation rate must be a positive multiple of FPS")
        p.setTimeStep(1 / hz)
        if slab:
            floor = p.createMultiBody(
                0,
                p.createCollisionShape(p.GEOM_BOX, halfExtents=[2, 2, 0.05]),
                basePosition=[0, 0, -0.05],
            )
        else:
            floor = p.createMultiBody(0, p.createCollisionShape(p.GEOM_PLANE))
        body = p.createMultiBody(
            1,
            p.createCollisionShape(p.GEOM_BOX, halfExtents=HALF.tolist()),
            basePosition=START.tolist(),
        )
        for obj, friction in [(floor, 1.0), (body, mu)]:
            p.changeDynamics(
                obj, -1, lateralFriction=friction, linearDamping=0, angularDamping=0
            )
        p.resetBaseVelocity(body, [*action, 0])
        poses = []
        for i in range((N - 1) * hz // FPS + 1):
            if i % (hz // FPS) == 0:
                x, q = p.getBasePositionAndOrientation(body)
                poses.append([*x, q[3], *q[:3]])
            p.stepSimulation()
        return np.array(poses)
    finally:
        p.disconnect(client)


def simulator(
    half=HALF, start=START, yaw=0.0, cone="pyramidal", solver="Newton", floor=0.0
):
    def vec(x):
        return " ".join(map(str, x))

    xml = f"""<mujoco><compiler angle="radian"/>
    <option timestep="{1 / HZ}" iterations="8" cone="{cone}" solver="{solver}"/>
    <worldbody><geom name="floor" pos="0 0 {float(floor)}" type="plane" size="2 2 .1"/>
    <body pos="{vec(start)}" euler="0 0 {yaw}"><freejoint/>
    <geom name="box" type="box" size="{vec(half)}" mass="1"/></body></worldbody>
    <contact><pair geom1="floor" geom2="box" friction=".25 .25" condim="3"/></contact>
    </mujoco>"""
    return compile_rollout(xml)


def compile_rollout(xml):
    import jax
    import jax.numpy as j
    import mujoco
    from mujoco import mjx

    jax.config.update("jax_enable_x64", True)

    model = mjx.put_model(mujoco.MjModel.from_xml_string(xml))
    init = mjx.make_data(model)

    def rollout(mu, v):
        m = model.replace(pair_friction=model.pair_friction.at[0, :2].set(mu))
        d = init.replace(qvel=init.qvel.at[: v.shape[0]].set(v))

        def step(d, _):
            d = mjx.step(m, d)
            return d, d.qpos

        _, q = jax.lax.scan(step, d, None, length=(N - 1) * HZ // FPS)
        return j.vstack((d.qpos, q[HZ // FPS - 1 :: HZ // FPS]))

    deriv = jax.jit(
        lambda mu, v: jax.jvp(lambda u: rollout(u, v), (mu,), (j.ones_like(mu),))
    )
    forward = jax.jit(rollout)

    def run(mu, action, grad=False):
        args = (j.asarray(mu, dtype=float), j.asarray(action, dtype=float))
        if grad:
            return tuple(map(np.asarray, deriv(*args)))
        return np.asarray(forward(*args))

    return run


if __name__ == "__main__":
    import sys
    from pathlib import Path

    root = Path(sys.argv[1])
    sim = simulator()
    for mu in MATERIALS:
        ref = bullet(mu, ACTIONS["train"])
        np.save(root / f"poses-{mu}.npy", ref)
        q, g = sim(mu, ACTIONS["train"], True)
        print(mu, ref[-1, :3], q[-1, :3], g[-1, :3], np.isfinite(g).all())
