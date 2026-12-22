"""Timed M2 arm commands. The endpoint retains one controller per session."""
import math

import numpy as np


class Trajectories:
    def __init__(self, plant, budget_s, callback=None):
        if not math.isfinite(budget_s) or budget_s < 0:
            raise ValueError("invalid budget")
        self.plant = plant
        self.budget_s = budget_s
        self.start_s = plant.encoders()[0]
        self.callback = callback

    def extensions(self):
        return {"trajectory": self.trajectory, "jog": self.jog}

    def fits(self, steps):
        frames = round((self.plant.encoders()[0] - self.start_s) / self.plant.dt)
        return frames + steps <= math.floor(self.budget_s / self.plant.dt + 1e-9)

    def jog(self, request, rig, record):
        from m21_server import valid_jog
        if not valid_jog(request):
            raise ValueError
        if not self.fits(100):
            return {"error": "budget_exhausted"}

        def sampled(t, velocity, joints):
            record(t, velocity, joints)
            if self.callback is not None:
                self.callback(rig)
        rig.jog(request["delta_rad"], sampled)
        return {"ok": True}

    def settled(self, request, rig, record):
        return self.trajectory(request, rig, record, settle=True)

    def trajectory(self, request, rig, record, *, settle=False):
        if set(request) != {"op", "level", "waypoints"} or request["level"] not in ("L0", "L1"):
            raise ValueError
        level = request["level"]
        points = request["waypoints"]
        if not isinstance(points, list) or not points:
            raise ValueError
        width = 7 if level == "L0" else 3
        for point in points:
            if not isinstance(point, dict) or set(point) != {"steps", "target"}:
                raise ValueError
            if type(point["steps"]) is not int or point["steps"] < 1:
                raise ValueError
            values = point["target"]
            if not isinstance(values, list) or len(values) != width or not all(
                type(v) in (int, float) and -10 <= v <= 10 for v in values
            ):
                raise ValueError
        if not self.fits(sum(p["steps"] for p in points)):
            return {"error": "budget_exhausted"}
        _, start = self.plant.encoders()
        seed = start
        knots = []
        for waypoint in request["waypoints"]:
            target = np.asarray(waypoint["target"], dtype=float)
            steps = waypoint["steps"]
            if level == "L1":
                xyz = self.plant.tcp(seed)
                # Solve along the Cartesian line at intervals of at most 20 ticks.
                for previous in range(0, steps, 20):
                    tick = min(previous + 20, steps)
                    goal = self.plant.solve(xyz + (target - xyz) * (tick / steps), seed)
                    knots.append((tick - previous, seed, goal))
                    seed = goal
            else:
                knots.append((steps, seed, target))
                seed = target
        for steps, begin, goal in knots:
            if not np.all((self.plant.limits[:, 0] <= goal) & (goal <= self.plant.limits[:, 1])):
                raise ValueError
            for k in range(1, steps + 1):
                ref = begin + (goal - begin) * (k / steps)
                if not self.plant.in_workspace(ref):
                    raise ValueError
        for steps, begin, end in knots:
            for k in range(1, steps + 1):
                ref = begin + (end - begin) * (k / steps)
                self._tick(ref, rig, record)
        if settle:
            # Check only at fixed intervals. Waiting uses the same clock, audit
            # and safety checks as commanded motion, including a partial final interval.
            interval = max(1, round(.1 / self.plant.dt))
            while self.fits(1):
                for _ in range(interval):
                    if not self.fits(1):
                        break
                    self._tick(end, rig, record)
                if self.plant.at_rest():
                    break
        t, _ = self.plant.encoders()
        return {"ok": True, "elapsed_target_s": t - self.start_s}

    def _tick(self, ref, rig, record):
        _, q = self.plant.encoders()
        velocity = np.clip(35 * (ref - q), -1., 1.)
        self.plant.step(velocity)
        t, q = self.plant.encoders()
        record(t, velocity.tolist(), q.tolist())
        if self.callback is not None:
            self.callback(rig)
        within_limits = (self.plant.limits[:, 0] <= q) & (q <= self.plant.limits[:, 1])
        if not np.all(within_limits) or not self.plant.in_workspace(q):
            raise RuntimeError("measured arm outside envelope")


class PandaPlant:
    """Compose the live M2.1 rig with robot-only FK/IK scratch data."""
    def __init__(self, rig):
        import mujoco as mj
        self.rig = rig
        self.mj = mj
        self.scratch = mj.MjData(rig.model)
        self.dt = rig.model.opt.timestep
        self.limits = rig.model.jnt_range[:7] + np.array([.01, -.01])

    def encoders(self):
        return self.rig.encoders()

    def solve(self, xyz, seed):
        from panda import ik
        return ik(self.rig.model, self.scratch, seed.copy(), xyz)

    def tcp(self, ref):
        self.scratch.qpos[:7] = ref
        self.mj.mj_fwdPosition(self.rig.model, self.scratch)
        return self.scratch.site("tcp").xpos.copy()

    def in_workspace(self, ref):
        xyz = self.tcp(ref)
        return bool(np.all(xyz >= [-.30, -.30, .024]) and np.all(xyz <= [.30, .30, .45]))

    def step(self, velocity):
        m, d = self.rig.model, self.rig.data
        self.mj.mj_step1(m, d)
        d.ctrl[:] = velocity
        d.qfrc_applied[:7] = d.qfrc_bias[:7]
        self.mj.mj_step2(m, d)
        self.mj.mj_forward(m, d)


    def at_rest(self):
        # Private termination check, never returned as a client measurement.
        velocities = self.rig.data.qvel
        return (np.max(np.abs(velocities[:7])) < .01
                and np.linalg.norm(velocities[7:10]) < .001
                and np.linalg.norm(velocities[10:13]) < .01)
