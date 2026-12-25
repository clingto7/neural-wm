"""One bounded, replaceable sequence of System 0 setpoints per robot."""

from collections import deque

import mujoco as mj
import numpy as np


class Servo:
    def __init__(self, control):
        self.control = control
        self.plant = control.plant
        self.reset()

    @property
    def frame(self):
        return round((self.plant.encoders()[0] - self.control.start_s) / self.plant.dt)

    def reset(self):
        self.pending = deque()
        self.ref = self.plant.encoders()[1].copy()

    def capabilities(self):
        return {
            "modes": {
                "L0": "absolute joint positions rad",
                "L1": "world TCP xyz m + unit quaternion wxyz",
            },
            "joint_order": [self.plant.rig.model.joint(i).name for i in range(7)],
            "limits_rad": self.plant.limits.tolist(),
            "velocity_limit_rad_s": 1.0,
            "workspace_m": [[-0.30, -0.30, 0.024], [0.30, 0.30, 0.45]],
            "tick_s": self.plant.dt,
            "max_chunk_ticks": 2000,
            "max_points": 32,
        }

    def solve(self, target, seed):
        m, d = self.plant.rig.model, self.plant.scratch
        quat = target[3:]
        if abs(np.linalg.norm(quat) - 1) > 1e-6:
            raise ValueError
        jac = np.empty((6, m.nv))
        q = seed.copy()
        for _ in range(80):
            d.qpos[:7] = q
            mj.mj_fwdPosition(m, d)
            tcp = d.site("tcp")
            current = np.empty(4)
            mj.mju_mat2Quat(current, tcp.xmat)
            delta = np.empty(6)
            delta[:3] = target[:3] - tcp.xpos
            # World-frame orientation residual, including near-pi rotations.
            mj.mju_subQuat(delta[3:], quat, current)
            delta[3:] = tcp.xmat.reshape(3, 3) @ delta[3:]
            if np.linalg.norm(delta) < 1e-6:
                return q
            mj.mj_jacSite(m, d, jac[:3], jac[3:], tcp.id)
            j = jac[:, :7]
            dq = j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(6), delta)
            q = np.clip(q + np.clip(dq, -0.12, 0.12), *self.plant.limits.T)
        raise ValueError("unreachable TCP pose")

    def submit(self, request):
        if (
            set(request) != {"op", "level", "points"}
            or request["op"] != "trajectory"
            or request["level"] not in ("L0", "L1")
            or not isinstance(request["points"], list)
            or not 1 <= len(request["points"]) <= 32
        ):
            raise ValueError
        begin = frame = self.frame
        start = self.plant.encoders()[1]
        pending = deque()
        for p in request["points"]:
            if (
                not isinstance(p, dict)
                or set(p) != {"frame", "target"}
                or type(p["frame"]) is not int
                or not frame < p["frame"] <= begin + 2000
                or not isinstance(p["target"], list)
                or len(p["target"]) != 7
                or not all(type(v) in (float, int) and -10 <= v <= 10 for v in p["target"])
            ):
                raise ValueError
            end = np.array(p["target"], dtype=float)
            if request["level"] == "L1":
                end = self.solve(end, start)
            lo, hi = self.plant.limits.T
            count = p["frame"] - frame
            if (
                not self.control.fits(p["frame"] - begin)
                or np.any(end < lo)
                or np.any(end > hi)
                or np.max(abs(end - start)) > count * self.plant.dt + 1e-9
            ):
                raise ValueError
            for q in np.linspace(start, end, count + 1)[1:]:
                if not self.plant.in_workspace(q):
                    raise ValueError
                pending.append(q)
            start, frame = end, p["frame"]
        replaced = len(self.pending)
        self.pending = pending
        return {"ok": True, "frame": begin, "through": frame, "replaced": replaced}

    def tick(self, record):
        if not self.control.fits(1):
            raise ValueError("budget exhausted")
        if self.pending:
            self.ref = self.pending.popleft()
        self.control._tick(self.ref, self.plant.rig, record)
