"""Private M4 task lifecycle. Only the JSONL replies cross the method boundary."""
import re
from time import perf_counter

import numpy as np

from m24_life import Lifecycle


def brief(task):
    """Illustrative mini-grid, not a sensor sample or evaluation instance."""
    pose = task == "pose"
    return dict(
        objective="align footprint with cyan outline" if pose else "move into cyan region, any heading",
        metric="footprint IoU" if pose else "fraction of footprint in region",
        threshold=.8 if pose else .95,
        goal_rule=dict(marker="cyan", center_bounds_m=[[-.05, .05], [.11, .16]],
                       yaw_bounds_rad=[-.35, .35] if pose else [0., 0.]),
        example=dict(legend="O object, G marked goal, * overlap. Schematic only.",
                     start=["..GG.", ".....", ".OO.."] if pose else ["..GGG", "..GGG", ".OO.."],
                     final=["..**.", ".....", "....."] if pose else ["..GGG", "..**G", "....."]))


class TaskSession(Lifecycle):
    def __init__(self, station, reset, incident, emit, *, task, seed, cases=2, k=2):
        if cases < 2 or k < 1:
            raise ValueError("need multiple cases and positive K")
        self.seed, self.cases, self.k = seed, cases, k
        self.frozen = None
        self.counts = [0]*cases
        self.index = None
        self.goals = targets(task, seed, cases)
        super().__init__(station, reset, incident, emit, task=task, seed=seed)

    def event(self, event, **fields):
        if event == "session":
            fields.update(fixture="m4.1", cases=self.cases, k=self.k)
        if self.index is not None:
            fields.update(case=self.index, trial=self.counts[self.index])
        super().event(event, **fields)

    def prepare(self):
        # Even a drop/timeout cannot reveal a task before a snapshot receipt.
        self.phase = "snapshot_pending"

    def task_brief(self):
        return brief(self.task)

    def start_xy(self, index, trial):
        return initial_xy(self.seed, index, trial)

    def reveal(self, request):
        if (set(request) != {"op", "snapshot_sha256"}
                or not isinstance(request["snapshot_sha256"], str)
                or not re.fullmatch("[0-9a-f]{64}", request["snapshot_sha256"])):
            raise ValueError
        if self.phase == "exploration":
            self.event("end_exploration", reason="stopped")
        self.event("snapshot", sha256=request["snapshot_sha256"])
        self.phase = "development"
        reply = dict(phase=self.phase, task=self.task, brief=self.task_brief())
        self.event("task_reveal", reply=reply)
        return reply

    def deploy(self, request):
        binding = dict(request)
        del binding["op"]
        next_index = self.attempt if self.attempt < self.cases else None
        if next_index is None:
            next_index = binding.pop("retry", None)
            if type(next_index) is not int or not 0 <= next_index < self.cases:
                raise ValueError
        index = next_index
        first = self.counts[index] == 0
        if (self.counts[index] >= self.k or
                set(binding) != {"policy", "weights", "world", "tools", "permissions", "feedback"}
                or not all(isinstance(v, str) and v.strip() for v in binding.values())
                or not re.fullmatch("[0-9a-f]{64}", binding["policy"])
                or binding["feedback"] not in ("closed_loop", "online_estimation")
                or (first and self.frozen is not None and self.frozen != binding)):
            raise ValueError
        if self.frozen is None:
            self.frozen = binding.copy()
            self.event("freeze", binding=self.frozen)
        self.index = index
        self.counts[index] += 1
        self.attempt += 1
        xy = self.start_xy(index, self.counts[index])
        start = perf_counter()
        self.reset(xy, self.task, self.goals[index])
        self.event("reset", xy_m=xy.tolist(), goal=self.goals[index], wall_s=perf_counter()-start)
        self.phase = "deployment"
        self.event("deploy", binding=binding)
        return dict(phase=self.phase, attempt=self.attempt, case=index, trial=self.counts[index])

    def command(self, request, rig, record):
        if self.phase in ("development", "rework") and request["op"] == "deploy":
            return self.deploy(request)
        if self.phase == "deployment" and request["op"] in ("sense", "trajectory", "end_attempt"):
            if request["op"] == "trajectory":
                latest = request.get("latest") is True
                if latest:
                    request = {k:v for k,v in request.items() if k != "latest"}
                reply = super().command(request, rig, record)
                self.event("trajectory_end")
                if latest and "samples" in reply:
                    reply["samples"] = {k:v[-1:] for k,v in reply["samples"].items()}
                return reply
            return super().command(request, rig, record)
        if self.phase in ("exploration", "snapshot_pending") and request["op"] == "end_exploration":
            return self.reveal(request)
        if self.phase != "exploration":
            raise ValueError
        reply = super().command(request, rig, record)
        if self.phase == "snapshot_pending":
            reply.pop("task", None)
        return reply


def initial_xy(seed, index, trial):
    # Independent per trial, so optional rework order cannot alter paired starts.
    return np.random.default_rng([seed, index, trial]).uniform(-.025, .025, 2)


def targets(task, seed, cases):
    rule = brief(task)["goal_rule"]
    limits = np.array([*rule["center_bounds_m"], rule["yaw_bounds_rad"]])
    return np.random.default_rng([seed, 0, 0, 1]).uniform(*limits.T, size=(cases, 3)).tolist()


def place_markers(model, goal):
    # Keep goal geoms fixed in the world frame, with no collision affinity.
    x, y, angle = goal
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    for name in ("pose_bar", "pose_stem", "region"):
        geom = model.geom(name)
        geom.pos[:2] = [x, y]
        if name != "region":
            part = model.geom(name.removeprefix("pose_"))
            geom.pos[:2] += rot @ part.pos[:2]
            geom.size[:2] = part.size[:2]
        # Compiled markers start axis-aligned. Invalidate the SAMEFRAME shortcut.
        model.geom_sameframe[geom.id] = 0
        geom.quat[:] = [np.cos(angle/2), 0., 0., np.sin(angle/2)]
