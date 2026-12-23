"""Private M4 task lifecycle. Only the JSONL replies cross the method boundary."""
import re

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
    def __init__(self, station, reset, incident, emit, *, task, seed):
        super().__init__(station, reset, incident, emit, task=task, seed=seed)

    def event(self, event, **fields):
        if event == "session":
            fields["fixture"] = "m4.1"
        super().event(event, **fields)

    def prepare(self):
        # Even a drop/timeout cannot reveal a task before a snapshot receipt.
        self.phase = "snapshot_pending"

    def reveal(self, request):
        if (set(request) != {"op", "snapshot_sha256"}
                or not isinstance(request["snapshot_sha256"], str)
                or not re.fullmatch("[0-9a-f]{64}", request["snapshot_sha256"])):
            raise ValueError
        if self.phase == "exploration":
            self.event("end_exploration", reason="stopped")
        self.event("snapshot", sha256=request["snapshot_sha256"])
        self.phase = "development"
        reply = dict(phase=self.phase, task=self.task, brief=brief(self.task))
        self.event("task_reveal", reply=reply)
        return reply

    def command(self, request, rig, record):
        if self.phase in ("exploration", "snapshot_pending") and request["op"] == "end_exploration":
            return self.reveal(request)
        if self.phase != "exploration":
            raise ValueError
        reply = super().command(request, rig, record)
        if self.phase == "snapshot_pending":
            reply.pop("task", None)
        return reply
