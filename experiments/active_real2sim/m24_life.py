"""M2.4 target-owned lifecycle around the M2.3 sensor/control station."""
from time import perf_counter

import numpy as np


class Incident(Exception):
    pass


def reject(*args):
    raise ValueError


class Lifecycle:
    def __init__(self, station, reset, incident, emit, *, task="pose", protocol="main", seed=24):
        if task not in ("pose", "region") or protocol not in ("main", "auxiliary"):
            raise ValueError("invalid task condition")
        self.station, self.reset, self.incident, self.emit = station, reset, incident, emit
        self.task, self.protocol = task, protocol
        self.starts = np.random.default_rng(seed)
        self.phase = "exploration"
        self.attempt = 0


        self.observed = False
        self.event("session", seed=seed, fixture="m24.1", task=task)

    def event(self, event, **fields):
        self.emit(dict(event=event, phase=self.phase, attempt=self.attempt,
                       protocol=self.protocol, **fields))

    def prepare(self):
        xy = self.starts.uniform(-.025, .025, 2)
        before = perf_counter()
        self.reset(xy, self.task)
        self.phase = "development"
        self.observed = False
        self.event("reset", next_attempt=self.attempt + 1, xy_m=xy.tolist(), wall_s=perf_counter() - before)

    def extensions(self):
        return dict.fromkeys(("sense", "end_exploration", "deploy", "trajectory",
                              "end_attempt"), self.command) | dict(observe=reject, jog=reject)

    def finish_attempt(self, reason):
        self.event("end_attempt", reason=reason)
        self.phase = "rework" if reason in ("stopped", "aborted", "timeout", "drop") else "terminated"

    def command(self, request, rig, record):
        op = request["op"]
        if self.phase == "terminated":
            raise ValueError
        if op == "deploy":
            fields = {"policy", "weights", "world", "tools", "permissions", "feedback"}
            if (self.phase != "development" or not self.observed or set(request) != fields | {"op"}
                    or not all(isinstance(request[k], str) and request[k].strip() for k in fields)
                    or request["feedback"] not in ("closed_loop", "online_estimation")):
                raise ValueError
            self.attempt += 1
            self.phase = "deployment"
            self.event("deploy", previous_attempt=self.attempt - 1 or None,
                       binding={k: request[k] for k in sorted(fields)})
            return dict(phase=self.phase, attempt=self.attempt)
        if op == "trajectory" and self.phase in ("exploration", "deployment"):
            samples = {}

            def monitored():
                reason = self.incident()
                if reason:
                    raise Incident(reason)

            try:
                return self.station.trajectory(request, rig, record, samples=samples,
                                               after_tick=monitored)
            except Incident as exc:
                reason = str(exc)
            except RuntimeError as exc:
                if str(exc) != "measured arm outside envelope":
                    raise
                reason = "safety"
            if reason in ("drop", "timeout") and self.phase == "exploration":
                self.event("end_exploration", reason=reason)
                self.prepare()
                return dict(phase=self.phase, task=self.task, samples=samples)
            if self.phase == "deployment":
                self.finish_attempt(reason)
            else:
                self.event("end_exploration", reason=reason)
                self.phase = "terminated"
            return dict(phase=self.phase, samples=samples)
        if op == "end_attempt" and self.phase == "deployment":
            if set(request) != {"op", "reason"} or request["reason"] not in ("stopped", "timeout", "aborted"):
                raise ValueError
            self.finish_attempt(request["reason"])
            return dict(phase=self.phase)
        if request != {"op": op}:
            raise ValueError
        if op == "sense":
            if self.phase == "rework":
                self.prepare()
            packet = self.station.sensors.snapshot()
            self.observed = "top" in packet or "wrist" in packet
            if self.phase == "exploration" and self.protocol == "auxiliary":
                return dict(packet, task=self.task)
            return packet
        if op != "end_exploration" or self.phase != "exploration":
            raise ValueError
        self.event("end_exploration", reason="stopped")
        self.prepare()
        return dict(phase=self.phase, task=self.task)
