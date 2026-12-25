"""Absolute deadlines during deployment, active ticks only during exploration."""

import os
import time

from m4_clock import Realtime
from m21_server import serve


class Stream(Realtime):
    def update(self):
        life = self.life
        servo = life.servo
        active = life.phase == "deployment" or (life.phase == "exploration" and servo.pending)
        if active and self.start is None:
            self.start = time.monotonic() - self.elapsed()
            self.peak_lag = 0.0
        while active:
            delay = self.start + self.elapsed() + self.plant.dt - time.monotonic()
            if delay > 0:
                return delay
            self.peak_lag = max(self.peak_lag, -delay)
            try:
                servo.tick(self.record_tick)
                reason = life.incident()
            except RuntimeError as error:
                if str(error) != "measured arm outside envelope":
                    raise
                reason = "safety"
            if reason:
                if life.phase == "deployment":
                    life.finish_attempt(reason)
                else:
                    life.event("end_exploration", reason=reason)
                    life.phase = "terminated" if reason == "safety" else "snapshot_pending"
                servo.reset()
                break
            active = life.phase == "deployment" or bool(servo.pending)
        if self.start is not None:
            self.report()
        return None

    def record_tick(self, t, velocity, joints):
        self.life.event("tick", velocity_cmd_rad_s=velocity, joint_rad=joints)
        if self.life.servo.frame % 10 == 0:
            self.life.station.sensors.snapshot()


def stream(rig, audit, life, source, output):
    clock = Stream(life, life.servo.control, rig)
    clock.source, clock.fd = source.fileno(), output.fileno()
    blocking = os.get_blocking(clock.fd)
    os.set_blocking(clock.fd, False)
    try:
        serve(rig, clock.lines(), clock, audit, extensions=life.extensions())
    finally:
        os.set_blocking(clock.fd, blocking)
        if clock.start is not None:
            clock.report()
        if life.phase == "deployment":
            life.finish_attempt("stream_closed")
        elif life.phase == "exploration":
            life.event("end_exploration", reason="stream_closed")
        life.servo.reset()
        life.event("clock_session", wall_s=time.monotonic() - clock.wall)
