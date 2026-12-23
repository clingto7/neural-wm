"""Real-time target clock. Only the serving thread touches physics or OpenGL."""
import os
import select
import time

from m21_server import serve
from m24_life import Incident


class Realtime:
    """Pace motion against an absolute epoch, filling client waits with hold ticks."""

    def __init__(self, life, control, rig):
        self.life, self.control, self.rig = life, control, rig
        self.plant = control.plant
        self.start = None
        self.wall = time.monotonic()
        self.pending = bytearray()
        self.closed = False

    def read(self):
        data = os.read(self.source, 65536)
        if not data:
            self.closed = True
        self.pending.extend(data)
        if len(self.pending) > 1024 * 1024:
            raise ConnectionError("input queue exceeded 1 MiB")

    def elapsed(self):
        return self.plant.encoders()[0] - self.control.start_s

    def pace(self, rig):
        # Stop an in-flight command on EOF. A complete queued line may
        # already be waiting in a piped (non-interactive) client.
        if b"\n" not in self.pending and select.select([self.source], [], [], 0)[0]:
            self.read()
            if self.closed:
                raise Incident("stream_closed")
        if self.start is None:  # exploration is charged by executed ticks
            return
        delay = self.start + self.elapsed() - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self.peak_lag = max(self.peak_lag, time.monotonic() - self.start - self.elapsed())

    def report(self):
        elapsed = self.elapsed()
        wall = time.monotonic() - self.start
        self.life.event("clock", target_s=elapsed, wall_s=wall,
                        drift_s=wall-elapsed, peak_lag_s=max(self.peak_lag, wall-elapsed))
        self.start = None

    def update(self):
        """Return max seconds until next tick. None permits indefinite waiting."""
        if self.start is None:
            return None
        while self.life.phase == "deployment":
            delay = self.start + self.elapsed() + self.plant.dt - time.monotonic()
            if delay > 0:
                return delay
            if not self.control.fits(1):
                self.life.finish_attempt("timeout")
                break
            try:
                self.control._tick(self.hold, self.rig, self.record_hold)
            except Incident as incident:
                self.life.finish_attempt(str(incident))
            except RuntimeError as error:
                if str(error) != "measured arm outside envelope":
                    raise
                self.life.finish_attempt("safety")
        self.report()
        return None

    def record_hold(self, t, velocity, joints):
        self.life.event("hold", velocity_cmd_rad_s=velocity, joint_rad=joints)
        if round(t * 1000) % 10 == 0:
            self.life.station.sensors.snapshot()
        reason = self.life.incident()
        if reason:
            raise Incident(reason)

    def wrap(self, handler):
        def command(request, rig, record):
            before = self.life.phase
            reply = handler(request, rig, record)
            if before == "exploration" and self.life.phase != before:
                self.life.event("exploration_wall", wall_s=time.monotonic()-self.wall)
            if self.life.phase == "deployment":
                if self.start is None:
                    self.start = time.monotonic() - self.elapsed()
                    self.peak_lag = 0.
                if before != "deployment" or request["op"] == "trajectory":
                    self.hold = self.plant.encoders()[1].copy()
            elif self.start is not None:
                self.report()
            return reply
        return command

    def lines(self):
        # A partial JSON line must not pause the target clock.
        while True:
            delay = self.update()
            boundary = self.pending.find(b"\n")
            if boundary >= 0:
                line = self.pending[:boundary+1]
                del self.pending[:boundary+1]
                yield line.decode()
                continue
            if self.closed:
                return
            if select.select([self.source], [], [], delay)[0]:
                self.read()

    def write(self, text):
        # A client that stops draining images cannot suspend a deployment.
        if self.closed:
            return
        data = memoryview(text.encode())
        while data:
            delay = self.update()
            if select.select([], [self.fd], [], delay)[1]:
                try:
                    data = data[os.write(self.fd, data):]
                except BlockingIOError:
                    continue

    def flush(self):
        pass


def serve_realtime(rig, source, output, audit, life, control):
    if control.callback is not None or not control.fits(1):
        raise ValueError("need a dedicated controller with at least one tick")
    clock = Realtime(life, control, rig)
    clock.source = source.fileno()
    clock.fd = output.fileno()
    blocking = os.get_blocking(clock.fd)
    handlers = {op: clock.wrap(handler) for op, handler in life.extensions().items()}
    os.set_blocking(clock.fd, False)
    control.callback = clock.pace
    try:
        serve(rig, clock.lines(), clock, audit, extensions=handlers)
    finally:
        os.set_blocking(clock.fd, blocking)
        control.callback = None
        if clock.start is not None:
            clock.report()
        life.event("clock_session", wall_s=time.monotonic()-clock.wall)
