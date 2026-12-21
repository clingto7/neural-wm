"""Public Push-T v1 observations. World coordinates, SI, integer physics ticks."""
from dataclasses import dataclass
import numpy as np

HZ, FPS, STEPS = 240, 30, 240
FRAMES = np.arange(0, STEPS + 1, HZ // FPS)
SIZE = 256
START = (0., -.145)
# Absolute endpoint and duration of the outbound stroke, followed by a hold.
DEV = {"straight": (0., .045, 96), "offset": (.024, .045, 96),
       "diagonal": (-.055, .025, 84), "still": (*START, 96)}


def commands(start, action):
    x, y, duration = action
    end = np.asarray([x, y], dtype=float)
    if not isinstance(duration, int) or not 1 <= duration <= STEPS:
        raise ValueError("duration must be in physics ticks")
    if not np.all(np.abs(end) <= .24):
        raise ValueError("invalid pusher endpoint")
    u = np.minimum(np.arange(1, STEPS + 1) / duration, 1.)[:, None]
    return np.asarray(start) + (end - start) * u


@dataclass(frozen=True)
class Motion:
    tick: np.ndarray
    command: np.ndarray
    xy: np.ndarray
    velocity: np.ndarray

    def __post_init__(self):
        if not np.array_equal(self.tick, self.tick[0] + np.arange(STEPS + 1)):
            raise ValueError("missing or reordered telemetry")
        for a, n in [(self.command, STEPS), (self.xy, STEPS + 1),
                     (self.velocity, STEPS + 1)]:
            if a.shape != (n, 2) or not np.isfinite(a).all():
                raise ValueError("bad pusher samples")


@dataclass(frozen=True)
class Episode:
    motion: Motion
    rgb: np.ndarray
    K: np.ndarray
    camera_to_world: np.ndarray

    def save(self, path):
        m = self.motion
        with open(path, "xb") as f:
            np.savez_compressed(f, version="push-t-v1", hz=HZ, tick=m.tick,
                                command=m.command, xy=m.xy, velocity=m.velocity,
                                frame_tick=m.tick[FRAMES], rgb=self.rgb, K=self.K,
                                camera_to_world=self.camera_to_world)


def load_episode(path):
    with np.load(path, allow_pickle=False) as r:
        if str(r["version"]) != "push-t-v1" or int(r["hz"]) != HZ:
            raise ValueError("unexpected capture format")
        m = Motion(r["tick"], r["command"], r["xy"], r["velocity"])
        if not np.array_equal(r["frame_tick"], m.tick[FRAMES]):
            raise ValueError("camera and telemetry are not aligned")
        if r["rgb"].shape != (len(FRAMES), SIZE, SIZE, 3) or r["rgb"].dtype != np.uint8:
            raise ValueError("unexpected camera format")
        return Episode(m, r["rgb"], r["K"], r["camera_to_world"])
