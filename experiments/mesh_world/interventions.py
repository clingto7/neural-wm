"""Known controls in SI. arm is a signed distance from a fixed scene anchor."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Action:
    xy: tuple
    impulse: bool = False
    arm: float = 0.0
    wall: float | None = None


TRAIN = (
    Action((0.95, 0)),
    Action((0.74, 0), True),
    Action((0.66, 0.25), True, 0.025),
    Action((0, 0.94), wall=0.124),
)
TEST = {
    "slide1": Action((0.46, 0.52)),
    "slide2": Action((-0.79, 0.31)),
    "push1": Action((0.34, 0.57), True),
    "push2": Action((0.8, -0.25), True),
    "spin1": Action((0.1, 0.69), True, -0.019),
    "spin2": Action((0.53, -0.42), True, 0.032),
    "wall1": Action((0.25, 0.95), wall=0.15),
    "wall2": Action((-0.21, 0.89), wall=0.115),
    "mixed1": Action((0.24, 0.82), True, -0.012, 0.107),
    "mixed2": Action((-0.19, 0.9), True, 0.015, 0.109),
    "still": Action((0, 0)),
}

# Independent replication after inspecting the baseline failure, not used by fit.
REPEAT = {
    "slide1": Action((0.78, -0.19)),
    "slide2": Action((-0.33, 0.64)),
    "push1": Action((0.55, -0.28), True),
    "push2": Action((-0.39, 0.58), True),
    "spin1": Action((0.65, 0.21), True, -0.028),
    "spin2": Action((-0.25, 0.68), True, 0.017),
    "wall1": Action((0.34, 1.02), wall=0.132),
    "wall2": Action((-0.17, 0.97), wall=0.155),
    "mixed1": Action((-0.08, 0.86), True, -0.016, 0.12),
    "mixed2": Action((0.23, 0.84), True, 0.023, 0.118),
    "still": Action((0, 0)),
}


@dataclass(frozen=True)
class WallProbe(Action):
    normal: tuple = (0, 1)


def directions(center):
    # Post-hoc diagnostic. Same distance to wall and same initial speed.
    result = {"still": Action((0, 0))}
    for tag, (x, y) in {
        "north": (0, 1),
        "west": (-1, 0),
        "south": (0, -1),
        "east": (1, 0),
    }.items():
        for tangent in (-0.22, 0.22):
            result[f"{tag}/{tangent}"] = WallProbe(
                (x - y * tangent, y + x * tangent),
                wall=float(x * center[0] + y * center[1] + 0.141),
                normal=(x, y),
            )
    return result
