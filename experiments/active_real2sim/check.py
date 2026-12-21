"""Development checks only. Hidden states are scored in memory."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from protocol import DEV, FRAMES, SIZE, STEPS
from target import Target
from replay import Estimate


def errors(a, b):
    delta = a[:, :3] - b[:, :3]
    dot = np.abs(np.sum(a[:, 3:] * b[:, 3:], axis=1))
    angle = np.degrees(2 * np.arccos(np.clip(dot, 0, 1)))
    return dict(mm=float(1000 * np.sqrt(np.mean(np.sum(delta**2, axis=1)))),
                deg=float(np.sqrt(np.mean(angle**2))))


def check(out):
    mu = .25
    estimate = Estimate()
    target = Target(mu)
    try:
        for name, action in DEV.items():
            target.reset()
            episode, truth, penetration = target._record(action)
            motion = episode.motion
            assert episode.rgb.shape == (len(FRAMES), SIZE, SIZE, 3)
            assert episode.rgb.dtype == np.uint8 and episode.rgb[0].std() > 5
            state, pred = estimate.replay(motion, mu)
            _, wrong = estimate.replay(motion, .55)
            _, command = estimate.replay(motion, mu, measured=False)
            travel = 1000 * np.linalg.norm(truth[-1, :2] - truth[0, :2])
            lag = 1000 * np.max(np.linalg.norm(motion.command-motion.xy[1:], axis=1))
            report = dict(action=name, travel_mm=travel, penetration_mm=1000*penetration, lag_mm=lag,
                          measured=errors(pred, truth), command=errors(command, truth),
                          wrong_mu=errors(wrong, truth))
            print(json.dumps(report, allow_nan=False), flush=True)
            assert np.isfinite(pred).all() and np.isfinite(wrong).all()
            if name == "still":
                assert travel < 1 and report["measured"]["mm"] < 1
            else:
                assert travel > 10 and lag > 1
                assert report["measured"]["mm"] < report["wrong_mu"]["mm"]
                assert report["measured"]["mm"] < 5
                assert report["measured"]["deg"] < 2
                assert not np.array_equal(episode.rgb[0], episode.rgb[-1])
            if out is not None:
                path = out / (name + ".npz")
                episode.save(path)
                with np.load(path, allow_pickle=False) as record:
                    assert set(record.files) == {"version", "hz", "tick", "command", "xy",
                                                 "velocity", "frame_tick", "rgb", "K", "camera_to_world"}
                    np.testing.assert_array_equal(record["frame_tick"], motion.tick[FRAMES])
                    np.testing.assert_array_equal(record["rgb"], episode.rgb)
            if name == "straight":
                follow = target.execute((0., -.1, 120))
                assert follow.motion.tick[0] == STEPS
                np.testing.assert_array_equal(follow.motion.xy[0], motion.xy[-1])
                _, continued = estimate.replay(follow.motion, mu, state=state)
                np.testing.assert_array_equal(continued[0], pred[-1])
                target.reset()
                again = target.execute(action)
                np.testing.assert_array_equal(motion.xy, again.motion.xy)
                # Change one channel alone to catch accidental command-only replay.
                shifted = replace(motion, xy=motion.xy + [0.01, 0.])
                _, changed = estimate.replay(shifted, mu)
                assert errors(pred, changed)["mm"] > .01
    finally:
        target.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    folder = p.parse_args().out
    if folder:
        folder.mkdir(parents=True, exist_ok=False)
    check(folder)
