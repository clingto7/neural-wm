import io
import json
import unittest

import numpy as np

from m21_server import serve
from m23_trajectory import Trajectories


class Plant:
    dt = .01
    limits = np.tile([-.5, .5], (7, 1))

    def __init__(self):
        self.t = 0.
        self.q = np.zeros(7)

    def encoders(self):
        return self.t, self.q.copy()

    def tcp(self, q):
        return q[:3].copy()

    def solve(self, xyz, seed):
        return np.r_[xyz, np.zeros(4)]

    def in_workspace(self, ref):
        return abs(ref[0]) <= .25

    def step(self, velocity):
        self.q += velocity * self.dt
        self.t += self.dt


def move(level, steps, target):
    return dict(op="trajectory", level=level, waypoints=[dict(steps=steps, target=target)])


class TrajectoryProtocol(unittest.TestCase):
    def run_session(self, requests):
        rig = Plant()
        samples = []
        controller = Trajectories(rig, budget_s=.04, callback=lambda r: samples.append(r.t))
        out, audit = io.StringIO(), io.StringIO()
        serve(rig, map(json.dumps, requests), out, audit, extensions=controller.extensions())
        return ([json.loads(s) for s in out.getvalue().splitlines()],
                [json.loads(s) for s in audit.getvalue().splitlines()], samples)

    def test_continuous_commands_and_sampling(self):
        replies, audit, samples = self.run_session([
            move("L0", 2, [.1]*7), {"op":"observe"}, {"op":"observe"},
            move("L1", 2, [.1, .1, .1]), {"op":"observe"}])
        self.assertEqual(samples, [.01, .02, .03, .04])
        self.assertEqual(replies[1], replies[2])
        self.assertGreater(replies[4]["joint_rad"][0], replies[1]["joint_rad"][0])
        commands = [row["data"]["velocity_cmd_rad_s"] for row in audit if row["event"]=="execution"]
        self.assertEqual(len(commands), 4)
        self.assertEqual(max(abs(v) for row in commands for v in row), 1.)

    def test_rejection_is_atomic_and_budget_cannot_be_bypassed(self):
        bad = move("L0", 1, [.1]*7)
        bad["waypoints"].append({"steps": 1, "target": [1.]*7})
        replies, audit, samples = self.run_session([
            bad, move("L1", 1, [9., 0., .1]), {"op":"reset"},
            move("L0", 4, [0.]*7), move("L1", 1, [0., 0., .1]),
            {"op":"jog","delta_rad":.01}, {"op":"observe"}])
        self.assertEqual(replies[:3], [{"error":"invalid_request"}]*3)
        self.assertTrue(replies[3]["ok"])
        self.assertEqual(replies[4:6], [{"error":"budget_exhausted"}]*2)
        self.assertEqual(replies[6]["time_s"], .04)
        self.assertEqual(len(samples), 4)

    def test_both_levels_enforce_tcp_envelope_before_execution(self):
        replies, audit, samples = self.run_session([
            move("L0", 1, [.3]*7), move("L1", 2, [.3, 0., .1]),
            move("L1", 1, [True, 0., .1]), {"op":"observe"}])
        self.assertEqual(replies[:3], [{"error":"invalid_request"}]*3)
        self.assertEqual(samples, [])
        self.assertEqual(replies[3]["time_s"], 0.)

    def test_settling_consumes_ticks_and_cannot_exceed_budget(self):
        for budget, expected in ((.5, .21), (.15, .15)):
            rig = Plant()
            rig.at_rest = lambda: rig.t >= .16
            log = []
            controller = Trajectories(rig, budget)
            reply = controller.settled(move("L0", 1, [0.]*7), rig,
                                       lambda t, *_: log.append(t))
            self.assertAlmostEqual(reply["elapsed_target_s"], expected)
            self.assertAlmostEqual(log[-1], expected)
            self.assertAlmostEqual(rig.t, expected)
