import json
import secrets
from collections import OrderedDict
from contextlib import contextmanager
from functools import lru_cache

import numpy as np
import pybullet as bullet


HZ = 240
MASSES = np.arange(10, 31) / 10
FRICTIONS = np.arange(5, 46, 2) / 100
REFERENCE = (1.3, 0.19)
DEFAULT = (2.0, 0.25)
SIGMA = 0.025
SAMPLES = [HZ // 2, HZ]
ACTIONS = {"A": (0, 1, 3), "B": (3, 1, 3), "C": (5, 0.4, 2)}
HOLDOUT = ((1.75, 0.65, 2.5), (4.25, 1, 3.5), (0, 1, 2.25))
LIMIT = 12


def is_holdout(action):
    force, duration, speed = action
    return any(force == test_force and speed == test_speed and
               (not force or round(duration * HZ) == round(test_duration * HZ))
               for test_force, test_duration, test_speed in HOLDOUT)


@contextmanager
def world():
    client = bullet.connect(bullet.DIRECT)
    if client < 0:
        raise RuntimeError("Cannot create Bullet world")
    options = {"physicsClientId": client}
    try:
        bullet.setGravity(0, 0, -9.81, **options)
        bullet.setPhysicsEngineParameter(fixedTimeStep=1 / HZ, numSolverIterations=60, **options)
        plane = bullet.createCollisionShape(bullet.GEOM_PLANE, **options)
        floor = bullet.createMultiBody(0, plane, **options)
        bullet.changeDynamics(floor, -1, lateralFriction=1, **options)
        shape = bullet.createCollisionShape(bullet.GEOM_BOX, halfExtents=[0.2, 0.15, 0.05], **options)

        def slide(action, parameters, camera=None):
            force, duration, speed = action
            mass, friction = parameters
            block = bullet.createMultiBody(mass, shape, basePosition=[0, 0, 0.05], **options)
            try:
                bullet.changeDynamics(block, -1, lateralFriction=friction,
                                      linearDamping=0, angularDamping=0, **options)
                bullet.resetBaseVelocity(block, [speed, 0, 0], **options)
                position = (0, 0, 0.05)
                trace = np.zeros(HZ + 1)
                active = round(duration * HZ)
                if camera:
                    camera(client, block, 0)
                for step in range(HZ):
                    if step < active and force:
                        bullet.applyExternalForce(block, -1, [force, 0, 0], position,
                                                  bullet.WORLD_FRAME, **options)
                    bullet.stepSimulation(**options)
                    if camera:
                        camera(client, block, step + 1)
                    position, orientation = bullet.getBasePositionAndOrientation(block, **options)
                    trace[step + 1] = position[0]
                return trace
            finally:
                bullet.removeBody(block, **options)

        yield slide
    finally:
        bullet.disconnect(client)


def probabilities(log_weights):
    weights = np.exp(log_weights - log_weights.max())
    return weights / weights.sum()


def estimate(weights):
    return float(weights.sum(axis=1) @ MASSES), float(weights.sum(axis=0) @ FRICTIONS)


def interval(values, marginal):
    return values[np.searchsorted(marginal.cumsum(), [0.05, 0.95])].tolist()


def initial():
    return np.zeros((len(MASSES), len(FRICTIONS))), []


class Experiment:
    def __init__(self, oracle, prediction):
        self.oracle = oracle
        self.prediction = prediction
        self.sessions = OrderedDict()

    @lru_cache(maxsize=12)
    def grid(self, action):
        return np.array([[self.prediction(action, (mass, friction))[SAMPLES]
                          for friction in FRICTIONS] for mass in MASSES])

    def likelihood(self, action, observation):
        residuals = (self.grid(action) - observation) / SIGMA
        return -0.5 * (residuals ** 2).sum(axis=2)

    def update(self, state, action):
        previous, history = state
        if is_holdout(action) or len(history) >= LIMIT:
            raise ValueError("Not a calibration action")
        observation = self.oracle(action, REFERENCE)[SAMPLES]
        log_weights = previous + self.likelihood(action, observation)
        return log_weights, history + [(action, observation)]

    def scores(self, state):
        log_weights, history = state
        latest = probabilities(self.likelihood(*history[-1])) if history else probabilities(log_weights)
        batch = sum((self.likelihood(*item) for item in history), start=np.zeros_like(log_weights))
        methods = dict(Frozen=DEFAULT, Latest=estimate(latest),
                       Incremental=estimate(probabilities(log_weights)),
                       Batch=estimate(probabilities(batch)), Oracle=REFERENCE)
        observed = [self.oracle(action, REFERENCE) for action in HOLDOUT]
        results = {}
        for name, parameters in methods.items():
            errors = [self.prediction(action, parameters) - target
                      for action, target in zip(HOLDOUT, observed, strict=True)]
            results[name] = (100 * np.sqrt(np.mean(np.square(errors), axis=1))).tolist()
        return results

    def request(self, payload):
        if not isinstance(payload, dict):
            raise ValueError
        token = payload.get("token", "")
        if not isinstance(token, str):
            raise ValueError
        if token and token not in self.sessions:
            raise KeyError
        state = self.sessions[token] if token else initial()
        action = payload.get("action")
        if not isinstance(action, list) or len(action) != 3:
            raise ValueError
        for value, (low, high) in zip(action, [(0, 6), (0.1, 1), (0, 4)], strict=True):
            if type(value) not in (int, float) or not low <= value <= high:
                raise ValueError
        action = tuple(action)
        if payload.get("observe") is True:
            state = self.update(state, action)
            token = secrets.token_hex(16)
            self.sessions[token] = state
            if len(self.sessions) > 48:
                self.sessions.popitem(last=False)
        log_weights, history = state
        weights = probabilities(log_weights)
        parameters = estimate(weights)
        return dict(token=token, hz=HZ, reserved=is_holdout(action),
                    oracle=self.oracle(action, REFERENCE).tolist(),
                    prediction=self.prediction(action, parameters).tolist(),
                    mass=parameters[0], friction=parameters[1],
                    mass_interval=interval(MASSES, weights.sum(axis=1)),
                    friction_interval=interval(FRICTIONS, weights.sum(axis=0)),
                    weights=weights.tolist(), scores=self.scores(state),
                    holdout=HOLDOUT, presets=ACTIONS, limit=LIMIT,
                    history=[item[0] for item in history])


def evaluate():
    with world() as oracle, world() as prediction:
        experiment = Experiment(oracle, prediction)
        for sequence in ("", "A", "B", "AB", "BB", "BA", "ABC"):
            state = initial()
            for label in sequence:
                state = experiment.update(state, ACTIONS[label])
            scores = experiment.scores(state)
            print(json.dumps(dict(sequence=sequence, parameters=estimate(probabilities(state[0])),
                                  mean_cm={name: float(np.mean(values)) for name, values in scores.items()},
                                  per_action_cm=scores)))


if __name__ == "__main__":
    evaluate()
