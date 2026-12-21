"""M0.2 diagnostic only. Pose labels are private and never put in Episode."""
import json
import numpy as np
from scipy.optimize import least_squares

from protocol import DEV, FRAMES
from replay import Estimate
from target import Target
from check import errors

# New endpoints disjoint from development, scored only after fitting.
TEST = {"right": (.052, .02, 88), "left": (-.018, .035, 105)}
STARTS = (.15, .45)


def fit(estimate, motion, observed, start):
    def forward(mu):
        return estimate.replay(motion, mu)[1][FRAMES, :2]

    def residual(x):
        return (forward(x[0]) - observed).ravel()

    def jac(x):
        _, grad = estimate.sensitivity(motion, x[0])
        return grad[FRAMES, :2].reshape(-1, 1)

    g = jac([start]).ravel()
    checks = []
    for h in (1e-4, 1e-6):
        fd = (residual([start+h]) - residual([start-h])) / (2*h)
        checks.append(float(np.linalg.norm(fd-g) / max(np.linalg.norm(fd), 1e-12)))
    result = least_squares(residual, [start], jac=jac, bounds=(.05, .65), max_nfev=20)
    mu = float(result.x[0])
    print(json.dumps(dict(start=start, relative_error=checks, estimate=mu,
                          status=result.status, evaluations=result.nfev),
                     allow_nan=False), flush=True)
    return mu


def main():
    estimate = Estimate()
    target = Target(.25)
    try:
        episode, poses, _ = target._record(DEV["straight"])
        fits = [(x, fit(estimate, episode.motion, poses[FRAMES, :2], x)) for x in STARTS]
        for name, action in TEST.items():
            target.reset()
            clip, truth, _ = target._record(action)
            def score(mu):
                return errors(estimate.replay(clip.motion, mu)[1], truth)
            for x, mu in fits:
                print(json.dumps(dict(test=name, start=x, before=score(x), after=score(mu)),
                                 allow_nan=False), flush=True)
    finally:
        target.close()


if __name__ == "__main__":
    main()
