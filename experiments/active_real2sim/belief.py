"""Incremental RGB evidence over (table friction, local CoM dx, dy)."""
from itertools import product
import numpy as np

GRID = np.array(list(product((.16, .30, .44), (-.01, 0., .01), (-.015, 0., .015))))
PRIOR = np.array([.30, 0., 0.])
SCALE = np.array([.07, .005, .0075])


class Belief:
    """Save additive grid losses, plus a short history for gradient refinement."""
    def __init__(self):
        self.losses = np.zeros(len(GRID))
        self.history = []
        self.best = PRIOR.copy()

    def update(self, objective):
        fresh = np.array([objective(x) for x in GRID])
        if not np.all(np.isfinite(fresh)):
            raise FloatingPointError("invalid candidate score")
        total = self.losses + fresh
        prefix = self.history + [objective]

        def score(x):
            return float(sum(f(x) for f in prefix))

        winner = int(np.argmin(total))
        x = self.best.copy()
        value = score(x)
        if total[winner] < value:
            x, value = GRID[winner].copy(), float(total[winner])
        accepted = 0
        # Treat derivatives as proposals only. Contact switches can spoil signs.
        for _ in range(3):
            g = sum(f(x, True)[1] for f in prefix)
            if not np.isfinite(g).all():
                raise FloatingPointError("invalid RGB gradient")
            direction = g*SCALE
            direction /= max(np.linalg.norm(direction), 1e-12)
            for step in (1., .5, .25, .125):
                new = np.clip(x-step*SCALE*direction, [.05,-.02,-.03], [.65,.02,.03])
                loss = score(new)
                if loss < value:
                    x, value = new, loss
                    accepted += 1
                    break
            else:
                break
        self.best, self.losses, self.history = x, total, prefix
        return dict(round=len(prefix), latest=GRID[fresh.argmin()].tolist(),
                    cumulative=GRID[winner].tolist(), estimate=x.tolist(),
                    accepted=accepted, mean_loss=value/len(prefix),
                    grid_loss=total.tolist())
