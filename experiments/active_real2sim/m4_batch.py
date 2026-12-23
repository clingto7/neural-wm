"""Batched open-loop transitions for M4 exported Panda worlds."""
import numpy as np
import mujoco as mj
from mujoco.rollout import Rollout


STATE = mj.mjtState.mjSTATE_FULLPHYSICS
INPUT = mj.mjtState.mjSTATE_CTRL | mj.mjtState.mjSTATE_QFRC_APPLIED


def state(model, data):
    x = np.empty(mj.mj_stateSize(model, STATE))
    mj.mj_getState(model, data, x, STATE)
    return x


class NativeBatch:
    """One MjData per worker. Models are read-only during a batch."""
    def __init__(self, models, workers=2):
        self.models = list(models)
        if not self.models or workers < 1:
            raise ValueError("need worlds and workers")
        m = self.models[0]
        if (m.nq, m.nv, m.nu, mj.mj_stateSize(m, STATE)) != (14,13,7,28):
            raise ValueError("expected M4 Panda state")
        self.workers = min(workers, len(self.models))
        self.pool = Rollout(nthread=self.workers)
        self.data = [mj.MjData(m) for _ in range(self.workers)]

    def run(self, starts, inputs):
        x, u = np.asarray(starts, float), np.asarray(inputs, float)
        n = len(self.models)
        if (x.shape != (n,28) or u.ndim != 3 or u.shape[0] != n or u.shape[2] != 20
                or not u.shape[1] or not np.isfinite(x).all() or not np.isfinite(u).all()):
            raise ValueError("expected finite N x 28 initial states and N x ticks x 20 controls")
        y, _ = self.pool.rollout(self.models, self.data, x, u, control_spec=INPUT)
        times = x[:,0,None] + np.array([m.opt.timestep for m in self.models])[:,None]*np.arange(1,u.shape[1]+1)
        if not np.isfinite(y).all() or not np.allclose(y[:,:,0], times, rtol=0, atol=1e-8):
            raise RuntimeError("divergent rollout")
        return y

    def close(self):
        self.pool.close()
