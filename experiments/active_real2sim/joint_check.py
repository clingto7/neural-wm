"""Private parity and gradient tests for the three-parameter dynamics."""
import numpy as np
from protocol import DEV
from target import Target
from replay import Estimate, inverse_shift_matrix
from check import errors
from scene import model


def check():
    engine = Estimate()
    base = model(.25)
    for shift in [(0., 0.), (.009, -.012), (-.008, .015)]:
        env = Target(.25, com_shift=shift)
        try:
            m = env._model
            np.testing.assert_array_equal(m.geom_pos, base.geom_pos)
            np.testing.assert_array_equal(m.body_inertia, base.body_inertia)
            np.testing.assert_allclose(m.body_ipos[-1,:2]-base.body_ipos[-1,:2], shift)
            np.testing.assert_allclose(m.body_invweight0, base.body_invweight0)
            c = m.body("object").ipos
            inv = 1./m.body_mass[-1] + c @ inverse_shift_matrix(base) @ c
            np.testing.assert_allclose(m.dof_invweight0[2:5], inv)
            clip, truth, _ = env._record(DEV["straight"])
            x = np.array([.25, *shift])
            q, g = engine.sensitivity(clip.motion, x)
            assert np.isfinite(g).all() and g.shape == (241,7,3)
            np.testing.assert_allclose(g[0], 0.)
            def forward(a):
                return engine.replay(clip.motion, a)[1]
            np.testing.assert_allclose(q, forward(x), atol=1e-6)
            unshifted = forward(.25)
            if not any(shift):
                np.testing.assert_allclose(q, unshifted, atol=1e-6)
            err = errors(q, truth)
            print("shift", shift, "same", err, "nominal", errors(unshifted, truth))
            assert err["mm"] < 5
            fd = []
            for delta in np.diag([1e-6, 1e-8, 1e-8]):
                col = (forward(x+delta)-forward(x-delta))/(2*delta.sum())
                fd.append(col[:,:3])
            fd = np.stack(fd, -1)
            norm = lambda a: np.linalg.norm(a.reshape(-1, 3), axis=0)
            print("relative FD error", norm(fd-g[:,:3])/np.maximum(norm(fd), 1e-10))
        finally:
            env.close()


if __name__ == "__main__":
    check()
