"""Verify one learned step is invariant to object IDs on held-out MOVi-A graphs."""
import numpy as np
from scipy.spatial.transform import Rotation

from . import physics
from .model import load_response
from .scene import DATA, load_scene


def main():
    scene = load_scene(DATA / "scenes/test/movi_4.npz", count=512)
    response = load_response()
    # Full reverse changes every pair's storage order, including floor pairs.
    order = np.arange(len(scene.bodies))[::-1]
    direct = scene.bodies
    permuted = [direct[i] for i in order]
    for t in (31, 425):
        state = scene.state(t)
        reordered = physics.State(*(value[order] for value in
                                    (state.position, state.quaternion, state.velocity, state.omega)))
        g = physics.graph(direct, state, scene.margin, scene.gravity)
        assert len(g.i) > 0
        if t == 31:
            assert np.any((g.owner[g.i] == 0) & (g.owner[g.j] == 2))
        outputs = [physics.step(b, s, scene.dt, response, scene.gravity, scene.margin)
                   for b, s in ((direct, state), (permuted, reordered))]
        a, b = outputs
        differences = [np.max(np.abs(x - y[order])) for x, y in (
            (a.position, b.position), (a.velocity, b.velocity), (a.omega, b.omega))]
        rotation = (Rotation.from_quat(a.quaternion).inv()
                    * Rotation.from_quat(b.quaternion[order])).magnitude().max()
        print(f"frame {t}, {len(g.i)} edges: max |dx|, |dv|, |dω|, angle",
              *[f"{v:.3g}" for v in [*differences, rotation]])
        np.testing.assert_array_less([*differences, rotation], [1e-6, 1e-5, 1e-5, 1e-6])


if __name__ == "__main__":
    main()
