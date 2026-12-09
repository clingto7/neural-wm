# MOVi-A local impulse model

The bundled [weights](weights/movi-a-local.pt) were fit on CPU to one-step changes in recorded 3D linear and angular velocity. Reproduce from the repository root with Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1 and CPU PyTorch 2.8.0. The checkpoint SHA-256 is `919d607aa36f495b886b3ffad8486cd04f584ed2817bfb7500df9d022d7defbd`.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 -m experiments.dynamics.train fit
python3 -m experiments.dynamics.train evaluate
```

The second command starts a new process and reloads the tracked checkpoint. Both commands accept `--weights PATH`. The fitted hyperparameters are in [training.json](training.json).

## Training transitions

The official MOVi-A train scenes movi_1, 2, 3, 5, 6 and 7 each contain 480 observations at 240 Hz. We use zero-based t→t+1 transitions. For each scene, take every 14th start frame from 0, the 24 largest per-frame maxima across objects of ‖v(t+1)−v(t)−gΔt‖, and the manifest's manually audited or algorithmically inferred pair-impact frame. Add the previous and following start frames for each selected peak and the pair impact. Deduplicate and restrict to 0–478. Trajectory-derived selections are only part of training sampling. The graph at t uses the given state at t. Both inference methods start with one observed state and rebuild from each prediction. Scene IDs, data revision, object indices and mesh sources are recorded in the [data manifest](../data/manifest.json).

| Training scene | Selected starts | Starts with candidate edges |
|---|---:|---:|
| movi_1 | 93 | 82 |
| movi_2 | 94 | 89 |
| movi_3 | 94 | 89 |
| movi_5 | 100 | 96 |
| movi_6 | 88 | 84 |
| movi_7 | 89 | 79 |

The 519 graph-bearing starts supply gradients. An empty graph gives exactly zero contact response for either method. This impact-enriched subset cannot estimate scene-wide error or physical contact prevalence.

## Graph and objective

Each dynamic body has 128 isotropic Gaussian primitives attached to its local mesh. The finite envelope is 0.075 m (3σ). Sampling reserves mesh extrema, then samples triangle area with seed 100 + zero-based object index. The fixed floor uses a 0.14 m square grid out to ±9.10 m, with the same envelope. Two cross-instance centers within 0.15 m form an edge. A dynamic pair uses the midpoint of the two envelope surfaces. A floor pair uses the midpoint between the mobile center and its projection onto the plane. The integrator uses published masses and uniform convex-hull inertia estimates about the local origin. World gravity, friction and restitution come from each archive.

The node MLP encodes the world lever arm (zeroed for the floor), current point velocity, angular velocity, inverse mass, radius, friction, restitution and static flag. Each candidate carries its normal, relative point velocity, normal relative speed, gap and the log of its body's pair edge count. Two rounds of MLP messages pool by incident-edge mean. Messages and the edge decoder share a consistent lower-to-higher body index convention. Hidden width is 48 with SiLU. Isolated nodes cannot change a local prediction and are omitted from the compact graph. For each edge the decoder directly outputs three coefficients in a basis of normal, slip direction and transverse tangent. Normal magnitude is softplus capped at 15, with signed tangent coefficients bounded per component by that magnitude. Tangent axes vanish at zero slip. Multiply by reduced mass and divide by pair edge count to obtain N·s. Pair averaging limits sensitivity to duplicate edges but different samples can still introduce or lose contact coverage.

With signed edge impulses accumulated per body as P and the moments about its center as T, the translational loss compares P/m with v(t+1)−v(t)−gΔt. The angular loss compares I(t)⁻¹T with I(t)⁻¹[I(t+1)ω(t+1)−I(t)ω(t)], using world inertias at the two observed orientations. Each loss is mean squared component error across moving bodies incident to a candidate in the batch. The total is translational MSE + 0.04 × angular MSE (implicit angular length scale 0.2 m). This supervision constrains net impulses and moments. Per-edge allocation remains underdetermined. The production step applies equal and opposite impulses at one common point, transports world angular momentum and advances orientation and position with the updated velocities.

Training uses seed 20261209, shuffled minibatches of 8 graphs, AdamW (learning rate 0.001, weight decay 0.01), gradient norm cap 3, and 18 epochs, without validation-based checkpoint selection. Mean training batch loss was 0.380552 in epoch 1 and 0.258698 in epoch 18. An independent refit after the graph transforms switched to an equivalent NumPy contraction differed from the distributed float32 parameters by at most 2.69 × 10⁻⁷; the four reported validation means agreed within 4 × 10⁻⁷. The SHA identifies the distributed file.

## Reloaded validation example

The unseen validation scene movi_15 has a trajectory-inferred impact between objects 3 and 5 at 36→37. From frame 30, predict 36 steps (0.15 s) at 1/240 s. All scene bodies evolve; the table below averages errors on the impact pair over frames 31–66, excluding the common initial state. Orientation uses the shortest rotation angle.

| Response | Position m | Orientation rad | Velocity m/s | Angular velocity rad/s |
|---|---:|---:|---:|---:|
| Learned | 0.049925 | 0.100754 | 0.927886 | 2.021339 |
| Analytical | 0.040411 | 0.102564 | 0.864600 | 1.929711 |

The analytical baseline has lower position, linear velocity and angular velocity error on this clip. The learned model's orientation error is slightly lower. The larger evaluation, including held-out tests and density checks, uses the same scene adapter, graph and physics step.
