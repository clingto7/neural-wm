# MOVi-A trajectory subset

Ten complete 480-frame trajectories from the public RigidFormer-MOVi release at revision `e78514b479b11acfa5d23d28f1211d7830646ff9`. The upstream scene split is preserved. Six training scenes are movi_1, 2, 3, 5, 6, 7. Validation uses movi_15 and 27. Test uses movi_4 and 72. The subset was selected for trackable two-body collisions and ground support, so frequencies here cannot estimate event prevalence. [Pinned release and licensing](https://huggingface.co/datasets/frankzydou/RigidFormer-MOVi/blob/e78514b479b11acfa5d23d28f1211d7830646ff9/README.md)

`manifest.json` lists upstream row offsets, local paths, the zero-based object pair and the starting frame of its inferred collision step. The phase windows specify inclusive frame bounds and the affected body. From the repository root:

```sh
python3 experiments/data/fetch.py /tmp/movi-a-rebuild
python3 experiments/data/audit.py movi_1
python3 experiments/data/audit.py movi_4
```

The fetcher checks the serving revision and compares every reconstructed NumPy field with its bundled counterpart. A future change to the rows API serving revision causes verification to stop. Meshes come from immutable revision URLs, with SHA-256 checks in the manifest.

## Scene schema and conventions

Use `with numpy.load(path, allow_pickle=False) as scene:`. The trajectory arrays use shape (480, number of objects, components). Their published float32 values are preserved. Frames 0–479 are separated by 1/240 s. The simulator used ten 1/2400 s substeps per output interval. World coordinates use metres with +Z up. Positions track the center of mass, quaternions use wxyz, velocities use m/s and angular velocities are world-frame rad/s. Transform local mesh vertices by the published uniform size, rotate with the quaternion, then translate by position. Floor height is 0 m.

The archives store each object's shape, size, mass (kg), friction and restitution (dimensionless) and recovered flag, plus scene gravity (m/s²), floor friction and restitution, frame and step rates. Published states and properties are direct trajectory fields. Upstream marks any replay-recovered state tracks through the recovered flag. These rows supply no solver contact points, pair event labels, per-edge impulses, internal substep histories or inertia tensors. The dynamics adapter estimates body-frame inertia around the published origin from a uniformly dense scaled convex hull, integrated over tetrahedra and normalized to the published mass. Inertia estimates can differ from the simulator's collision shape and mass distribution. See [the adapter](../dynamics/scene.py).

## Evaluation window selection and coverage

Pair impacts were selected offline when both bodies were above 0.85 m, had opposing gravity-corrected impulses with pair residual below 0.001 N·s, impulse magnitude above 0.3 N·s and summed angular-speed-vector changes above 1 rad/s. Each pair is an inference from motion. For support, audit.py searches for 25 consecutive frames with minimum transformed vertex height within ±0.02 m of the floor. Rest additionally requires speed below 0.03 m/s and spin below 0.08 rad/s on every frame. Moving support requires one or both speed limits to be exceeded at every frame. Across each of the 24 transitions, the upward gravity-corrected velocity increment must also be at least half the increment needed to balance gravity (Δv_z − g_z Δt ≥ 0.5 |g_z| Δt). This excludes ballistic arcs close to the floor. Each phase uses the first qualifying start, breaking ties by object index. The upward impulse is inferred from motion. Simultaneous body contacts can contribute, and contacts between recorded frames are unresolved.

The candidate graph reads only current poses and fixed local surface centers. Each density uses area-weighted triangle sampling with seed 100 + body index and radius 0.075 m per center. The following counts compare the same pair at frames t−1, t and t+1. The impulse magnitude is for one body in the step t→t+1.

| Scene | Pair | t | Impulse N·s | Angular velocity changes rad/s | Edges at 128 centers | Edges at 512 centers |
|---|---|---:|---:|---|---|---|
| movi_1 | 0,1 | 47 | 3.085005 | 2.404744, 1.510765 | 3, 3, 3 | 15, 21, 29 |
| movi_4 | 0,2 | 31 | 11.634949 | 6.479064, 4.833103 | 0, 0, 0 | 14, 20, 35 |

The lower density misses the held-out impact throughout frames 28–34. At 512 centers its first edge in that window occurs at frame 29. Frame 32 retains 35 edges even though the next pair impulse is below 0.000001 N·s.

## Attribution

The trajectory subset is extracted from RigidFormer-MOVi, derived from Amaury Wei and Olga Fink's HOPNet MOVi scenes. Data use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The three unmodified Kubric KuBasic collision OBJ files use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
