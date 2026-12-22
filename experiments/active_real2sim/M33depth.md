# M3.3 · Staged silhouette and optical-depth supervision (#17)

## Public API for #20

Call `m33.clip_loss(world, clip, values, weights=(wm, wd))` per stage. The opt-in result is `(objective, transforms, parts)`. The first two outputs retain M33 tensor conventions. The objective equals `wm * parts['mask'] + wd * parts['depth_m2']`. Both components are differentiable CPU float64 scalars. Each weight is finite and nonnegative. Zero disables its contribution. Omitting the keyword preserves #16's two-result API. Per-frame dictionaries in `parts['counts']` count sampled valid, foreground (subset of valid), occluded and invalid pixels. Only acquisition-time camera calibration, metric depth, measured FK and fixed M31 geometry enter the loss.

The depth renderer blends each top-face height above the table by its soft occupancy, then takes the maximum height along each calibrated ray. It converts that height to optical-axis metres and averages squared depth error over all valid samples, including table background. For tilted views this is a top-face approximation. The ribbon along each projected edge supplies a pose derivative. The mask term retains #16's foreground normalization. Stride limits the long image dimension to 80 samples. Missing depth planes, nonfinite or nonpositive depths and non-downward rays carry zero weight. Returns above the highest estimated top plus 12 mm count as inferred occlusions. This heuristic can miss low arm pixels. The foreground threshold is 8 mm. Neither classification is a direct occlusion or instance annotation. Fully missing clips give zero loss, zero gradient and no optimizer step.

## Reproduce the paired experiment

Use the #16 train and held public JSONL files identified by SHA-256 in README.md at c054e77. The fixed object is the 200 mm T fixture on the ASID Panda station, profile B, seed 22. Both splits cover 0–6.4 s from independently reset poses. Train uses the nominal sweep and held the offset, shortened sweep. The shared start is M32 a (mass 0.2 kg, table friction open). Acquisition seconds align 100 Hz measured FK and 10 Hz top frames. M33 selects up to 16 equally spaced ordered frame indices including endpoints. The report records actual indices, times, hashes and library versions. XY and optical depth are metres, yaw radians. No random optimizer initialization.

From experiments/active_real2sim with fresh geometry and starts directories:

~~~sh
python3 -B -m unittest discover
python3 -B m31_world.py "$TRAIN_PUBLIC_JSONL" geom --line 1 --index 0
python3 -B m32_demo.py demo geom/world.json starts
python3 -B m33_depth_demo.py starts/a.json "$TRAIN_PUBLIC_JSONL" "$HELD_PUBLIC_JSONL" \
  --steps 4 --depth-start 0 --mask-weight 1 --depth-weight 625 > paired.json
~~~

Both fits use the same train frames, Adam steps and starting snapshot. The combined run enables depth from the specified zero-based update. Its default weight is the inverse square of a nominal 40 mm height, a working scale chosen before held scoring. The best train state minimizes the final configured objective across all steps including initialization. The report retains every candidate, both frozen M32 snapshots, initial held scores, both held scores and wall seconds per fit/score. Compare each component independently and keep ties and increases. Timings include optimizer initialization in fit and exclude file loading.

## Mac evidence and remaining validation

The deterministic test fixture uses one 80 × 90 × 40 mm box, zero RNG draws, frame IDs 0/1/2 at 0/0.1/0.2 s, train tool height 30 mm and lifted held height 250 mm. Under the one-step CLI test both selected step 1. Both held mask scores were 0.246970 and both depth MSEs were 0.0000385891 m². One cold mask fit took 0.319 s and the following combined fit 0.007 s. Each score took about 0.0015 s. Startup dominates this timing. The public-seam test checks the depth-only friction gradient against central differences (step 1e−5, 1% relative tolerance), weighted addition and all-missing gradient. Mixed raw frames exercise foreground, table, a high occluder and invalid returns.

The parent README records #16's real held mask degradation from 0.391164 to 0.408640. Real #17 paired gradients, held errors, costs and consistency with MuJoCo replay await parent execution on radar. The lifted toy tie supplies no evidence of improved transfer.
