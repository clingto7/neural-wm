# M2.4 independent evaluator (#11)

Run on the private operator side, after the method has stopped. No scoring
code runs in Station. ADR 6/7 fix the observation and deployment boundary.
The 0.80 pose IoU and 0.95 region coverage cutoffs are provisional, inclusive
with 1e-12 rounding tolerance. Each free-body box is projected from its eight
rotated vertices onto table XY. Convex clipping and inclusion-exclusion count
the projected union once even when the object tilts. Only a voluntarily
stopped deployment can pass. Each output represents one task/session (one
denominator for both rates). Aggregate by averaging those indicators across
matched sessions with the same task, protocol, profile, budget and K.
A missing first attempt contributes zero. Later successes and costs are
retained. A missing end event leaves the attempt incomplete and its time is
a lower bound through the last execution tick.

## Replay the parent's two development sessions

From experiments/active_real2sim on Mac, Python 3.9.6, NumPy 2.0.2:

```sh
python3 -B -m unittest discover
old=/Users/m1zu/Documents/tmp/neural-wm-active-real2sim/life.XAvdaa/life.XAvdaa
python3 -B m24_audit.py "$old/pose.audit" --k 2 --trusted-sha256 5ad273c06c84ce99555c1a24da8d6eed5ddb3b2357ee715727c8c2a2d5659cfa
python3 -B m24_audit.py "$old/region.audit" --k 2 --trusted-sha256 570a292c81811331b15dbedce837d8a21bc34ac368d6e1c72c0f9dd8a2740b06
```

These fingerprints identify the read-only files at handoff. Their history
before handoff is unverified. Fixture m24.1, matched development split only,
200 mm T, bottom weight, main protocol, profile B, seed 24, 8 s per phase.
The target clock restarts at each reset, 1 ms/frame. Goal center (0,120) mm,
pose upright T, region 240 mm square. Positions in the JSON are metres,
quaternions wxyz. RGB-D at 100 ms and joint angles (rad) at 10 ms. See
M24life.md for the generator, ASID model, calibration and start sequence.

| Task | Attempt 1 | Attempt 2 | First success rate | Success@2 |
|---|---:|---:|---:|---:|
| Pose | 0.112820 | 0.125487 | 0 | 0 |
| Region | 0.700750 | 0.715207 | 0 | 0 |

Both traces have exploration end at frame zero, two resets, two voluntary
stops at frame 200 (0.400 s deployment total), zero recorded exploration
accidents. Reset wall seconds and per-request execution ticks are in the
output. Legacy traces contain controller commands and encoder readings.
Measured tool–object contact, method code bytes, simulator work and compute
costs are unknown in those runs. New private end records sample actual
tool/object contacts after each control tick; they give onsets and occupied
tick time. Physical validation of that hook and real crash collection remain
with the parent on radar.

## #13 evidence handoff

The trusted collector keeps the target stream and an independent operator
receipt outside the method sandbox. At collection, pin SHA-256 of exact
ledger bytes in that receipt. The ledger pins exact target JSONL bytes and
method artifact bytes. Supply only operator-selected paths to verification.
Never obtain the trusted digest from the submitted bundle. Digests detect
post-collection changes; method-reported timing and simulation costs remain
claims by the method.

```sh
python3 -B m24_audit.py "$target" --ledger "$ledger" --trusted-sha256 "$receipt_digest" \
  --artifact "policy-v1=$policy1" --artifact "policy-v2=$policy2" \
  --artifact "world-v1=$world" --artifact "tools-v1=$tools" \
  --artifact "permissions-v1=$permissions" --k 2
```

Ledger JSON has target_sha256, code_revision (the collected code revision),
and method (one entry per opened deploy, in order, even after interruption).
Each entry has attempt, observation_seqs (public response request numbers
available before deploy), artifacts (binding ID to SHA-256, including policy,
world, tools, permissions and any weights other than "none"), and costs.
Include simulation_steps, selection_wall_s, program_wall_s, development_wall_s and
total_wall_s. Record every pre-deploy observation sequence number in order,
including prior attempts. Policy, permissions and tools always require nonempty
artifacts. Costs remain method reports. For nonzero simulation_steps, simulation_artifact must name a pinned entry
containing the simulation record (config, inputs and results). The attempt links to its frozen binding and target deploy
line; request/response line numbers index the original observations, actions
and encoder stream. Rerunning the evaluator verifies the same artifact bytes.
Without a ledger the CLI emits method=null. The historic demo recorded only
symbolic bindings. The protocol tests exercise separately anchored method
evidence, exact and just-below thresholds, abort followed by success,
continued deployment after success, drop, and interruption mid-record.
