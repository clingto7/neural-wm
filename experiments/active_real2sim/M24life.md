# M2.4 task lifecycle (#10)

The target uses the M2.2 sensor stream and the M2.3 Station with
`Trajectories.settled`. ADR 6/7 fix the observation and reset boundaries.
The main protocol starts with a bare tabletop. Ending exploration reveals
either a filled T footprint to align with (pose) or a square to enter at any
angle (region). Both are non-contact world geoms photographed by the cameras.
The T silhouette conveys size and shape after reveal. Auxiliary runs show the
selected marking and task immediately and carry a separate protocol label.

## Reproduction

From experiments/active_real2sim on Mac, Python 3.9.6, NumPy 2.0.2:

```sh
python3 -B -m unittest discover
python3 -B m24_life_demo.py example
```

Parent Panda simulation, using an unused private audit path:

```sh
run=$(mktemp -d)
python3 -B m24_life_demo.py example | python3 -B m24_life_demo.py serve \
  --panda ~/ws/asid/env/robot/inverse_kinematics/franka/panda.xml \
  --protocol main --task pose --profile B --seed 24 --budget-s 8 \
  --audit "$run/audit.jsonl" > "$run/client.jsonl"
```

Repeat with region or auxiliary and a fresh directory. Fixture m24.1 uses the
ASID XML hash checked by panda.configure, 200 mm T, hidden bottom weight,
matched development cases only. There is no training or held-out split.
PCG64 seed 24 generates successive independent XY translations uniform in
±25 mm, identity orientation, same sequence across methods. Exploration
starts at (0,0). Goal center (footprint bounding box) is (0,120) mm in table
XY. Square side 240 mm. Both epochs use the same installed sensor calibration.
Each reset starts target time and the controller budget at zero. Frame number
is round(target seconds / 0.001). Demo requests 100 ticks per attempt plus
measured settling ticks at the same rate. M2.3 charges both to the phase.
Station samples the encoder at 10 ms and RGB-D at 100 ms. Positions and depth
use metres, joint angles radians, target and reset wall time seconds.

## JSONL contract for #11 and #12

One private target per session. Expose stdin/stdout only. At the public seam:

- `sense` returns the current sensor packets. Loss of view leaves control with
  the method. `trajectory` accepts the unchanged M2.3 timed waypoints and
  returns the public samples acquired up to normal completion or an incident.
  For interactive profile C, each epoch begins with a ready pair and encoder
  packet retaining noise and clock offsets. Subsequent samples can lag or drop.
- `end_exploration` reveals the task and resets to sequence entry one.
  `sense` must acquire a new image before deployment.
- `deploy` accepts exactly the fields emitted by the example. Bind code,
  weights, estimated world, tool set and permission manifest by immutable
  artifact ID. Feedback is closed_loop or online_estimation. The latter
  permits policy-defined within-attempt updating. The target records one
  binding per attempt and accepts only sensing, trajectories and end_attempt
  until that attempt ends. #12 must resolve IDs to pinned artifacts, enforce
  process capabilities and keep audit/target sources inaccessible. The JSON
  endpoint cannot attest to the identity of code on the other end.
- `end_attempt` takes reason stopped, aborted or timeout. Rework uses
  method-owned memory and prior public sensor replay. The first subsequent
  sense prepares the next shared start. Deploy again with the preserved or
  revised world and policy. Stopping at EOF consumes no extra initial state.
  Success is scored offline and never triggers a transition.

The exclusive audit file interleaves M2.1 request/response/execution records
with {lifecycle: row}. A lifecycle row belongs to the enclosing request
between request and response, or to session setup/teardown. Every row carries
protocol, phase, attempt (zero during exploration), frame and target time.
Session records identify task, seed, budget, fixture and sensor profile.
Reset records carry next_attempt, initial XY and reset wall seconds. Deploy
records carry binding and previous_attempt. End records include reason and
private final free-body XYZ and quaternion (wxyz) before reset. Group by
session and attempt, retain aborted attempts, and separate auxiliary runs.
Stream closure during exploration or deployment records stream_closed.
Abrupt process kill can leave only the opening deploy record; count it as
incomplete. Public replies contain no score, truth pose or success signal.

The development fixture treats arm envelope violations and arm-link
penetration deeper than 2 mm against the object/table as severe. It checks
safety before a body origin below −40 mm (drop), then phase budget exhaustion.
These are private per-tick conditions. A drop ends exploration or the current
attempt. Safety ends the session. Physical severity thresholds, RGB-D
visibility/occlusion, actual settling and Panda collision behaviour await the
parent's MuJoCo runs. The Mac protocol tests use scripted incidents and
sensor packets. They exercise hidden/revealed goals, loss of view, voluntary
stop, drop, severe termination, matched retries, frozen deployment and
re-observation. They do not measure manipulation success.
