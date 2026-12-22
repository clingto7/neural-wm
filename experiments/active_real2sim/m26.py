"""One exploration action, task reveal, and one frozen deployment over public JSONL."""
import hashlib
import inspect
import json
import time

from m25 import Session


def independent(frame):
    """Standalone Python policy. Hold the measured arm with a small joint displacement."""
    target = list(frame["encoder"]["joint_rad"])
    target[0] += .005
    return json.dumps(dict(op="trajectory", level="L0", waypoints=[dict(steps=100, target=target)]))


def trial(replies, requests, record, save, entries, operator=None, *, rounds=1):
    if type(rounds) is not int or not 1 <= rounds <= 8:
        raise ValueError("invalid frozen feedback horizon")
    start = time.monotonic()
    observations = []
    seq = -1
    inference = compute = 0.

    def journal(event, data):
        nonlocal seq
        if event == "request":
            seq += 1
        if event == "reply" and any(k in data for k in ("top", "wrist", "samples", "encoder")):
            observations.append(seq)
        record(event, data)

    wire = Session(None, None, replies, requests, journal)

    def choose(frame, role):
        nonlocal inference
        if operator is None:
            return inspect.getsource(independent)
        then = time.monotonic()
        try:
            return operator.choose(frame, role, record)
        finally:
            duration = time.monotonic() - then
            inference += duration
            record("selection", dict(role=role, wall_s=duration))

    def execute(frame, code):
        def run(source, snapshot):
            nonlocal compute
            then = time.monotonic()
            try:
                if operator is None:
                    return independent(snapshot)
                return operator.run(source, snapshot)
            finally:
                duration = time.monotonic() - then
                compute += duration
                record("compute", dict(wall_s=duration))

        # Session.step validates the sandbox's action before any station write.
        action = Session(lambda: True, run, replies, requests, journal)
        action.call = lambda request: frame if request == {"op": "sense"} else wire.call(request)
        return action.step(code)

    frame = wire.call({"op": "sense"})
    result = execute(frame, choose(frame, "exploration"))
    exploration_summary = {k: result[k] for k in ("ok", "elapsed_target_s", "note") if k in result}
    if result.get("phase") == "terminated":
        return
    if result.get("phase") != "development":
        result = wire.call({"op": "end_exploration"})
    task = result["task"]
    if task not in ("pose", "region"):
        raise ValueError("unexpected task")
    frame = wire.call({"op": "sense"})
    code = choose(frame, f"deployment for Push-to-{task}. Exploration reply: "
                  + json.dumps(exploration_summary))
    artifacts = {}

    def pin(data):
        raw = data.encode()
        digest = hashlib.sha256(raw).hexdigest()
        save(raw)
        artifacts[digest] = digest
        return digest

    policy = pin(code)
    tools = pin("m25 Session validation; " + (operator.image if operator else "stdlib independent"))
    permissions = pin(f"{rounds} frozen steps, each public sense then validated trajectory or sense")
    binding = dict(policy=policy, weights="none", world="none", tools=tools,
                   permissions=permissions, feedback="closed_loop")
    costs = dict(simulation_steps=0, selection_wall_s=inference, program_wall_s=compute,
                 development_wall_s=time.monotonic()-start)
    entry = dict(attempt=1, observation_seqs=list(observations), artifacts=artifacts, costs=costs)
    opened = wire.call(dict(op="deploy", **binding))
    if opened != {"phase": "deployment", "attempt": 1}:
        raise RuntimeError("unexpected deployment acknowledgement")
    entries.append(entry)
    try:
        for _ in range(rounds):
            result = execute(wire.call({"op": "sense"}), code)
            if "phase" in result:
                break
        else:
            wire.call({"op": "end_attempt", "reason": "stopped"})
    finally:
        costs.update(program_wall_s=compute, total_wall_s=time.monotonic()-start)
