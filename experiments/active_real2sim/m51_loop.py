"""Continuous M5.1 public exploration and prefix receipts."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time


class Interrupted(RuntimeError):
    pass


class Session:
    def __init__(self, client, limit):
        self.client = client
        self.limit = limit
        self.history = []
        self.before_motion = None
        self.disconnected = False
        self.frame = self.through = self.discarded = self.replaced = 0

    def call(self, op, **args):
        if op not in ("capabilities", "trajectory", "sense"):
            raise ValueError("exploration only")
        if op == "trajectory" and any(p["frame"] > self.limit for p in args["points"]):
            self.discarded += 1
            return dict(error="over_budget")
        if op == "trajectory" and self.before_motion:
            self.before_motion(args["points"][-1]["frame"])
        try:
            reply = self.client.call(op, **args)
        except (EOFError, BrokenPipeError):
            self.disconnected = True
            if op == "trajectory":
                self.through = max(self.through, args["points"][-1]["frame"])
            raise
        self.history.append(deepcopy(dict(request=dict(op=op, **args), reply=reply)))
        if op == "sense" and "frame" not in reply:
            raise Interrupted
        if "frame" in reply:
            if not self.frame <= reply["frame"] <= self.limit:
                raise ValueError("invalid station clock")
            self.frame = reply["frame"]
        if op == "trajectory" and reply.get("ok"):
            self.through = reply["through"]
            self.replaced += reply["replaced"]
        return reply


def explore(session, budgets, step, seal):
    """One callback per decision. Carry forward only completed inference."""
    receipts = {}

    def checkpoint(end):
        # #81 may issue several packets in one call. Seal before crossing a budget.
        crossed = [b for b in budgets if max(session.frame, session.through) <= b < end]
        if crossed and len(session.history) > sealed_length:
            receipt = seal(session, None)
            receipts.update(dict.fromkeys(crossed, receipt))

    session.before_motion = checkpoint
    reason = None
    idle = 0
    while True:
        frame = session.frame
        if frame == session.limit:
            reason = "budget"
        receipt = seal(session, reason)
        sealed_length = len(session.history)
        for budget in budgets:
            if max(frame, session.through) <= budget:
                receipts[budget] = receipt
        if reason:
            session.before_motion = None
            return dict(reason=reason, snapshots=receipts, final=receipt)
        try:
            choice = step(session)
            reason = None if choice in ("reject", "continue", "rejected") else choice
        except Interrupted:
            reason = "interrupted"
        except (EOFError, BrokenPipeError):
            reason = "disconnect"
        if session.disconnected:
            reason = "disconnect"
        idle = idle+1 if frame == session.frame else 0
        if idle >= 3 and not reason:
            reason = "stalled"


def collaborate(session, state, hypothesis, reviewer):
    """Use #81 only at frame zero. A rejected proposal is still reviewable."""
    if session.frame:
        return followup(session, state, reviewer)
    if session.limit < 5600:
        session.discarded += 1
        return "insufficient_budget"
    import m32
    from m51_collaborate import propose, resolve, comparable, digest

    notes = state["notes"]
    if "proposal" not in state:
        proposal = propose(state["scene"], state["panda"], hypothesis)
        state["proposal"] = proposal
        public = proposal.shortlist
        notes["simulation_wall_s"] += public["preview_s"]
        notes["inference_wall_s"] += public["proposal_s"]-public["preview_s"]
        notes["shortlist"] = public
        notes["review_sha256"] = digest(comparable(public))
        base = state["worlds"][0]
        state["members"] = {k: dict(base, belief=m32.update(
            base["belief"], {"table_friction": hypothesis[k+"_mu"]}))
            for k in ("base", "alternative")}
        state["worlds"] = list(state["members"].values())
        notes["prior"] = hypothesis
    proposal = state["proposal"]
    decision = ask(notes, reviewer, proposal.shortlist)
    result = resolve(session, proposal, decision)
    result.pop("top", None)  # raw exposures already in public history
    notes["resolution"] = result
    if decision["index"] is None:
        return "reject"
    if "failure" in result:
        return "partial" if session.frame else "reject"
    state["actions"] = result["actions"]
    order = sorted(result["first_m"], key=result["first_m"].get)
    state["worlds"] = [state["members"][key] for key in order]
    notes.update(errors_m=result["next_m"], order=order,
                 validation="5200 selection, 5600 next exposure",
                 evidence="public top relief RMS in metres, trajectory and sensor history")


def ask(notes, reviewer, prompt):
    start = time.monotonic()
    try:
        decision = reviewer(deepcopy(prompt))
    finally:
        notes["inference_wall_s"] += time.monotonic()-start
    notes["decisions"].append(dict(frame=prompt["frame"], decision=decision))
    return decision


def followup(session, state, reviewer):
    notes = state["notes"]
    prompt = dict(frame=session.frame, remaining=session.limit-session.frame,
                  evidence=notes.get("errors_m"), order=notes.get("order"),
                  actions=["continue", "reject", "stop"])
    choice = ask(notes, reviewer, prompt)
    if choice["action"] in ("stop", "reject"):
        return choice["action"]
    if choice["action"] != "continue":
        return "reject"
    limit = session.limit//100*100
    if limit <= session.frame:
        session.discarded += 1
        return "insufficient_budget"

    from m51_disagreement import candidate, _image
    request = continuation(state["actions"], limit, .006)
    point = request["points"][0]
    end = point["frame"]
    lo, hi = state["scene"]["capabilities"]["workspace_m"]
    if not all(a <= x <= b for a, x, b in zip(lo, point["target"], hi)):
        return "workspace"
    start = time.monotonic()
    try:
        # Replay the entire accepted prefix in estimates, never reset the station.
        forecast, videos = candidate(state["members"], state["actions"]+[request],
                                     state["panda"], [end], notes["errors_m"])
    except (ValueError, RuntimeError) as error:
        notes["preview_failure"] = str(error)
        return "preview_failed"
    finally:
        notes["simulation_wall_s"] += time.monotonic()-start
    notes["decisions"][-1]["forecast"] = forecast
    failure = append(session, request)
    if failure:
        return failure
    state["actions"].append(request)
    top = session.history[-1]["reply"]["top"]
    start = time.monotonic()
    try:
        observed = _image(top, state["worlds"][0]["world"])[None]
        update(state, videos, observed, round(top["time_s"]*1000), end)
    except ValueError as error:
        notes["evidence_failure"] = str(error)
        return "unobservable"
    finally:
        notes["inference_wall_s"] += time.monotonic()-start
    notes["decisions"][-1]["errors_m"] = notes["errors_m"]


def update(state, videos, observed, exposure, end):
    from m51_disagreement import errors
    if exposure != end:
        return
    rms = errors(videos, observed)
    order = sorted(rms, key=rms.get)
    state["worlds"] = [state["members"][key] for key in order]
    state["notes"].update(errors_m=rms, order=order,
                          validation=f"public depth RMS at frame {end}, no held-out data")


def continuation(actions, limit, distance_m):
    """Continue the selected planar stroke at up to 15 mm/s."""
    import math
    a, b = [p for packet in actions for p in packet["points"]][-2:]
    dx, dy = [b["target"][i]-a["target"][i] for i in range(2)]
    norm = math.hypot(dx, dy)
    ticks = min(400, limit-b["frame"])
    if not norm or ticks <= 0 or not 0 < distance_m <= .006:
        raise ValueError("invalid continuation")
    target = b["target"].copy()
    for i, delta in enumerate((dx, dy)):
        target[i] += distance_m*ticks/400*delta/norm
    return dict(op="trajectory", level="L1", points=[dict(frame=b["frame"]+ticks, target=target)])


def write(path, data):
    Path(path).write_text(json.dumps(data, allow_nan=False, indent=2))


def smoke(session, state):
    if session.frame >= 300:
        return "stop"
    q = state["scene"]["initial"]["encoder"]["joint_rad"].copy()
    q[0] -= .01*(1+session.frame//100)
    return append(session, dict(op="trajectory", level="L0", points=[
        dict(frame=min(session.limit, session.frame+100), target=q)]))


def append(session, request):
    reply = session.call(**request)
    if not reply.get("ok"):
        return "rejected"
    time.sleep((session.through-session.frame)/1000+.02)
    deadline = time.monotonic()+15
    while session.frame < session.through:
        session.call("sense")
        if time.monotonic() > deadline:
            return "stalled"
        if session.frame < session.through:
            time.sleep(.05)


def run(client, root, budgets, decide, *, reveal=True, publish=None):
    import m51_agent
    import m51_scene
    from m51_freeze import freeze

    panda = os.environ["M4_PANDA"]
    session = Session(client, max(budgets))
    scene = m51_agent.packet(session.call("capabilities"), session.call("sense"))
    start = time.monotonic()
    saved = m51_scene.estimate(scene["initial"], panda)
    notes = dict(prior="uniform 0.25 kg; default friction", revision="M5.1 #84",
                 evidence="frame zero RGB-D; public exchanges archived",
                 uncertainty="unidentified mass, friction and occluded shape",
                 validation="initial reconstruction only", limitations="single extrusion",
                 decisions=[], simulation_wall_s=0., inference_wall_s=time.monotonic()-start)
    state = dict(scene=scene, panda=panda, worlds=[saved], notes=notes)
    count = 0

    def seal(s, reason):
        nonlocal count
        path = root/f"prefix-{count}"
        count += 1
        notes.update(frame=s.frame, through=s.through, reason=reason,
                     discarded=s.discarded, replaced=s.replaced)
        programs = [Path(__file__)]
        if "proposal" in state:
            programs.extend(Path(__file__).with_name(f"m51_{name}.py") for name in
                            ("agent", "collaborate", "search", "disagreement", "diagnostics", "safety"))
        sha = freeze(path, state["worlds"], s.history, notes, programs=programs)
        receipt = dict(path=path.name, sha256=sha, frame=s.frame, through=s.through)
        if publish is not None and not s.disconnected:
            publish(receipt)
        return receipt

    result = explore(session, budgets, lambda s: decide(s, state), seal)
    result.update(frame=session.frame, notes=notes)
    write(root/"result.json", result)
    if not reveal:
        return result
    if result["reason"] != "disconnect":
        try:
            result["task"] = client.call("end_exploration", snapshot_sha256=result["final"]["sha256"])
        except (BrokenPipeError, EOFError):
            result["task"] = None
    write(root/"result.json", result)
    return result


def verify(root):
    from m51_freeze import load
    result = json.loads((root/"result.json").read_text())
    external = json.loads((root/"receipts.json").read_text())
    if any(result[key] != external[key] for key in ("snapshots", "final")):
        raise ValueError("external freeze receipts mismatch")
    budgets = json.loads((root/"budgets.json").read_text())
    if set(result["snapshots"]) != set(map(str, budgets)):
        raise ValueError("incomplete budgets")
    latest = str(max(budgets))
    if result["snapshots"][latest] != result["final"]:
        raise ValueError("final snapshot mismatch")
    seen = set()
    for budget, receipt in result["snapshots"].items():
        if max(receipt["through"], receipt["frame"]) > int(budget):
            raise ValueError("future prefix")
        bundle = load(root/receipt["path"], receipt["sha256"])
        if any(receipt[key] != bundle.notes[key] for key in ("frame", "through")):
            raise ValueError("receipt does not match frozen clock")
        for event in bundle.history:
            reply = event["reply"]
            if max(reply.get("frame", 0), reply.get("through", 0)) > int(budget):
                raise ValueError("future observation")
            for channel in ("top", "wrist", "encoder"):
                if channel in reply:
                    stamp = reply[channel]["time_s"]
                    if not 0 <= stamp <= reply["frame"]/1000 + 1e-9:
                        raise ValueError(f"invalid or future {channel} observation")
        if receipt["path"] in seen:
            continue
        seen.add(receipt["path"])
        for i in range(len(bundle)):
            world = bundle.world(i)
            try:
                world.system0.tick(lambda *_: None)
                print(receipt["path"], receipt["frame"], i, world.system0.frame)
            finally:
                world.close()


def costs(events):
    motion = 0
    for event in events:
        if event.get("event") == "tick":
            motion += any(event["velocity_cmd_rad_s"])
        if event.get("event") == "end_exploration":
            return dict(reason=event["reason"], frame=event["frame"], motion_ticks=motion,
                        contact_ticks=event["contact_ticks"],
                        noncontact_ticks=event["frame"]-event["contact_ticks"])
    raise ValueError("missing terminal audit")


def terminal(session, state):
    from m51_collaborate import digest, comparable
    examples = Path(__file__).resolve().parent/"m51_examples/collaborate"
    hypothesis = json.loads((examples/"hypothesis.json").read_text())

    def review(prompt):
        if not prompt["frame"]:
            if digest(comparable(prompt)) != os.environ["M51_REVIEW_SHA256"]:
                raise ValueError("reviewed scene or shortlist mismatch")
            return json.loads((examples/"decision.json").read_text())
        print(json.dumps(dict(op="review", prompt=prompt)), flush=True)
        try:
            decision = json.loads(input())
            if not isinstance(decision, dict) or not decision.get("action"):
                return dict(action="reject", reason="missing action")
            return decision
        except json.JSONDecodeError:
            return dict(action="reject", reason="invalid JSON")
        except EOFError:
            return dict(action="stop", reason="reviewer exited")

    return collaborate(session, state, hypothesis, review)


def isolate():
    """Trusted bootstrap. Initialize native graphics before locking down method imports."""
    import ctypes
    import socket
    import mujoco
    import numpy
    import shapely

    work = Path.cwd()
    source = Path(__file__).resolve().parent
    # Native context creation needs WindowServer. Keep one context alive for previews.
    context = mujoco.GLContext(640, 480)
    context.make_current()
    model = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='0.1'/></worldbody></mujoco>")
    with mujoco.Renderer(model) as renderer:
        renderer.update_scene(mujoco.MjData(model))
        renderer.render()
        renderer.enable_depth_rendering()
        renderer.render()
    modules = ("m51_loop m51_agent m51_dev m4_sandbox m51_collaborate m51_search "
               "m51_disagreement m51_diagnostics m51_safety m51_attributes m51_params "
               "m51_fusion m51_freeze m51_scene m51_table m32 m4_world panda protocol "
               "target_client m22_sensors m22_server m23_trajectory m5_control m21_server")
    files = [source/(name+".py") for name in modules.split()]
    files.extend(source/"m51_examples/collaborate"/name for name in
                 ("decision.json", "hypothesis.json"))
    files.append(Path(os.environ["M4_PANDA"]))
    runtime = [Path(os.__file__).resolve().parent, Path("/System/Library"), Path("/usr/lib")]
    runtime.append(Path(os.environ["M4_PANDA"]).parent/"mesh")
    runtime.extend(Path(m.__file__).resolve().parent for m in (numpy, mujoco, shapely))
    profile = ['(version 1)', '(deny default)', '(allow sysctl-read)',
               f'(allow file-read* file-write* (subpath {json.dumps(str(work))}))',
               f'(allow file-read-metadata (literal {json.dumps(str(source))}))']
    for kind, paths in (("literal", files), ("subpath", runtime)):
        for path in paths:
            profile.append(f'(allow file-read* ({kind} {json.dumps(str(path.resolve()))}))')
    lib = ctypes.CDLL("/usr/lib/libsandbox.dylib")
    err = ctypes.c_char_p()
    if lib.sandbox_init("\n".join(profile).encode(), 0, ctypes.byref(err)):
        raise RuntimeError("sandbox unavailable")
    denied = []
    for name in ("station.audit", "budgets.json", "network", "parent"):
        try:
            if name == "network":
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
            elif name == "parent":
                os.kill(os.getppid(), 0)
            else:
                (work.parent/name).read_bytes()
        except PermissionError:
            denied.append(name)
        else:
            raise RuntimeError("isolation failed: "+name)
    print(json.dumps(dict(isolation=denied)), flush=True)
    return context


def worker(mode, budgets):
    context = isolate()
    from target_client import TargetClient
    client = TargetClient(sys.stdin, sys.stdout)
    run(client, Path.cwd(), budgets, {"smoke": smoke, "terminal": terminal}[mode], reveal=False,
        publish=lambda receipt: client.call("prefix", receipt=receipt))
    context.free()


def evaluate(root, budgets, mode, station):
    from target_client import TargetClient
    work = root/"public"
    work.mkdir()
    env = {k: os.environ[k] for k in ("M4_PANDA", "PYTHONPATH", "M51_REVIEW_SHA256")
           if k in os.environ}
    env.update(HOME=str(work), TMPDIR=str(work))
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "_worker", mode,
               *map(str, budgets)]
    client = TargetClient(station.stdout, station.stdin)
    online = {}
    frame = through = 0
    with subprocess.Popen(command, cwd=work, env=env, stdin=-1, stdout=-1, text=True) as proc:
        try:
            proof = json.loads(proc.stdout.readline())
            write(root/"isolation.json", proof["isolation"])
            for line in proc.stdout:
                request = json.loads(line)
                op = request.get("op")
                if op == "prefix":
                    register_prefix(online, budgets, request["receipt"], frame, through)
                    answer = "{}"
                elif op == "review":
                    print(json.dumps(request["prompt"]), flush=True)
                    answer = sys.stdin.readline() or '{"action":"stop","reason":"reviewer exited"}'
                elif op in ("capabilities", "trajectory", "sense"):
                    try:
                        reply = client.call(**request)
                        frame = reply.get("frame", frame)
                        if op == "trajectory" and reply.get("ok"):
                            through = reply["through"]
                        answer = json.dumps(reply)
                    except EOFError:
                        proc.stdin.close()
                        break
                else:
                    raise ValueError("invalid exploration request")
                print(answer.rstrip("\n"), file=proc.stdin, flush=True)
        finally:
            proc.stdin.close()
            proc.stdout.close()
    if proc.returncode:
        raise RuntimeError("method failed")
    result = bind(root, online)
    for path in work.iterdir():
        if path.name == "result.json" or path.name.startswith("prefix-"):
            path.rename(root/path.name)
    if result["reason"] != "disconnect":
        try:
            result["task"] = client.call("end_exploration", snapshot_sha256=result["final"]["sha256"])
        except (BrokenPipeError, EOFError):
            result["task"] = None
        write(root/"result.json", result)
    return result


def register_prefix(index, budgets, receipt, frame, through):
    """Assign each publication by the evaluator's observed station clock."""
    if (receipt["frame"], receipt["through"]) != (frame, through):
        raise ValueError("online clock mismatch")
    for limit in budgets:
        if max(frame, through) <= limit:
            index[str(limit)] = receipt


def bind(root, online):
    from m4_world import digest as checksum
    work = root/"public"
    if any(p.is_symlink() for p in work.rglob("*")):
        raise ValueError("unexpected symlink")
    result = json.loads((work/"result.json").read_text())
    budgets = json.loads((root/"budgets.json").read_text())
    if set(result["snapshots"]) != set(map(str, budgets)):
        raise ValueError("incomplete budgets")
    if result["snapshots"] != online:
        raise ValueError("online receipts mismatch")
    final = online[str(max(budgets))]
    if final != result["final"]:
        raise ValueError("missing final freeze")
    for receipt in result["snapshots"].values():
        path = receipt["path"]
        if not path.startswith("prefix-") or not path[7:].isdigit():
            raise ValueError("invalid prefix")
        if checksum(work/path/"freeze.json") != receipt["sha256"]:
            raise ValueError("freeze digest mismatch")
    write(root/"receipts.json", dict(snapshots=result["snapshots"], final=final))
    return result


def check(directory, budgets, mode):
    root = Path(directory).resolve()
    if not budgets or len(set(budgets)) != len(budgets) or min(budgets) < 0 or max(budgets) <= 0:
        raise ValueError("use nonnegative frame budgets with a positive maximum")
    root.mkdir()
    write(root/"budgets.json", budgets)
    script = Path(__file__).resolve()
    command = [sys.executable, "-B", str(script.with_name("m5_station.py")),
               "--version", "m5.1", "--profile", "B", "--split", "dev", "--seed", "24",
               "--panda", os.environ["M4_PANDA"], "--audit", "station.audit",
               "--budget-s", str(max(budgets)/1000)]
    with (root/"station.log").open("x") as log, subprocess.Popen(
            command, cwd=root, stdin=-1, stdout=-1, text=True, stderr=log) as proc:
        try:
            result = evaluate(root, budgets, mode, proc)
        finally:
            proc.stdin.close()
            proc.stdout.read()
    if proc.returncode:
        raise RuntimeError("station failed")
    with (root/"station.audit").open() as audit:
        events = (json.loads(line).get("lifecycle", {}) for line in audit)
        cost = costs(events)
    write(root/"cost.json", cost)
    if cost["reason"] in ("timeout", "drop", "stopped"):
        if (result.get("task") or {}).get("phase") != "development":
            raise ValueError("missing task reveal")
    print(cost)
    subprocess.run([sys.executable, "-B", str(script), "verify", str(root)], check=True)
    return result


if __name__ == "__main__":
    mode, directory, *frames = sys.argv[1:]
    if mode == "_worker":
        worker(directory, list(map(int, frames)))
    elif mode == "verify":
        verify(Path(directory))
    else:
        check(directory, list(map(int, frames)), mode)
