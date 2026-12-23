"""Maintainer regression: controlled revisions through the same five public tools."""
import argparse
import json
from pathlib import Path
import subprocess
import signal
import tempfile
from contextlib import ExitStack
import sys

from m4_package import digest
from m4_workspace import Workspace
from target_client import TargetClient
from vip_host import Journal


def controlled(space):
    def call(tool, **kw):
        result = json.loads(space.handle(tool, kw)[0]["text"])
        if "error" in result:
            raise RuntimeError(result)
        return result

    data = call("run", code="""import json,sys
frame=json.load(sys.stdin)
open('world','w').write(json.dumps({'observed':frame['encoder']}))
print(frame['encoder']['joint_rad'])""")
    q = json.loads(data["stdout"])
    call("move", request=json.dumps(dict(op="trajectory", level="L0",
                                         waypoints=[dict(steps=50, target=q)])))
    call("reveal")
    first = call("run", code="""open('world','w').write('edited')
open('package/policy.py','w').write('invalid syntax')
compile(open('package/policy.py').read(),'policy.py','exec')""")
    if first["status"] == 0:
        raise RuntimeError("expected broken revision")
    example = Path(__file__).parent/"m4_example"
    source = "\n".join(f"open('package/{file}','w').write({(example/file).read_text()!r})"
                      for file in ("policy.json","policy.py"))
    fixed = call("run", code=source+"\ncompile(open('package/policy.py').read(),'policy.py','exec')")
    if fixed["status"]:
        raise RuntimeError(fixed)
    return call("publish")


def operator(space):
    from m25_operator import operate
    from vip_host import MODEL
    space.record("operator", dict(model=MODEL, max_calls=20))
    with tempfile.TemporaryDirectory() as work:
        host = subprocess.Popen(["codex", "--no-daemon", "app-server", "--listen", "stdio://"],
                                cwd=work, stdin=-1, stdout=-1, text=True)
        try:
            operate(host, space, workspace=space)
            if not space.finished:
                raise RuntimeError("operator did not finish deployment")
        finally:
            host.kill()
            host.wait(timeout=5)
            host.stdin.close()
            host.stdout.close()


def shutdown(station):
    """Allow the server to flush session_end even on an operator protocol failure."""
    if station.poll() is not None:
        return
    try:
        try:
            station.stdin.close()
        except BrokenPipeError:
            pass
        station.wait(timeout=10)
    except subprocess.TimeoutExpired:
        station.kill()
        station.wait()


def run(out, panda, evaluation, independent=False, timeout=600, suite=None, task="pose", entry=4, reward=None, receipt=None):
    if reward and (suite or task != "pose"):
        raise ValueError("reward pilot uses development Pose only")
    out.mkdir()
    here = Path(__file__).resolve().parent
    args = [sys.executable, "-B", str(here/"m24_life_demo.py"), "serve", "--m4", "--realtime",
            "--panda", str(panda), "--profile", "B", "--seed", "24", "--cases", "2",
            "--budget-s", "16", "--audit", str(out/"audit")]
    args.extend(["--task", task])
    if suite is not None:
        from m4_suite import select
        tag = digest(suite)
        manifest, obj = select(suite, tag, entry, task)
        if (obj["group"] != "unseen" or manifest["cases"] != (3 if receipt else 2) or
                manifest["budget_s"] != 16 or not independent):
            raise ValueError("unexpected independent protocol")
        if receipt and (tag != receipt or manifest["k"] != 2):
            raise ValueError("formal fixture mismatch")
        args.extend(["--suite", str(suite.resolve()), "--entry", str(entry), "--digest", tag])
    def alarm(*_):
        raise TimeoutError("workspace trial deadline")

    if timeout <= 0:
        raise ValueError("positive timeout required")
    with ExitStack() as stack:
        trace = stack.enter_context((out/"trace").open("x"))
        record = Journal(trace).write
        station = stack.enter_context(subprocess.Popen(args, cwd=out, stdin=-1, stdout=-1, text=True))
        stack.callback(shutdown, station)
        previous = signal.signal(signal.SIGALRM, alarm)
        stack.callback(signal.signal, signal.SIGALRM, previous)
        signal.alarm(timeout)
        stack.callback(signal.alarm, 0)
        try:
            client = TargetClient(station.stdout, station.stdin)
            factory = Workspace
            if reward:
                from m4_reward import RewardWorkspace
                factory = RewardWorkspace
            space = factory(client, out, record, here/"m24_life_demo.py", evaluation)
            stack.callback(space.close)
            if suite is not None:
                if receipt:
                    space.cases,space.retries = 3,1
                    space.instructions = space.instructions.replace("same policy twice","same policy on three cases, then one retry each")
                space.instructions += """
Choose your own identification and policy method. Gather evidence about the effect of at least
one exploratory motion before reveal. Save observations and predictions as a reusable JSON
model in world. Keep the task unknown until reveal. Use your estimate in your policy.
The move argument request is a JSON string of the form
{"op":"trajectory","level":"L1","waypoints":[{"target":[x,y,z],"steps":n}]}.
Observe again using run after moving. Test your policy in process, subprocess is unavailable.
For deployment include each level you use in permissions. Output with flush=True."""
            if reward:
                space.prepare(reward)
                if not independent:
                    raise ValueError("--reward requires --operator")
            if independent:
                operator(space)
                record("complete", "operator")
            else:
                record("complete", controlled(space))
            station.stdin.close()
            if station.wait(timeout=10):
                raise RuntimeError("station failed")
        except Exception as exc:
            record("failure", dict(kind=type(exc).__name__, detail=str(exc)[:500]))
            raise
    print(digest(out/"audit"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--panda", required=True, type=Path)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--operator", action="store_true")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--fixture-sha")
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--entry", type=int, default=4)
    parser.add_argument("--task", choices=("pose","region"), default="pose")
    parser.add_argument("--reward", type=Path, help="directory with world and teacher")
    args = parser.parse_args()
    run(args.out.resolve(), args.panda.resolve(), args.evaluation, args.operator, args.timeout, args.pilot, args.task, args.entry, args.reward, args.fixture_sha)
