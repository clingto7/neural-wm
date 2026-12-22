"""Mac-side M26 launcher. The supplied radar command owns a fresh M24 stream."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

from m26 import trial
from m25_sandbox import IMAGE, SSH, Sandbox
from vip_host import Journal, MODEL


@contextmanager
def process(argv, **kwargs):
    with subprocess.Popen(argv, stdin=-1, stdout=-1, text=True, **kwargs) as proc:
        try:
            yield proc
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            if proc.returncode:
                raise RuntimeError(f"{argv[0]} exited {proc.returncode}")


class Operator:
    image = IMAGE

    def __init__(self, sandbox):
        self.run = sandbox.run
        self.exploration = ""

    def choose(self, frame, role, record):
        import m25_operator
        submissions = []

        class Editor:
            def call(self, request):
                if request != {"op": "sense"}:
                    raise ValueError("view only")
                return frame

            def step(self, code):
                if not isinstance(code, str) or not 0 < len(code.encode()) <= 16384:
                    raise ValueError("invalid source")
                submissions.append(code)
                return dict(ok=True, note="Source received for host execution after this turn.")

        editor = Editor()
        editor.record = record
        prompt = (m25_operator.PROTOCOL + f"Your role is {role}. Use view to inspect this "
                  "snapshot. Submit one Python program via python_step, then finish the turn. "
                  "The host may replay your frozen program on successive public frames. "
                  "You have one action. No delegation. " + self.exploration)
        previous = m25_operator.TASK
        try:
            m25_operator.TASK = prompt
            with tempfile.TemporaryDirectory() as cwd, process(
                    ["codex", "--no-daemon", "app-server", "--listen", "stdio://"], cwd=cwd) as host:
                m25_operator.operate(host, editor)
        finally:
            m25_operator.TASK = previous
        if not submissions:
            raise RuntimeError("operator submitted no policy")
        if role == "exploration":
            self.exploration = "Your exploration source was:\n" + submissions[-1]
        return submissions[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["program", "operator", "captured"])
    parser.add_argument("--station", required=True, help="parent-supplied radar command")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="frozen UTF-8 program from a prior operator trace")
    parser.add_argument("--rounds", type=int, default=1, choices=range(1,9))
    parser.add_argument("--private")
    parser.add_argument("--evaluation")
    args = parser.parse_args()
    operator = None
    if bool(args.source) != (args.mode == "captured"):
        parser.error("--source is required only for captured mode")
    if args.mode != "program":
        if not (args.private and args.evaluation):
            parser.error("operator requires both sandbox probe paths")
        sandbox = Sandbox(args.private, args.evaluation)
        if not sandbox.probe():
            raise RuntimeError("sandbox preflight failed")
        operator = Operator(sandbox)
        if args.source:
            captured = args.source.read_bytes().decode("utf-8")
            operator.choose = lambda frame, role, record: captured
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    args.out.mkdir()
    artifacts = args.out / "artifacts"
    artifacts.mkdir()

    def save(raw):
        (artifacts / hashlib.sha256(raw).hexdigest()).write_bytes(raw)

    entries = []
    trace = args.out / "trace.jsonl"
    with trace.open("x") as f:
        record = Journal(f).write
        started = time.monotonic()
        try:
            record("start", dict(mode=args.mode, revision=revision,
                                 model=MODEL if args.mode == "operator" else None,
                                 image=IMAGE if operator else None))
            with process(SSH + [args.station]) as station:
                trial(station.stdout, station.stdin, record, save, entries, operator, rounds=args.rounds)
        except Exception as exc:
            record("failure", str(exc))
            raise
        finally:
            record("finish", dict(wall_s=time.monotonic() - started))
            data = dict(code_revision=revision, method=entries, mode=args.mode,
                        trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest())
            (args.out / "method.json").write_text(json.dumps(data))


if __name__ == "__main__":
    main()
