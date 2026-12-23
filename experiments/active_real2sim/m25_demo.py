"""Mac launcher. The target and sandbox always use separate SSH processes."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import subprocess
import tempfile

from m25 import Session
from m25_operator import MODEL, operate
from m25_sandbox import IMAGE, SSH, Sandbox
from vip_host import Journal

PROGRAM = """import json
q = list(frame['encoder']['joint_rad'])
q[0] += DELTA
print(json.dumps(dict(op='trajectory', level='L0', waypoints=[dict(steps=100,target=q)])))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["example", "probe", "demo", "operator", "reconstruct", "trial", "single"])
    parser.add_argument("--acceptance",action="store_true")
    parser.add_argument("--joint",action="store_true")
    parser.add_argument("--refine-steps",type=int,choices=range(1,9))
    parser.add_argument("--compact",action="store_true")
    parser.add_argument("--private")
    parser.add_argument("--evaluation")
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--station", help="trusted radar shell command running station.py")
    args = parser.parse_args()
    if args.joint and not args.refine_steps:
        parser.error("--joint requires --refine-steps")
    if (args.refine_steps or args.compact) and args.mode not in ("trial","single"):
        parser.error("refinement and compact geometry require a trial")
    codes = [PROGRAM.replace("DELTA", d) for d in (".005", "-.005")]
    if args.mode == "example":
        print(*codes, sep="\n")
        return
    if not (args.private and args.evaluation and args.trace and (args.station or args.mode == "probe")):
        parser.error("supply both radar fixture paths, fresh trace and station command for a run")
    sandbox = Sandbox(args.private, args.evaluation)
    with args.trace.open("x") as f, ExitStack() as stack:
        record = Journal(f).write
        def launch(argv, **kwargs):
            proc = stack.enter_context(subprocess.Popen(argv, stdin=-1, stdout=-1, text=True, **kwargs))
            stack.callback(proc.kill)
            return proc
        try:
            verified = sandbox.probe()
            record("preflight", dict(image=IMAGE, passed=verified, mode=args.mode, model=MODEL))
            if not verified:
                raise RuntimeError("sandbox preflight failed")
            if args.mode == "probe":
                return
            if args.mode in ("trial","single"):
                from m36 import Trial, provenance
                versions = provenance(args.station)
                refinement = None
                if args.refine_steps:
                    refinement = dict(steps=args.refine_steps, solver="impulse",renderer="soft")
                    if args.joint:
                        refinement["joint"] = True
                    versions["refinement"] = refinement
                if args.compact:
                    versions["compact"] = True
                record("versions", versions)
            station = launch(SSH + [args.station])
            session = Session(lambda: verified, sandbox.run, station.stdout, station.stdin, record)
            if args.mode in ("operator", "reconstruct", "trial", "single"):
                cwd = stack.enter_context(tempfile.TemporaryDirectory())
                host = launch(["codex","--no-daemon","app-server","--listen","stdio://"], cwd=cwd)
                reconstruction = None
                if args.mode in ("reconstruct","trial","single"):
                    from m31_operator import Reconstruction
                    models = args.trace.with_suffix(".models")
                    models.mkdir()
                    reconstruction = Reconstruction(models)
                trial = None
                if args.mode in ("trial","single"):
                    trial = Trial(session, versions=versions, single=args.mode=="single", refinement=refinement)
                integrated = None
                if args.acceptance:
                    from acceptance import Run
                    if args.mode!="trial":
                        raise ValueError("acceptance requires trial")
                    integrated = Run(trial,models)
                operate(host, session, reconstruction=reconstruction, trial=trial, acceptance=integrated)
                if integrated and integrated.n!=2:
                    raise RuntimeError("incomplete deployment pair")
                if trial is not None:
                    import json
                    frozen = trial.freeze()
                    with args.trace.with_suffix(".frozen").open("x") as out:
                        json.dump(frozen, out, allow_nan=False)
                    if not integrated:
                        record("frozen", frozen["sha256"])
            else:
                for code in codes:
                    session.step(code)
                session.call({"op":"sense"})
            record("complete", args.mode)
        except Exception as exc:
            record("failure", dict(kind=type(exc).__name__, detail=str(exc)[:500]))
            raise


if __name__ == "__main__":
    main()
