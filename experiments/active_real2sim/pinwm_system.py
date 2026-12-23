"""PIN-inspired one-session method. Only the public JSONL client crosses the boundary."""
import json
import os
from pathlib import Path
import subprocess

from m4_package import deploy, digest
from pinwm_probe import record
from pinwm_transfer import package


def method(client, panda, out, python, cases, retries):
    """Use the workstation's L1 API. No Panda file or private evaluator data is required."""
    if cases < 2 or retries < 0:
        raise ValueError("invalid cases or retries")
    out = Path(out).resolve()
    # Do not dereference a venv Python symlink. Python finds the venv via its directory.
    interpreter = Path(python).expanduser().absolute()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
               MPLCONFIGDIR=str(out/"mpl"))
    source = Path(__file__).resolve().parent

    def execute(script, *args):
        with (out/(script+".log")).open("x") as log:
            subprocess.run([interpreter, "-B", source/script, *args], env=env, check=True,
                           cwd=out, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)

    record(client, out)
    snapshot = out/"frozen.json"
    execute("pinwm_identify.py", out/"public.jsonl", snapshot)
    tag = digest(snapshot)
    task = client.call("end_exploration", snapshot_sha256=tag)
    if task.get("phase") != "development" or task.get("task") not in ("pose", "region"):
        raise RuntimeError("expected task reveal")
    (out/"brief.json").write_text(json.dumps(task))
    execute("pinwm_train.py", snapshot, out/"trained")
    if digest(out/"trained/world") != tag or digest(snapshot) != tag:
        raise ValueError("frozen world changed")
    policy, _ = package(out/"trained", out/"build")
    archive = out/"package.zip"
    (out/"build/actor.zip").rename(archive)
    (out/"digest").write_text(policy+"\n")
    with (out/"actions").open("x") as actions:
        for i in range(cases*(1+retries)):
            try:
                reply = deploy(client, archive, policy, task, retry=i%cases if i>=cases else None,
                               record=lambda r: print(json.dumps(r),file=actions,flush=True))
            except RuntimeError as error:
                if str(error) != "station rejected command or attempt expired":
                    raise
                print(json.dumps(dict(index=i,error=str(error))),file=actions,flush=True)
                continue
            if reply.get("phase") == "terminated":
                break
            if reply.get("phase") != "rework":
                raise RuntimeError("unexpected deployment response")
