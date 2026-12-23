"""Frozen M4 packages. Trusted runner, not a sandbox for untrusted code."""
import argparse
import hashlib
import json
import math
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
from importlib.metadata import version
from pathlib import Path, PurePosixPath

from m21_server import unique_fields

BOOT = "import runpy,sys; sys.path.insert(0,'./'); runpy.run_path('policy.py', run_name='__main__')"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(root):
    cfg = json.loads((root / "policy.json").read_bytes(), object_pairs_hook=unique_fields)
    if set(cfg) != {"entry", "dependencies", "permissions", "feedback", "agent"}:
        raise ValueError("invalid policy fields")
    if cfg["entry"] != "policy.py" or not (root / cfg["entry"]).is_file():
        raise ValueError("missing entry")
    if cfg["feedback"] not in ("closed_loop", "online_estimation"):
        raise ValueError("invalid feedback mode")
    levels = cfg["permissions"]
    if not isinstance(levels, list) or not all(k in ("L0", "L1") for k in levels):
        raise ValueError("invalid control permissions")
    if not isinstance(cfg["dependencies"], dict):
        raise ValueError("dependencies must map package names to exact versions")
    for package, pin in cfg["dependencies"].items():
        if version(package) != pin:
            raise ValueError(f"{package} version mismatch")
    agent = cfg["agent"]
    if agent is not None:
        if set(agent) != {"model", "prompt", "context", "tools"}:
            raise ValueError("missing agent binding")
        if not all(isinstance(agent[k], str) and agent[k].strip() for k in agent):
            raise ValueError("empty agent binding")
    return cfg


def freeze(source, archive):
    if archive.resolve().is_relative_to(source.resolve()):
        raise ValueError("archive must be outside source")
    files = sorted(source.rglob("*"))
    if source.is_symlink() or any(p.is_symlink() or not (p.is_dir() or p.is_file()) for p in files):
        raise ValueError("only regular files and directories allowed")
    manifest(source)
    with zipfile.ZipFile(archive, "x") as out:
        for path in files:
            if path.is_file():
                member = zipfile.ZipInfo(path.relative_to(source).as_posix())
                with path.open("rb") as src, out.open(member, "w", force_zip64=True) as dst:
                    shutil.copyfileobj(src, dst)
    return digest(archive)


def unpack(archive, expected, root):
    # Check and extract the same private copy. Never import policy code in this process.
    with tempfile.TemporaryFile() as copy, archive.open("rb") as src:
        shutil.copyfileobj(src, copy)
        copy.seek(0)
        if hashlib.file_digest(copy, "sha256").hexdigest() != expected:
            raise ValueError("policy digest mismatch")
        with zipfile.ZipFile(copy) as z:
            for info in z.infolist():
                name = PurePosixPath(info.filename)
                if name.is_absolute() or ".." in name.parts or info.is_dir():
                    raise ValueError("unsafe archive member")
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as inp, path.open("xb") as out:
                    shutil.copyfileobj(inp, out)
    cfg = manifest(root)
    def asset(name):
        path = root / name
        return digest(path) if path.is_file() else "none"
    return cfg, dict(policy=expected, weights=asset("weights"), world=asset("world"),
                     tools="m4-jsonl-v1", permissions=json.dumps(cfg["permissions"]),
                     feedback=cfg["feedback"])


def exchange(proc, packet, deadline):
    payload = memoryview((json.dumps(packet, allow_nan=False)+"\n").encode())
    data = bytearray()
    while True:
        wait = deadline - time.monotonic()
        if wait <= 0:
            raise TimeoutError("policy deadline")
        readable, writable, _ = select.select([proc.stdout], [proc.stdin] if payload else [], [], wait)
        if writable:
            payload = payload[os.write(proc.stdin.fileno(), payload):]
        if readable:
            chunk = os.read(proc.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError("policy exited")
            data.extend(chunk)
            if len(data) > 1024*1024:
                raise ValueError("policy output too large")
            if b"\n" in data:
                if payload or not data.endswith(b"\n") or data.count(b"\n") != 1:
                    raise ValueError("expected one reply per observation")
                return json.loads(data, object_pairs_hook=unique_fields)


def deploy(client, archive, sha256, task, *, timeout_s=30., record=None, retry=None, isolated=False):
    """Run one attempt on an already revealed client session. No implicit retries."""
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("invalid wall limit")
    with tempfile.TemporaryDirectory() as work:
        cfg, binding = unpack(archive, sha256, Path(work))
        argv = [sys.executable, "-IBu", "-c", BOOT]
        if isolated:
            from m4_sandbox import command
            argv = command(BOOT)
            binding["tools"] = "m4-mac-stdlib-v1"
        if retry is not None:
            binding["retry"] = retry
        start = client.call("deploy", **binding)
        if start.get("phase") != "deployment":
            raise RuntimeError("deployment rejected")
        deadline = time.monotonic() + timeout_s
        try:
            proc = subprocess.Popen(argv, cwd=work, stderr=-3 if isolated else None,
                                    stdin=-1, stdout=-1, start_new_session=True,
                                    env={"HOME": work, "PATH": os.defpath, "TMPDIR": work})
            with proc:
                try:
                    os.set_blocking(proc.stdin.fileno(), False)
                    result = client.call("sense")
                    while "phase" not in result:
                        if "error" in result:
                            raise RuntimeError("station rejected command or attempt expired")
                        before = time.monotonic()
                        action = exchange(proc, dict(task=task, observation=result), deadline)
                        if not isinstance(action, dict):
                            raise ValueError("expected an action object")
                        op = action.get("op")
                        if op not in ("sense", "end_attempt", "trajectory"):
                            raise ValueError("prohibited operation")
                        if op == "trajectory" and action.get("level") not in cfg["permissions"]:
                            raise ValueError("prohibited control level")
                        if time.monotonic() >= deadline:
                            raise TimeoutError("late action")
                        diagnostics = action.pop("diagnostics", None)
                        if record:
                            row = dict(attempt=start["attempt"], action=action,
                                       decision_s=time.monotonic()-before)
                            if diagnostics is not None:
                                row["diagnostics"] = diagnostics
                            record(row)
                        result = client.call(**action)
                    return result
                finally:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        except Exception:
            client.call("end_attempt", reason="aborted")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Freeze policy directory")
    parser.add_argument("source", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(freeze(args.source, args.archive))
