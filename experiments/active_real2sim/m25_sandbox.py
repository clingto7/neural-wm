"""Fixed SSH destination and Docker profile. Program and snapshot travel on stdin."""
import json
import os
import selectors
import shlex
import subprocess
import tempfile
import time

IMAGE = "python@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2"
SSH = ["ssh", "-T", "-a", "-x", "-oBatchMode=yes", "-oClearAllForwardings=yes",
       "-oConnectTimeout=8", "radar"]

# Runs before any supplied source, in each fresh container including preflight.
BOOT = """
import json, os, socket, sys
from pathlib import Path
p = json.load(sys.stdin)
assert all(not os.path.lexists(path) for path in p["private"])
assert not Path('/var/run/docker.sock').exists()
assert {n for i,n in socket.if_nameindex()} == {'lo'}
assert Path('/proc/1/comm').read_text().strip() == 'timeout'
assert {x.name for x in Path('/proc').iterdir() if x.name.isdigit()} == {'1', str(os.getpid())}
status = Path('/proc/self/status').read_text().splitlines()
assert int(next(x.split()[1] for x in status if x.startswith('CapEff:')),16) == 0
assert 'NoNewPrivs:\\t1' in status and 'Seccomp:\\t2' in status
assert os.getuid() == 65534 and os.statvfs('/').f_flag & os.ST_RDONLY
if p["code"] is None:
    print("isolated")
else:
    exec(compile(p["code"], "<operator>", "exec"), {"frame":p["frame"], "__name__":"__main__"})
"""


class Sandbox:
    def __init__(self, private, evaluation):
        self.paths = [private, evaluation]
        if private == evaluation or not all(p.startswith("/") for p in self.paths):
            raise ValueError("two distinct absolute radar fixture paths required")

    def probe(self):
        for path in self.paths:
            subprocess.run(SSH + [shlex.join(["test", "-f", path])], check=True,
                           stdin=subprocess.DEVNULL, timeout=12)
        return self.run(None, {}).strip() == "isolated"

    def run(self, code, frame):
        cmd = ["docker", "run", "--rm", "-i", "--pull=never", "--network=none",
               "--ipc=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
               "--user=65534:65534", "--pids-limit=12", "--memory=96m", "--memory-swap=96m",
               "--cpus=0.5", "--ulimit=nofile=64:64", "--log-driver=none",
               "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=8m", "--workdir=/tmp",
               IMAGE, "timeout", "-k", "1", "8", "python", "-IB", "-c", BOOT]
        with tempfile.TemporaryFile() as packet:
            packet.write(json.dumps(dict(code=code, frame=frame, private=self.paths if code is None else [])).encode())
            packet.seek(0)
            with subprocess.Popen(SSH + [shlex.join(cmd)], stdin=packet, stdout=-1,
                                  stderr=subprocess.DEVNULL) as proc, selectors.DefaultSelector() as sel:
                try:
                    sel.register(proc.stdout, selectors.EVENT_READ)
                    deadline = time.monotonic() + 25
                    output = bytearray()
                    while sel.select(max(0, deadline - time.monotonic())):
                        chunk = os.read(proc.stdout.fileno(), 8192)
                        if not chunk:
                            if proc.wait(timeout=2):
                                raise RuntimeError("sandbox process failed")
                            return output.decode()
                        output.extend(chunk)
                        if len(output) > 16384 or time.monotonic() >= deadline:
                            raise ValueError("sandbox output or time limit")
                    raise TimeoutError("sandbox deadline")
                finally:
                    if proc.poll() is None:
                        proc.kill()
