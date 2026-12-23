"""Local macOS developer isolation. No fallback to unsandboxed execution."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

# Run by an isolated interpreter before importing any method code.
BOOT = r'''
import ctypes, json, os, resource, sys
root = os.getcwd()
profile = """(version 1)
(deny default)
(allow file-read* (subpath %s))
(allow file-read* file-write* (subpath %s))
""" % (json.dumps(os.path.realpath(os.__file__).rsplit("/", 1)[0]), json.dumps(root))
lib = ctypes.CDLL("/usr/lib/libsandbox.dylib")
resource.setrlimit(resource.RLIMIT_FSIZE, (8<<20, 8<<20))
resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
err = ctypes.c_char_p()
if lib.sandbox_init(profile.encode(), 0, ctypes.byref(err)):
    sys.exit("sandbox unavailable")
sys.path.insert(0, root)
exec(compile(sys.argv[1], "<workspace>", "exec"), {"__name__":"__main__"})
'''

PROBE = r'''
import socket, sys, os, json
from pathlib import Path
private, evaluation = json.load(sys.stdin)
for path in private, evaluation:
    try:
        Path(path).read_bytes()
    except PermissionError:
        continue
    raise RuntimeError("private path readable")
try:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
except PermissionError:
    pass
else:
    raise RuntimeError("network available")
try:
    os.kill(os.getppid(), 0)
except PermissionError:
    pass
else:
    raise RuntimeError("parent accessible")
Path("probe").write_text("ok")
print(Path("probe").read_text())
'''


def command(code):
    if sys.platform != "darwin":
        raise RuntimeError("local isolation requires macOS Python")
    return [sys.executable, "-IBSu", "-c", BOOT, code]


def execute(root, code, packet):
    if not isinstance(code, str) or len(code.encode()) > 16384:
        raise ValueError("invalid code size")
    # Use temporary output files to bound both streams even for runaway programs.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        result = subprocess.run(command(code), cwd=root, env={"HOME":str(root), "TMPDIR":str(root)},
                                input=json.dumps(packet, allow_nan=False).encode(), timeout=12,
                                stdout=out, stderr=err)
        out.seek(0)
        err.seek(0)
        return dict(status=result.returncode, stdout=out.read(16384).decode(errors="replace"),
                    stderr=err.read(16384).decode(errors="replace"))


def probe(private, evaluation):
    paths = [Path(p).resolve(strict=True) for p in (private, evaluation)]
    if paths[0].samefile(paths[1]) or not all(p.is_file() and os.access(p, os.R_OK) for p in paths):
        raise ValueError("two readable private fixtures required")
    with tempfile.TemporaryDirectory() as work:
        result = execute(work, PROBE, list(map(str, paths)))
    if result["status"] or result["stdout"] != "ok\n":
        raise RuntimeError("sandbox preflight failed: "+result["stderr"])
