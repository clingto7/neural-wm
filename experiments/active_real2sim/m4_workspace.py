"""Public dynamic tools for an isolated M4 developer. Audit stays with the broker."""
import json
from pathlib import Path
import shutil
import sys
import subprocess
import tempfile

from m4_package import deploy, digest, freeze, unique_fields
from m4_sandbox import BOOT, execute, probe
from hashlib import sha256
from m25_operator import images


class LoggedClient:
    def __init__(self, client, record):
        self.client, self.record = client, record

    def call(self, op, **args):
        self.record("request", dict(op=op, **args))
        result = self.client.call(op, **args)
        self.record("reply", result)
        return result


class Workspace:
    cases = 2
    retries = 0
    instructions = """Control an unknown tabletop through public tools only. No delegation.
Use view for RGB before reveal. run accepts Python source (standard library only),
cwd persists but variables reset. Read json.load(sys.stdin) to get the public frame before
reveal. Explore with move (JSON string L0 or L1 trajectory request; L0 target 7 joint radians,
L1 target 3 workstation metres, steps 1 ms). All TCP positions must be inside
[-.30,.30] x [-.30,.30] x [.024,.45] m, including the IK interpolants. Leave margin.
Budget: 16 seconds of exploration motion including settling, then 16 wall seconds per
deployment including startup and inference. Invalid commands abort the attempt.
Save your estimate to world and call reveal.
After reveal run receives the public brief, original world remains editable here.
Create package/policy.py and package/policy.json, edit and test freely. Example policy.json:
{"entry":"policy.py","dependencies":{},"permissions":["L0"],"feedback":"closed_loop","agent":null}
Each stdin JSON line for policy.py has task and observation (first sense then last reply).
Output one JSON line per input with op sense, trajectory (level and waypoints),
or end_attempt with reason stopped. Test, inspect errors, revise. Call publish once to freeze
and deploy the same policy twice. No access to scores. Report limitations. At most 20 calls."""

    def __init__(self, client, out, record, private, evaluation):
        self.client, self.out, self.record = LoggedClient(client, record), out, record
        self.task = None
        self.finished = False
        probe(private, evaluation)
        self.temp = tempfile.TemporaryDirectory()
        self.work = Path(self.temp.name)
        (self.work/"package").mkdir()
        self.record("isolation", dict(profile="m4-mac-stdlib-v1", python=sys.version,
                                     bootstrap=sha256(BOOT.encode()).hexdigest(), passed=True))

    def close(self):
        self.temp.cleanup()

    def tools(self):
        result = []
        for name, field in (("view",None), ("run","code"), ("move","request"),
                            ("reveal",None), ("publish",None)):
            props = {field:dict(type="string", maxLength=16384)} if field else {}
            result.append(dict(type="function", name=name, description=name,
                               inputSchema=dict(type="object", properties=props,
                                                required=list(props), additionalProperties=False)))
        return result

    def export(self):
        root = self.work/"package"
        # Do not let a user-controlled file name or dependency trigger a broker-side read.
        if root.is_symlink() or not root.is_dir():
            raise ValueError("invalid package root")
        total = 0
        for count, path in enumerate(root.rglob("*"), 1):
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise ValueError("invalid package member")
            total += path.stat().st_size
            if count > 128 or total > 16 << 20:
                raise ValueError("package limit")
        cfg = json.loads((root/"policy.json").read_bytes(), object_pairs_hook=unique_fields)
        if cfg["dependencies"] != {}:
            raise ValueError("only standard library packages supported")
        archive = self.out/"policy.zip"
        tag = freeze(root, archive)
        self.record("policy", dict(sha256=tag, config=cfg))
        attempts = []
        for i in range(self.cases*(1+self.retries)):
            try:
                result = deploy(self.client, archive, tag, self.task, isolated=True,
                                retry=None if i<self.cases else i%self.cases,
                                record=lambda data: self.record("action", data))
            except RuntimeError as error:
                # A late action can arrive after the station has already timed out.
                # Preserve the failure; the station alone can authorize the next case.
                if str(error) != "station rejected command or attempt expired":
                    raise
                result = dict(error="command rejected or expired")
                self.record("failed_attempt", dict(case=len(attempts), **result))
            attempts.append(result)
            if result.get("phase") == "terminated":
                break
        self.finished = True
        return dict(policy=tag, attempts=attempts)

    def invoke(self, tool, args):
        if self.finished or not any(t["name"] == tool and
                set(args) == set(t["inputSchema"]["required"]) for t in self.tools()):
            raise ValueError("unavailable tool")
        if tool == "run":
            reply = execute(self.work, args["code"], self.task or self.client.call("sense"))
            self.record("run", dict(code=args["code"], result=reply))
            return reply
        if self.task is None:
            if tool == "move":
                action = json.loads(args["request"], object_pairs_hook=unique_fields)
                if action.get("op") != "trajectory":
                    raise ValueError("only trajectory allowed")
                result = self.client.call(**action)
                self.record("motion", dict(request=action, reply=result))
                return {k:v for k,v in result.items() if k != "samples"}
            if tool == "reveal":
                world = self.work/"world"
                if world.is_symlink() or not world.is_file():
                    raise ValueError("missing regular world file")
                snapshot = self.out/"snapshot"
                shutil.copyfile(world, snapshot)
                self.task = self.client.call("end_exploration", snapshot_sha256=digest(snapshot))
                if self.task.get("phase") != "development":
                    raise RuntimeError("reveal rejected")
                self.record("brief", self.task)
                return self.task
        elif tool == "publish":
            return self.export()
        raise ValueError("wrong phase")

    def handle(self, tool, args):
        if (tool == "view" and not args and self.task is None
                and any(t["name"] == tool for t in self.tools())):
            return images(self.client.call("sense"))
        try:
            result = self.invoke(tool, args)
        except (ValueError, KeyError, FileNotFoundError, subprocess.TimeoutExpired) as error:
            result = dict(error=type(error).__name__)
        return [dict(type="inputText", text=json.dumps(result, allow_nan=False))]
