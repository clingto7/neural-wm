"""Fresh local Codex thread. Only the image and sandbox tools are registered."""
import base64
import json
import struct
import zlib

from vip_host import MODEL, check_start

PROTOCOL = """Explore the simulated Panda tabletop continuously. Use view for raw RGB.
Write Python 3.12 with python_step. Only the standard library is installed (no NumPy). The global frame is the current public
sensor dictionary (encoder.joint_rad, top/wrist RGB and depth_m packets).
Print exactly one JSON request: {"op":"sense"} or {"op":"trajectory","level":"L0",
"waypoints":[{"steps":100,"target":[seven measured joint angles]}]}. L1 uses
three absolute workstation XYZ metres. Each tick is 1 ms; maximum 1000 per call.
"""
TASK = PROTOCOL + """Add an optional note string to report computed measurements. Use at least two successive actions, inspect images and revise code in response.
Report observed times and failures. No delegation. At most 20 tool calls."""


def images(frame):
    result = []
    for cam in ("top", "wrist"):
        packet = frame[cam]["rgb"]
        h, w, c = packet["shape"]
        raw = base64.b64decode(packet["data"], validate=True)
        if c != 3 or packet["dtype"] != "|u1" or not 1 <= min(h,w) <= max(h,w) <= 1024 or len(raw) != h*w*3:
            raise ValueError("invalid RGB")
        def chunk(name, data):
            return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
        rows = b"".join(b"\0" + raw[i:i+w*3] for i in range(0,len(raw),w*3))
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB",w,h,8,2,0,0,0))
               + chunk(b"IDAT",zlib.compress(rows)) + chunk(b"IEND",b""))
        result += [dict(type="inputText", text=f"{cam} at {frame[cam]['time_s']} s"),
                   dict(type="inputImage", imageUrl="data:image/png;base64," + base64.b64encode(png).decode())]
    return result


def operate(host, session, *, reconstruction=None, trial=None, acceptance=None, workspace=None):
    task = TASK
    if reconstruction is not None:
        from m31_operator import TASK as goal
        task = PROTOCOL + goal + " No delegation. At most 20 tool calls."
    if trial is not None:
        from m36 import prompt, tools as trial_tools
        task = prompt(trial.refinement)
        if trial.single:
            task = task.replace("2 or 3\ndistinct physical hypotheses, most plausible first", "exactly one physical hypothesis")
    def send(**obj):
        print(json.dumps(obj), file=host.stdin, flush=True)

    def recv():
        line = host.stdout.readline(4 << 20)
        if not line:
            raise RuntimeError(f"operator EOF (exit={host.poll()})")
        if not line.endswith("\n"):
            raise RuntimeError(f"unterminated operator message ({len(line)} characters)")
        return json.loads(line)

    def rpc(i, method, **params):
        send(id=i, method=method, params=params)
        while True:
            msg = recv()
            if "id" in msg:
                if msg["id"] != i or "result" not in msg:
                    raise RuntimeError("unexpected operator response")
                return msg["result"]

    rpc(1,"initialize",clientInfo=dict(name="m25",version="1"),capabilities=dict(experimentalApi=True))
    send(method="initialized")
    tools = []
    for name, props in (("view", {}), ("python_step", {"code":{"type":"string","maxLength":16384}})):
        tools.append(dict(type="function", name=name, description=name,
                          inputSchema=dict(type="object", properties=props, required=list(props),
                                           additionalProperties=False)))
    if reconstruction is not None:
        tools.append(dict(type="function", name="reconstruct",
                          description="Build a metric collision proxy and mesh from current public images",
                          inputSchema=dict(type="object", properties={}, additionalProperties=False)))
    if trial is not None:
        tools = [t for t in tools if t["name"] != "python_step"] + trial_tools(trial.single,trial.refinement)
    if acceptance is not None:
        from acceptance import INSTRUCTIONS, tools as acceptance_tools
        tools += acceptance_tools()
        task = task.split("Report limitations")[0] + INSTRUCTIONS
    if workspace is not None:
        tools = workspace.tools()
        task = workspace.instructions
    session.record("instructions", task)
    start = rpc(2,"thread/start",model=MODEL,ephemeral=True,environments=[],isolatedDynamicTools=True,
                dynamicTools=tools,approvalPolicy="never",sandbox="read-only",
                baseInstructions="Operate only the simulated tabletop.", developerInstructions=task)
    check_start(start)
    tid = start["thread"]["id"]
    turn = rpc(3,"turn/start",threadId=tid,environments=[],
               input=[dict(type="text",text=task,text_elements=[])])["turn"]["id"]
    seen = set()
    while True:
        msg = recv()
        method, p = msg.get("method"), msg.get("params", {})
        if "id" in msg:
            if (method != "item/tool/call" or p["threadId"] != tid or p["turnId"] != turn
                    or p["callId"] in seen or len(seen) >= (24 if acceptance else 20) or p.get("namespace") is not None):
                raise RuntimeError("unexpected tool call")
            seen.add(p["callId"])
            session.record("tool", p)
            if workspace is not None:
                items = workspace.handle(p["tool"], p["arguments"])
            elif acceptance is not None and (acceptance.phase!="blind" or p["tool"]=="reveal"):
                items = acceptance.handle(p["tool"],p["arguments"])
            elif p["tool"] == "view" and p["arguments"] == {}:
                items = images(session.call({"op":"sense"}))
            elif p["tool"] == "reconstruct" and reconstruction is not None and p["arguments"] == {}:
                if trial is not None and trial.world is not None:
                    raise ValueError("initial model already built")
                result = reconstruction(session.call({"op": "sense"}))
                if trial is not None and "error" not in result:
                    trial.world = reconstruction.world
                    if (trial.versions or {}).get("compact"):
                        from geometry_ab import compact
                        trial.world = compact(trial.world)
                        result["boxes_m"] = trial.world["boxes_m"]
                        result["proxy"] = trial.world["proxy"]
                session.record("estimate", result)
                items = [dict(type="inputText", text=json.dumps(result))]
            elif trial is not None and p["tool"] in ("initialize","preview","push"):
                result = trial.invoke(p["tool"], p["arguments"])
                session.record(p["tool"], result)
                items = [dict(type="inputText", text=json.dumps(result, allow_nan=False))]
            elif trial is None and p["tool"] == "python_step" and set(p["arguments"]) == {"code"}:
                reply = session.step(p["arguments"]["code"])
                items = [dict(type="inputText",text=json.dumps({k:v for k,v in reply.items()
                                                                if k in ("ok","elapsed_target_s","encoder","note")}))]
            else:
                raise ValueError("unknown tool")
            send(id=msg["id"],result=dict(success=True,contentItems=items))
        elif method == "turn/completed":
            if p["turn"]["id"] != turn or p["turn"]["status"] != "completed":
                raise RuntimeError("operator incomplete")
            return
        elif method == "item/completed" and p["item"]["type"] == "agentMessage":
            session.record("message", p["item"]["text"])
