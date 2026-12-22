"""Local trusted broker. Only validated numeric experiment RPCs reach the simulator."""
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from vip_protocol import BUDGET, OPS, public, valid

MODEL = "gpt-6.2-astra"
TASK = """独立操作一台仿真机械臂，让 T 形物体面积中心距目标不超过7 mm、偏航差不超过7度。
最多执行四推，包括探测和部署。你决定是否探测、何时辨识、模拟和训练，如何选择动作以及何时停止。
仅有实验工具。串行调用，每次 seq 从0开始加1，reason 用中文简述本次目的或可检验预期（不要写思维过程）。
先 build。observed 和 goal 均为中心 x,y(mm),yaw(deg)。step 为已推次数，executed 为实际提交编号。
全程相同的48个动作，ID=4*接触点+行程序号，行程依次35/55/85/115 mm。接触点0-2从下向上，3-5从上向下，均从左到右；
6-8从左向右，9-11从右向左，均从下到上。均在物体系内。末端不确定性来自估计模型分歧，并非误差界。
训练后策略冻结，每次deploy只执行一推。可重训。未辨识时单模型为默认先验。error 1=状态不适用，2=策略建议停，3=不可达。
总共最多20次工具调用。done为真后不要再调用，只汇报按视觉估计的达标情况和局限。"""
DESC = {
    "build":"初始化并采集腕部三视角，配准已有生成网格。0 网格姿态+轮廓中心，1 扫描模板可见像素配准。scan 返回轮廓和碰撞代理 IoU。",
    "simulate":"只模拟。0 全十模型预测12种55mm推，1 最佳单模型预测48种推，2 当前前三模型预测48种推。options 行为编号、终点三维均值、各维标准差。",
    "identify":"0 用全部待处理实测关节与视频更新辨识。ranking 行为估计模型ID、累积视觉损失、配重xy毫米。0-4摩擦0.23，5-9摩擦0.37。",
    "train":"用当前最佳估计模型训练。1 单步线性，3 三步有限时域动态规划。policy 返回时域、样本数、当前建议动作(-1停)。",
    "push":"执行一次指定编号 0-47 的推，也可用于探测。不会自动辨识。",
    "deploy":"0 执行已训练策略一步。",
    "stop":"0 主动结束本回合。",
    "check":"0 检验最近一次已完成推动的事前预测，不更新参数。residuals 每行为模型ID、视觉观测减预测的中心Δx、Δy(mm)、偏航差(°)，按推动前排名。",
}


def specs():
    return [dict(type="function",name=name,description=DESC[name],inputSchema=dict(
        type="object",additionalProperties=False,required=["seq","value","reason"],
        properties=dict(seq=dict(type="integer"),value=dict(type="integer",enum=list(values)),
                        reason=dict(type="string")))) for name,values in OPS.items()]


def check_start(r):
    if (r.get("isolatedDynamicTools") is not True or r["model"]!=MODEL
            or r["thread"].get("ephemeral") is not True):
        raise RuntimeError("operator isolation not confirmed")


def command(p,seq):
    a = p["arguments"]
    op = p["tool"]
    if (p.get("namespace") is not None or not isinstance(a,dict)
            or set(a)!={"seq","value","reason"} or type(a["seq"]) is not int
            or a["seq"]!=seq or seq>=BUDGET or not valid(op,a["value"])
            or type(a["reason"]) is not str or not 1<=len(a["reason"].strip())<=500
            or (seq==0)!=(op=="build") or (seq==BUDGET-1 and op!="stop")):
        raise ValueError("invalid experiment request")
    return [seq,op,a["value"]]


def encode(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":"))


class Journal:
    def __init__(self,file):
        self.file,self.prev = file,"0"*64

    def write(self,event,data):
        row = dict(time=datetime.now(timezone.utc).isoformat(),event=event,data=data,prev=self.prev)
        self.prev = hashlib.sha256(encode(row).encode()).hexdigest()
        print(encode(dict(row,digest=self.prev)),file=self.file,flush=True)
        os.fsync(self.file.fileno())


def session(host,sim,log):
    def send(obj):
        print(encode(obj),file=host.stdin,flush=True)

    def call(i,method,**params):
        send(dict(id=i,method=method,params=params))
        for line in host.stdout:
            r = json.loads(line)
            if "id" not in r:
                continue
            if r["id"]!=i or "result" not in r:
                raise RuntimeError(str(r.get("error","unexpected RPC"))[:250])
            return r["result"]
        raise EOFError(method)

    call(1,"initialize",clientInfo=dict(name="vip_lab",version="1.0"),
         capabilities=dict(experimentalApi=True))
    send(dict(method="initialized"))
    cfg = dict(model=MODEL,ephemeral=True,environments=[],isolatedDynamicTools=True,
               dynamicTools=specs(),approvalPolicy="never",sandbox="read-only",
               baseInstructions="You are a tabletop simulation operator. Use only the supplied tools.",
               developerInstructions="Operate independently. Do not delegate. No external actions.")
    r = call(2,"thread/start",**cfg)
    check_start(r)
    tid = r["thread"]["id"]
    log.write("start",dict(config=cfg,confirmed=True,task=TASK,effort="high"))
    print("isolated",MODEL,flush=True)
    turn = call(3,"turn/start",threadId=tid,environments=[],effort="high",
                input=[dict(type="text",text=TASK,text_elements=[])])["turn"]["id"]
    seq = step = 0
    done = False
    seen = set()
    for line in host.stdout:
        msg = json.loads(line)
        method,p = msg.get("method"),msg.get("params",{})
        if "id" in msg:
            if (method!="item/tool/call" or p["threadId"]!=tid or p["turnId"]!=turn
                    or p["callId"] in seen or done):
                raise RuntimeError("unexpected tool request")
            seen.add(p["callId"])
            cmd = command(p,seq)
            log.write("request",dict(command=cmd,reason=p["arguments"]["reason"]))
            print(cmd,flush=True)
            print(encode(cmd),file=sim.stdin,flush=True)
            for raw in sim.stdout:
                if raw.startswith("VIP "):
                    obs = json.loads(raw[4:])
                    break
            else:
                raise EOFError("simulation terminated")
            if not public(obs) or obs["step"]!=step+int("executed" in obs):
                raise RuntimeError("invalid observation")
            done,step = obs["done"],obs["step"]
            log.write("result",obs)
            print("observed",step,obs["observed"],flush=True)
            send(dict(id=msg["id"],result=dict(success=True,contentItems=[
                dict(type="inputText",text=encode(obs))])))
            seq += 1
        elif method=="item/completed":
            item = p["item"]
            if item["type"]=="agentMessage":
                log.write("message",item["text"])
            elif item["type"] not in ("reasoning","userMessage","dynamicToolCall","functionCallOutput","plan"):
                raise RuntimeError("unexpected activity "+item["type"])
        elif method=="turn/completed":
            if p["turn"]["status"]!="completed" or not done or p["turn"]["id"]!=turn:
                raise RuntimeError("incomplete trial")
            if sim.wait(timeout=30):
                raise RuntimeError("simulator exit")
            log.write("complete",dict(calls=seq,pushes=step))
            print("complete",seq,step,log.prev,flush=True)
            return
    raise EOFError("operator terminated")


def main(path,argv):
    with path.open("x") as f, tempfile.TemporaryDirectory(dir=path.parent) as cwd, ExitStack() as stack:
        log = Journal(f)
        def launch(args,**kw):
            p = stack.enter_context(subprocess.Popen(args,stdin=-1,stdout=-1,text=True,**kw))
            stack.callback(p.terminate)
            return p
        host = launch(["codex","--no-daemon","app-server","--listen","stdio://"],
                      cwd=cwd,stderr=subprocess.DEVNULL)
        sim = launch(argv)
        try:
            session(host,sim,log)
        except Exception as e:
            log.write("aborted",type(e).__name__)
            raise


if __name__=="__main__":
    main(Path(sys.argv[1]).absolute(),sys.argv[2:])
