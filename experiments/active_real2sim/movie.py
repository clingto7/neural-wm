"""Render synchronized data views from sweep.py outputs on macOS, no simulation."""
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image, ImageFont, ImageDraw

BG, INK, SOFT, ACCENT, BLUE = "#0b1220", "#dbe4f3", "#8fa0bd", "#2dd4bf", "#7aa7ff"
TITLES = {"clean":"基准 · 原始相机", "noise":"曝光 × 0.90  /  噪声 σ = 8",
          "case5-bias":"配准偏差 · 4 mm  /  3°", "case5-refine":"相同偏差 · 首帧配准修正"}
W, H = 1200, 1056
X = (36, 420, 804)


@lru_cache(None)
def font(size, mono):
    name = "SFNSMono.ttf" if mono else "STHeiti Medium.ttc"
    return ImageFont.truetype("/System/Library/Fonts/"+name, size, index=0 if mono else 1)


def residual(ref, pred):
    # Signed discrepancy, plus a dim neutral overlap for orientation.
    base = np.array([14, 22, 38])
    rgb = base + np.minimum(ref, pred)[..., None]*np.array([49, 56, 61])
    rgb = rgb + (np.maximum(ref-pred, 0)[..., None] * (np.array([45,212,191])-base)
                 + np.maximum(pred-ref, 0)[..., None] * (np.array([122,167,255])-base))
    return np.clip(rgb, 0, 255).astype(np.uint8)


def panel(key, phase, data, steps, row, i):
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    def text(x, y, label, size=22, color=INK, mono=False):
        draw.text((x, y), label, font=font(size, mono), fill=color, anchor="lm")
    def tile(x, y, pixels):
        a = Image.fromarray(pixels)
        if not key.startswith("case5"):
            a = a.crop((28, 0, 228, 200))
        im.paste(a.resize((360,360), Image.Resampling.BILINEAR), (x,y))
    fitting = phase == 1
    t = 30 if fitting else i
    title = ["正推采集", "固定末帧 · 逐轮校准", "留出测试 · 斜推"][phase]
    text(36, 32, f"PUSH-T   /   M0.3     +     0{phase+1}   /   03", 17, ACCENT, True)
    text(36, 74, title, 30)
    text(420, 74, TITLES[key], 25)
    text(804, 32, f"TARGET  μ = {row['truth']:.3f}", 18, SOFT, True)
    status = (f"STEP  {i:02} / {len(steps['trace'])-1:02}" if fitting else
              f"FRAME  {t:02} / 30    {t/30:.2f} s")
    text(804, 74, status, 21, INK, True)
    draw.line((36,104,1164,104), fill="#1f2c47", width=2)
    if fitting:
        mu, loss = steps["trace"][i]
        pred, mask = steps["rgb"][i], steps["masks"][i]
    else:
        mu = row["estimate"]
        pred, mask = data["estimate"][t], data["estimate_mask"][t]
    ref = data["ref"][t]
    for x, label, pix in zip(X, ["目标世界 · 相机 RGB", "估计世界 · 初值 0.450",
                              ("本轮估计" if fitting else "校准后") + f" · μ = {mu:.4f}"],
                              [data["rgb"][t], data["start"][t], pred]):
        text(x,135,label,22,ACCENT if x==804 else INK)
        tile(x,160,pix)
    for x, label, pix in zip(X, ["视觉监督 · 红蓝通道差", "初始残差", "当前残差"],
                              [(ref*255).astype(np.uint8), residual(ref,data["start_mask"][t]),
                               residual(ref,mask)]):
        text(x,556,label,21)
        tile(x,580,pix)
    text(36,975,"目标多出的部分",18,ACCENT)
    text(212,975,"预测多出的部分",18,BLUE)
    text(36,1017,"灰色为重合部分",18,SOFT)
    if fitting:
        text(420,975,"整段视频的多尺度损失",19,SOFT)
        text(420,1017,f"{row['initial_loss']:.4f}    /    {loss:.4f}",22,ACCENT,True)
        text(804,975,"每步重放同一推杆轨迹",19)
        text(804,1017,"仅更新桌面接触摩擦",19,SOFT)
    else:
        for x, field in zip(X[1:], ["start","estimate"]):
            text(x,975,"本帧位置误差  /  " + ("31 帧 RMSE" if phase==0 else "全程 RMSE"),18,SOFT)
            rmse = np.sqrt(np.mean(data[field+"_mm"]**2)) if phase==0 else row["metrics"][field]["mm"]
            text(x,1017,f"{data[field+'_mm'][t]:.2f}  /  {rmse:.2f} mm",22,
                 ACCENT if field=="estimate"  else INK,True)
    return im


def movie(root, out, key):
    case = 5 if key.startswith("case5") else 0
    condition = key.split("-")[-1]
    source = "recheck.jsonl" if condition=="refine" else "scores.jsonl"
    rows = {r["action"]: r for r in map(json.loads,(root/source).read_text().splitlines())
            if r["condition"] == condition and r["case"] == case and r["start"]==.45}
    def read(name):
        with np.load(root/f"{key}-{name}.npz") as f:
            return dict(f)
    train, steps, test = map(read, ("train","steps","east"))
    with subprocess.Popen(["ffmpeg","-v","error","-nostdin","-n","-f","rawvideo","-s",f"{W}x{H}",
                           "-pix_fmt","rgb24","-r","15","-i","-","-c:v","libx264","-threads","2",
                           "-crf","16","-pix_fmt","yuv420p","-movflags","+faststart",str(out/f"{key}.mp4")],
                          stdin=subprocess.PIPE) as proc:
        for phase, data in enumerate((train, train, test)):
            n = len(steps["trace"]) if phase == 1 else 31
            for i in range(n):
                im = panel(key,phase,data,steps,rows["east"],i)
                if i==n-1:
                    im.save(out/f"{key}-{phase}.png")
                frame = im.tobytes()
                count = (15 if phase==1 else 2) + (18 if i==n-1 else 0)
                for _ in range(count):
                    proc.stdin.write(frame)
    if proc.returncode:
        raise RuntimeError("video encoding failed")


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:3])
    out.mkdir(exist_ok=True)
    for key in TITLES:
        movie(root, out, key)
