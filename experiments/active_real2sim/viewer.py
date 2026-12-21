"""Pack the four synchronized movies and measured metrics into an offline page."""
from pathlib import Path
import base64
import csv
import json
import statistics
import sys


def uri(path, mime):
    return "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode()


def build(root, out):
    out.mkdir(exist_ok=True)
    movies = root/"movies"
    rows = [json.loads(s) for name in ("scores", "recheck")
            for s in (root/(name+".jsonl")).read_text().splitlines()]
    tests = [r for r in rows if r["action"] != "train"]
    with (out/"Push-T-M03.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("case condition action mu_true mu_initial mu_fit init_mm loss_initial loss_final mm_initial mm_fit deg_initial deg_fit contrast_mse_initial contrast_mse_fit".split())
        for r in tests:
            writer.writerow([r[k] for k in ("case","condition","action","truth","start","estimate","init_mm",
                                             "initial_loss","final_loss")] +
                            [r["metrics"][s][k] for k in ("mm","deg","mse") for s in ("start","estimate")])
    page = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Push-T · 同一推杆轨迹下的视觉校准</title><style>
:root{color-scheme:dark;--bg:#0b1220;--panel:#111a2e;--code-bg:#0e1626;--ink:#dbe4f3;--muted:#8fa0bd;--line:#1f2c47;--green:#2dd4bf;--blue:#7aa7ff;--red:#ff7b72}
body{margin:0 auto;width:min(760px,100% - 48px);background:var(--bg);color:var(--ink);font:1.02rem/1.75 Inter,"Noto Sans SC",-apple-system,"PingFang SC",sans-serif;padding:48px 0}
h1{font-size:clamp(1.8rem,5vw,2.6rem);line-height:1.25;margin:16px 0} h2{font-size:1.4rem;margin:32px 0 8px} p{max-width:38em;margin:8px 0 16px}
a,b{color:var(--green)}strong{color:var(--blue)} em{color:var(--red);font-style:normal}
small,td,nav{font-family:"JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,monospace}
small,nav{font-size:.77rem;letter-spacing:.08em;color:var(--muted)}
nav{display:flex;flex-wrap:wrap;gap:16px;padding:16px 0;border-block:1px solid var(--line)}
video{width:100%;display:block;border-radius:4px;background:var(--panel)} table{width:100%;border-collapse:collapse;font-size:.88rem}
th,td{text-align:right;border-bottom:1px solid var(--line);padding:8px 0}th:first-child{text-align:left}
footer{padding-top:24px;color:var(--muted)} @media print{body{background:white;color:black}nav,video{display:none}*{color:black!important}}
</style></head><body id="top"><small>NEURAL WM　 /　 M0.3 实验回放　 /　 2026-12-21</small>
<h1>推同一个 T，摩擦估准了吗？</h1>
<p>上排依次是目标相机、初始预测和更新后的预测。下排是从 RGB 提取的颜色反差，以及它与可微顶面投影的残差。<b>青色</b>表示目标多出的部分，<strong>蓝色</strong>表示预测多出的部分，灰色表示重合。</p>
<nav><a href="#noise">加噪</a><a href="#bias">配准失败</a><a href="#refine">首帧修正</a><a href="#clean">无扰动</a><a href="#results">全部结果</a></nav>
<p>每段先慢放正推，随后固定末帧，逐步显示优化器接受的摩擦和全片损失。最后冻结摩擦，在另一条斜推上测试。可拖动进度条。位置真值仅用于离线评分。</p>"""
    examples = [
        ("noise","加噪后，能否校准？","目标视频亮度乘 0.90，各通道叠加标准差 8 的高斯噪声（8 位）。估计端保留干净渲染。"),
        ("case5-bias","失败案例 · 摩擦吸收了配准误差","在视觉初始位姿上额外加入 4 mm 横向偏差与 3° 偏航。<em>摩擦触及下界，斜推时物体滑出画面。</em>"),
        ("case5-refine","同一案例 · 先修正首帧","保持相同观测和扰动，只用首帧拟合平面位姿，再锁定位姿并优化摩擦。这是观察失败后追加的回归检查。"),
        ("clean","对照 · 无额外扰动","与加噪样例使用相同物体、真实摩擦和推杆动作。首帧仍需从图像配准。")]
    for idx, (key, title, caption) in enumerate(examples, 1):
        case = 5 if key.startswith("case5") else 0
        c = key.split("-")[-1]
        r, = [v for v in tests if v["condition"] == c and v["case"] == case and
              v["start"] == .45 and v["action"] == "east"]
        a, b = [r["metrics"][s]["mm"] for s in ("start","estimate")]
        page += f"""<section id="{c}"><h2>0{idx}　{title}</h2><p>{caption}</p>
<video controls playsinline preload="none" aria-label="{title}" poster="{uri(movies/(key+"-1.png"),"image/png")}" src="{uri(movies/(key+".mp4"),"video/mp4")}"></video>
<p>真实摩擦 {r['truth']:.2f}，估计从 0.45 变为 {r['estimate']:.4f}。留出位置 RMSE 从 {a:.2f} 变为 {b:.2f} mm。</p><a href="#top">回到目录</a></section>"""
    page += """<h2 id="results">四种条件下的留出结果</h2>
<p>每组 3 个真实摩擦值、2 个初态、2 个拟合起点和 2 个留出动作。每组 24 次配对比较，共用部分录像。表中位置误差为各轨迹 RMSE 的算术平均，单位 mm。</p>
<table><thead><tr><th>条件</th><th>校准前</th><th>校准后</th><th>改善数</th></tr></thead><tbody>"""
    for c, name in zip(("clean","noise","bias","refine"),("无扰动","曝光与噪声","配准偏差","首帧修正")):
        v = [r["metrics"] for r in tests if r["condition"] == c]
        assert len(v) == 24
        a, b = [[m[s]["mm"] for m in v] for s in ("start","estimate")]
        page += f"<tr><th>{name}</th><td>{statistics.mean(a):.2f}</td><td>{statistics.mean(b):.2f}</td><td>{sum(y<x for x,y in zip(a,b))}/24</td></tr>"
    page += """</tbody></table><p>全部为合成场景。完整 RGB 使用同一 MuJoCo 相机绘制，预测运动由 MJX 产生。优化仅使用已知橙色顶面的颜色反差与 nvdiffrast 投影。配准失败样例按事后误差选取，不能代表平均表现。</p>
<footer><small>来源　experiments/active_real2sim/sweep.py · scores.jsonl · recheck.jsonl<br>Push-T v1　 /　 240 Hz 遥测　 /　 30 Hz 图像　 /　 0–30 帧</small></footer></body></html>"""
    (out/"Push-T-M03.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
