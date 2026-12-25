# #80 公开工位数值探索

按 ADR 0008，仅在仿真开发划分验证。以 39d9778（含 #77，基线 research/m5-p1 的 6a2bf66）为起点。M5.1 B/dev，notched-1 程序生成单物体，工位种子 24，随机选择种子 80。每组独立复位，未揭示任务。沿用 M5_STATION.md 的 P、D、M4_PANDA、PYTHONPATH，在 experiments/active_real2sim 执行，输出目录须不存在。

~~~sh
"$P" -B -m unittest test_m51_search
"$P" -B m51_search_check.py "$D/p1-80/reproduce80"
~~~

## 搜索和 #81 接口

- 仅用帧 0 的公开顶视 RGB-D、标定、编码器、本体及 capabilities 工作空间。m51_scene.estimate 恢复桌面与盒集合。以横向截线上的最外边缘为基准，默认沿 +y、+x、−x、−y 搜索，距边缘 40 mm 起步，越过估计边缘 32 或 22 mm。最后 400 ms 指令平均速度分别为 26.7 或 18.3 mm/s。关节插值下 TCP 实速会变化。
- candidates(world, workspace_m, offsets, motions=...) 接受半宽比例与 (从 +x 起逆时针直角数, 行程 m) 列表。search(members, obs, grid, panda, objective, seed=80, scales=..., history_m=..., deadline=...) 可直接传入自编轨迹列表，返回含每条动作、分数、失败和成本的结果与所选预测。members 以 base 为初始解释。objective 可为行到有限标量的函数，取最大。choose 可重排已预演的行。执行由调用方显式调用 execute。
- 默认 System 0 L1 在 1800、3600 帧定位，4400、5200、5600 帧接近并推动，每帧 1 ms。每个估计世界逐包用 safe 检查定位，按预测关节重置，禁止提前接触。最后两包合并作一次受限轻接触预演，默认净空 28 mm。真实执行拆包以保证采集 5200 帧。安全预演重置速度、合包与实际控制有差异，不能保证真实载荷。#74 和 #77 均从复位按实际分包连续预演。
- 固定取首个可行项，随机在可行项均匀抽样。两对照也支付全网格预演成本。#74 用桌面摩擦系数 ±0.1 扰动的编码器响应最大奇异值（噪声 0.0008 rad 归一化），local_valid 为假时仅作有限差分启发。#77 比较摩擦 0.5 与 0.9，历史残差初值 0，深度噪声 1 mm，分数单位 s⁻¹。两项均为预期辨识线索。
- result.json 记录每项 wall_s、合计 preview_s（含失败）、总 wall_s、回执与末帧。top.json 保存两次新观测，depth.npz 保存预测与观测起伏图（m）。evaluate 用 5200 帧共同可见区 RMS 最小的世界预测 5600 帧，gain_m 为下一帧基准误差减所选误差。仅为同一运动后续曝光，无法推断留出干预收益或物性恢复。仅评测器在会话结束后读取 station.audit 的 end_exploration.contact_ticks，方法不读审计。

自定义候选可有任意数量的非接触定位包，最后两包控制等级一致，终点固定为 5200、5600，合包时长不超过 2000 帧。当前只支持复位起步。搜索没有调用 Agent 或 probe。固定组默认中心线 +y 不可行时按网格顺序回退。

## 本机 paired80 结果

Python 3.12.14，按 M5_STATION.md 的 M4 环境。四组各用 5.6 s 工位时间，各预演 4 条，+x 在接触段安全检查失败，未执行。其他三方向均有实际接触。下表预演耗时包含失败项，方法总耗时包含预演和交互，均为墙钟秒。

|目标|方向|敏感度|分歧 s⁻¹|接触帧数|预演 / 总耗时 s|下一次 RMS 基准 → 更新 mm|改善 mm|
|---|---|---:|---:|---:|---:|---:|---:|
|敏感度|−x|2.199|4.216|1163|35.59 / 41.89|45.316 → 45.316|0|
|分歧|−x|2.199|4.216|1163|30.00 / 36.16|45.293 → 45.293|0|
|固定|+y|1.453|1.655|1082|34.39 / 40.88|30.590 → 30.968|−0.378|
|随机|−y|1.592|1.505|1019|35.53 / 41.71|31.107 → 30.122|+0.984|

最高分未带来最大改善。两种搜索都保留初始解释，固定组按首帧选中较高摩擦却在后续变差。三个可行方向 local_valid 均为假。单个开发对象且方向、行程同时变化，不能估计稳定相关性。渲染器提示 ARB_clip_control 不可用，深度精度受限，B 档曝光误差和耗时可能随运行变化。

复核各组预测改善（在对应输出子目录运行时需将本实验目录加入 PYTHONPATH，或从实验目录按下例读取）。

~~~sh
"$P" -B - "$D/p1-80/reproduce80" <<'PY'
import sys
from pathlib import Path
import numpy as np
from m51_search import evaluate
for path in Path(sys.argv[1]).glob("*/depth.npz"):
    with np.load(path) as data:
        print(path.parent.name, evaluate({k: data[k] for k in ("base", "rough")}, data["observed"]))
PY
~~~
