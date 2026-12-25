# #64 配对观察与离线回放

沿用 M5_STATION.md 的 P、D、M4_PANDA 和 PYTHONPATH。实验目录执行，使用已有环境。

~~~sh
export D="$HOME/Documents/tmp/neural-wm-active-real2sim"
export P="$D/m4-env/bin/python" PYTHONPATH="$D/m5-geometry"
export M4_PANDA="$HOME/ws/asid/env/robot/inverse_kinematics/franka/panda.xml"
R=$(mktemp -d "$D/m51-64.XXXXXX")
"$P" -B -m unittest test_m51_views
"$P" -B m51_accept_views.py --panda "$M4_PANDA" --out "$R/views"
"$P" -B - "$R/views" <<'PY'
import json, sys
from pathlib import Path
from m51_views import align, compare
for name in ("static", "moving"):
    log = json.loads((Path(sys.argv[1]) / (name + ".json")).read_text())
    assert align(log["rows"]) == log["aligned"]
    print(name, compare(log["rows"]))
    print([a for a in log["aligned"] if None in a["indices"].values()])
PY
~~~

## 接口与假设

capture(client, plan) 使用复位后的探索管道 TargetClient。plan 是 (绝对帧, 七关节 rad 列表) 序列，也可传入从初次 sense 生成序列的函数。逐段等到端点，拒绝后仍读取实际帧。仅支持空队列起步、单回合、无并发发令。长段之间未轮询的曝光也会缺失。rows 原样保留公开快照，包括 RGB、光轴深度 m、K、世界外参和编码器。actions 保存请求和回执。只有评测入口读取私有 audit，不能把它交给方法。

align(rows) 用复位同时就绪的三个 time_s 各自归零，按 1 ms 取整，假定恒定偏置。每 100 帧按曝光时刻查找两相机首次可见行，用最近编码器（默认 ±20 ms，允许事后样本）离线配对。indices 为 rows 下标，缺失为 null。age_ms 含轮询等待，encoder_skew_ms 是编码器相对曝光的有符号偏差。不能据此区分传感器掉帧与未读到，也不能用于在线预知。

compare(rows) 仅用完整三元组。取复位顶视深度 (0, 2) m 为参考区，腕部同范围像素中心按逐帧标定投到同时顶视，逐像素取最近深度。当前顶视有效且与腕部、复位顶视分别相差不超过 10 mm 时累计一次唯一覆盖。误差统计所有有效重叠像素帧的绝对光轴深度差，含遮挡及机器人。阈值是工程假设。无物体掩码、无真值，不能推断物体完整度或任务增益。

## 本地记录

m5.1，MuJoCo 4.1.0，Panda，C 档，notched-1，dev 种子 24，公开开发例。两次独立复位，0 帧故意提交第 1 帧全 9 rad，均收到 invalid_request，帧仍为 0。随后第 i 段终点 100i+10（i=1…12），保持初测关节或将首关节增加 0.018i rad。两组均计费 1.210 s，含等待送达的末 10 ms。0…1200 每 100 帧共 13 次，900 顶视缺失，12 对有效。审计均到 1210 帧后关闭管道，直接记录工具物体接触 0 帧，无安全中止。单次无接触不能证明安全。

|组别|腕相机折线路程 mm|覆盖 / 23163 px|MAE / 中位数 mm|超 10 mm / 重叠|采集墙钟 s|峰值滞后 ms|
|---|---:|---:|---:|---:|---:|---:|
|保持|12.32|5910 (25.51%)|105.30 / 1.30|19996 / 89478|1.809|17.87|
|移动|96.38|8024 (34.64%)|155.64 / 1.59|28941 / 89484|1.623|16.48|

summary.json 顺序为保持、移动。墙钟从 capabilities 到采集结束，含启动响应，随调度变化。路程来自可见腕相机标定平移，保持组也受噪声及跟踪影响。移动覆盖增加但大残差增多，遮挡贡献尚未分离。Mac 缺 ARB_clip_control，深度精度有限。仅仿真工程检查，遵循 ADR 0008。
