# M5-P1 #74 候选运动诊断

沿用 GLOSSARY、ADR 0008 和 M5_STATION.md 的仿真边界。基线 b147031，Python 3.12、MuJoCo 4.1.0、NumPy 2.4.6。在 experiments/active_real2sim 下沿用工位的 P、D、M4_PANDA、PYTHONPATH。首帧采集需要 Mac 图形会话。

~~~sh
export R=$(mktemp -d "$D/p1-74/run.XXXXXX")
export TMPDIR="$R" M51_CAPTURE="$R/24"
"$P" -B -c 'from m51_scene_check import check, Path, os; check(Path(os.environ["R"]),24)' >"$R/capture.log" 2>&1
"$P" -B -m unittest test_m51_diagnostics >"$R/tests.log" 2>&1
cat "$R/capture.log" "$R/tests.log"
~~~

m5.1 B 档，notched-1，公开 dev 种子 24，不能复用作盲测。只读公开首帧重建的 snapshot 和 probe 生成的 actions。未读取工位审计、目标物性或目标轨迹。估计世界从帧 0 静止复位，L1 世界坐标 m、wxyz，逐包执行到 1800、3600、5400，每帧 1 ms。每次扰动重编译并重放相同指令。只用 10、20、…、截止帧的七关节编码器预测均值，假设独立 B 档标准差 0.0008 rad。估计世界逐步直接记录工具与物体接触，仅用于比较接触时序。未推断真实接触。

~~~python
from m51_diagnostics import candidate
result = candidate(saved, actions, panda, {"mass": .025, "table_friction": .05})
~~~

质量 0.25 kg 和桌面摩擦 0.5 各取 10% 为一个尺度，惯量等其余物性固定。只扰动已开放参数，越界直接拒绝。通用 diagnose 的 predict 接收选定参数的绝对值，返回固定形状传感器均值及接触序列。noise 可按通道广播。

## 读数和失效条件

按 names 顺序，在无量纲坐标中逐轴做 ±1 中心差分，观测按噪声标准差白化。response 是各列二范数。directions 每行是右奇异向量，按 singular 降序排列，符号任意。每个方向再实际重放正负组合，checks 给出两侧较大的响应和较大的线性预测残差范数。共 1+4p 次重放，p 为参数数。任一接触序列变化、单轴正负响应中点偏离基线超过 1 或组合误差超过 1 时 local_valid=false，rank=null。否则 rank 计数奇异值 ≥1 的方向。这是单位噪声下的局部筛选假设，未校准显著性或全局可辨识性。相关噪声、模型偏差、未采样方向及其他接触模式仍可能误导。

## 本机核验

| 估计世界与截止帧 | 质量、摩擦响应 | 奇异值 | 结论 |
|---|---|---|---|
| 首帧估计 1800 | 0，0 | 0，0 | 弱激励，秩 0 |
| 首帧估计 4700 | 0.325，0.388 | 0.487，0.137 | 接触切换，失效 |
| 首帧估计 5400 | 0.503，0.551 | 0.707，0.237 | 接触切换，失效 |
| 单箱对照 5400 | 1.216，1.448 | 1.812，0.544 | 两轴强且耦合，失效 |

单箱沿用上述首帧工位和原点，替换为居中 100×100×50 mm 箱，质量 0.6 kg，尺度 0.06 kg，重新生成 probe。组合方向最大误差 1.1466，接触时序也变化，不能据谱宣称秩 1。另试 2 kg 箱仍切换。稳定耦合用独立解析估计模型核对，假设匀速滑动、力臂 0.2 m、关节刚度 50 N m/rad、重力 9.81 m/s²，单帧角偏移与质量和摩擦的乘积成正比。0.6 kg 箱两轴响应均为 1.4715，反向组合实测模型偏移仅 0.073575 个噪声单位，秩 1。该对照不代表 Panda 实测。未设置 M51_CAPTURE 时跳过工位测试。
