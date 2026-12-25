# #85 冻结世界的配对留出评测

基线 29ab556，ADR 0008，m5.1 B，m51-freeze-1，#65 m5.1-dry-2。沿用 M5_STATION.md 的 P、D、M4_PANDA、PYTHONPATH，Python 3.12、MuJoCo 4.1.0、NumPy 2.4.6、Shapely 2.1.2。需 CoreGraphics。仅供独立评测端在探索结束后运行。两个对象均已公开，禁止用于论文盲测。

~~~sh
# 从 experiments/active_real2sim 启动
set -e
R=$(mktemp -d "$D/p1-85/eval.XXXXXX")
export TMPDIR="$R" PYTHONPATH="$PWD:$PYTHONPATH"
cd "$R"
"$P" -B -m unittest test_m51_evaluate >tests.log 2>&1
"$P" -B -m m51_evaluate "$M4_PANDA" "$R/run" >run.log 2>&1
"$P" -B -m m51_evaluate "$M4_PANDA" "$R/check" --plan "$R/run/plan.json" >check.log 2>&1
diff run/report.json check/report.json
shasum -a 256 run/predictions.json
cat run/seal
~~~

## #86–88 复用

默认以工位探索复位的公开第 0 帧顶视 RGB-D 和编码器建场，均匀密度、0.25 kg、默认摩擦，按 #83 分对象冻结。已有冻结包可用 --plan 传可信 JSON，或对新建空目录调用 evaluate(plan, panda, out)，后两项为 Path。plan 仅含 dev 和 surrogate，各自的值为 [包绝对路径, 外部保存的 SHA-256]。逐成员独立评测，无择优。要求 #67 直立、局部原点在投影中心的挤出表示，历史含对应工位探索复位 sense。核对 frame、top、encoder 全值，须使用相同资产、渲染环境与测量种子。依赖可信历史和冻结后只读包。

- notched-1，dev 24、替身 unseen 91（几何种子 2⁶⁴+91）。按 #65 固定清单重新构造各例复位，未沿用探索位姿。显式 place 后才取 B 档公开观测。按观测质心及 2° 步长轮廓重合配准冻结几何。preview 只读冻结世界、公开初态与 L1 指令。全部预测及拒绝前缀写入 predictions.json，写 seal 后才调用 #65 replay 执行。执行后核对摘要、划分、层、指令与第 0 帧编码器。
- execution.json 中 motion 单列 10 帧起每 10 帧七关节测量（rad），加首帧读数经 m51_replay.motion 做 FK 与插值。replay.json 保存同一估计初态的重放轨迹。重放使用完整挤出、有限桌面和逐步重置的 10 kg 工具，预演使用 System 0 闭环 Panda。差值包含编码器噪声、插值、工具动力学和接触代理差异。
- 所有文件和调用参数仅评测端持有。无方法回调，决策及停止先于执行，固定计划拒绝反馈字段，封存后删改可检出。专项测试覆盖跨对象误配、未来输入、分数更新、提前停止和预测替换。未实现同账户文件隔离，无法阻止外部人工看分调参。正式测试需可信隔离。

## 开发实测

每帧 1 ms，帧 0 静止，世界系 m、rad。L1 端点 1500、2800，speed 改为 3300，continuous 续至 3800。initial 为 (−0.01, 0.012, 0.4)，其余全零。各层指令见 M51_HELDOUT.md 和封存文件。rejection 第二段仅 1 ms，1500 帧后拒绝，保留失败行，不计误差。接触帧取目标 MuJoCo tip 与物体直接接触，miss 单列，未按运动推断。

report.json 每格依次为末帧世界 xy 距离 mm、相对各自复位的末帧偏航变化误差 °（C1，无非平凡旋转对称，取最短角）、10 至末帧每 10 帧 xy 距离 RMS mm、末帧正交俯视轮廓 1−IoU。视觉代理忽略遮挡、倾斜和颜色。无接触仍含配准偏差。Mac 缺 ARB_clip_control，深度精度有限。

| 划分与层 | 接触帧 | 指令预演 | 编码器重放 |
|---|---:|---|---|
| dev iid | 431 | 16.876 / 13.922 / 4.801 / 0.444 | 9.106 / 6.412 / 3.482 / 0.279 |
| dev direction | 391 | 3.893 / 2.919 / 3.032 / 0.119 | 7.179 / 2.035 / 3.489 / 0.178 |
| dev speed | 614 | 18.204 / 15.039 / 5.222 / 0.466 | 9.910 / 7.614 / 3.652 / 0.302 |
| dev region | 411 | 11.183 / 4.627 / 4.401 / 0.254 | 10.516 / 7.253 / 4.022 / 0.258 |
| dev initial | 351 | 15.694 / 8.442 / 4.735 / 0.380 | 13.320 / 5.714 / 4.285 / 0.322 |
| dev continuous | 1169 | 33.358 / 12.712 / 13.615 / 0.611 | 23.970 / 1.953 / 7.907 / 0.446 |
| dev miss | 0 | 2.825 / 0.000 / 2.825 / 0.099 | 2.825 / 0.000 / 2.825 / 0.099 |
| dev rejection | 0 | 拒绝 | 拒绝 |
| surrogate iid | 459 | 25.428 / 14.144 / 7.373 / 0.503 | 22.175 / 10.680 / 6.555 / 0.453 |
| surrogate direction | 400 | 6.392 / 1.632 / 4.146 / 0.206 | 12.021 / 2.483 / 4.847 / 0.319 |
| surrogate speed | 686 | 29.217 / 17.560 / 9.143 / 0.553 | 17.499 / 7.307 / 5.521 / 0.379 |
| surrogate region | 435 | 14.503 / 0.632 / 5.468 / 0.338 | 13.931 / 1.338 / 5.703 / 0.333 |
| surrogate initial | 382 | 20.058 / 9.963 / 7.076 / 0.429 | 23.099 / 5.262 / 7.491 / 0.450 |
| surrogate continuous | 1281 | 43.234 / 13.688 / 19.540 / 0.683 | 48.562 / 2.159 / 19.107 / 0.744 |
| surrogate miss | 0 | 3.734 / 0.000 / 3.734 / 0.153 | 3.734 / 0.000 / 3.734 / 0.153 |
| surrogate rejection | 0 | 拒绝 | 拒绝 |
