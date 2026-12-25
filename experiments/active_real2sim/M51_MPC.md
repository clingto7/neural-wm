# #87 配对 Region MPC

从 research/m5-p1 e624cf0 开发。按 ADR 0008 只做仿真工程验收。沿用 M5_STATION.md 的 P、D、M4_PANDA、PYTHONPATH，在 experiments/active_real2sim 执行。使用 M51_FREEZE.md 的本机 #83 原包，重新生成时须独立保存并核对新摘要。不要把其他工位或种子的包用于此配对。

~~~sh
export BUNDLE="$D/p1-83/freeze.jVlJSn/run/bundle"
SHA=e15f46c450a510d338a2b91fb597b5191a42293bed0e7ac0e86bef7b1f7253ad
R=$(mktemp -d "$D/p1-87/mpc.XXXXXX")
export TMPDIR="$R"
"$P" -B m51_mpc.py "$BUNDLE" "$SHA" "$R/run" 91 >"$R/run.log" 2>&1
cat "$R/run/paired.json"
# 专项测试。设置 MPC_RUN 会另外执行完整图形配对。
MPC_RUN="$R/test" "$P" -B -m unittest test_m51_mpc >"$R/test.log" 2>&1
~~~

Python 3.12、MuJoCo 4.1.0、NumPy 2.4.6。m5.1 B dev notched-1，种子 91，无训练或盲测。复用 #83 探索第 0 帧建场的均匀质量假设 0.25、0.40 kg，未拟合。各会话直接绑定已封存的摘要。P0 只允许标准库，故在开发端用 bundle.world 逐成员复位，沿局部 +y 预演三种终点偏移 −25、20、65 mm。每条 L1 在 1800、3600、5400 帧经 System 0 执行，共 16200 帧。取纵向位移作局部预测，忽略旋转、侧滑及二次接触的差异。

每个世界只打包一次，包内只有相同策略源码、权限声明及对应响应表。先封完全部包，再用 isolated=True 部署。策略从公开顶视深度选估计顶面 ±6 mm 的点，反投影质心，用数值区域中心引导，半宽只用于工位评分。按估计半径从目标反方向接近，下降后沿目标方向执行。首轮枚举 3×4 条序列（第二步可保持），最小化两步中心误差平方和。首推后重新观测并枚举 3 个终点。距离小于 15 mm 或转向超过 60° 时保持。无平台动作模板。四个端点各按当前帧加 1800 调度，截到 7500，少于 500 帧余量则中止。每次复位第 0 帧起 1 ms/帧，预算 8 s。闭环调整属于同一次尝试。

## #88 读取约定

run(root, sha, out, seed) 接收 Path、摘要字符串、全新输出 Path、整数种子。至少两个同几何成员。paired.json 版本 m51-mpc-1，按成员下标关联 models 和 summaries。attempts 用 (member, case, trial) 索引。两次首次后固定重试 case 0，重试重新采样初态。跨成员严格核对 initial、goal（x、y 为 m，yaw 为 rad，Region 忽略 yaw）和 half_width_m。私有初态、目标与评分仅在所有会话结束后读取，不可反馈策略。metric 是终态覆盖率，success 要求正常停止且覆盖率 ≥0.95。拒绝或超时保留工位评分，首次成功率分母固定为 2。缺失整组评分时拒绝生成不完整的配对。

每个成员目录含 policy.zip、src、actions 和私有 audit。trajectory_latency_s 是 L1 请求的策略往返，排除主动等待，原始等待见 actions。tcp_error_m 是各端点与随后编码器 TCP 的欧氏距离，含测量噪声。contact_ticks 来自工位直接接触记录。clock_ok 检查推进和末帧与墙钟偏差 ≤250 ms（工程容差），另报峰值滞后。软实时调度会改变帧号。

## 开发验收记录

5 项专项通过。按 case/trial 0/1、1/1、0/2 排列。两包各首次 2/2、重试 1/1，覆盖率均 1.000（浮点舍入）。峰值与误差取三次中最大值。

|kg|包摘要前缀|末帧|峰值滞后 ms|L1 往返 ms|TCP 偏差 mm|
|---|---|---|---:|---:|---:|
|0.25|b1d187a0|7355、7387、7552|443.739|25.103|1.794|
|0.40|d897afcc|7417、7331、7625|243.321|21.254|2.803|

六次末帧墙钟偏差均小于 1 ms。对应预演位移分别为 32.094、67.979、94.136 mm 和 31.617、69.281、93.557 mm。覆盖率饱和，无法证明质量估计更准或主动探索有效。Mac 缺 ARB_clip_control，深度精度有限，遮挡和相近高度的机器人像素会污染估计。

修复前失败例为成员 1、case 1 首次，第 6521 帧请求第 8321 帧，工位拒绝，6537 帧 aborted，即使覆盖率约 1 也失败。修复后增加收尾余量并保留拒绝记录。测试种子已公开，不用于论文盲测。
