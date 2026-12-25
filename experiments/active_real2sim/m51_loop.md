# #84 连续探索与冻结

在 experiments/active_real2sim 下沿用 M5_STATION.md 的 P、D、M4_PANDA、PYTHONPATH。使用 #80、#81（4607aae）及 #83。下列复现固定 M5.1 MuJoCo、Panda、B/dev、种子 24、程序生成 notched-1 单物体。已公开开发场景，不能作为盲测。每条采集命令新开一局，局内仅有初始复位。每帧 1 ms，位置和深度误差用 m，关节角 rad，摩擦系数无量纲。

~~~sh
export TMPDIR="$(mktemp -d "$D/p1-84/check.XXXXXX")"
export M51_REVIEW_SHA256=f2e5fa53fe75b8f1979ee896328ea4aa7aec0fc11a671e8458465f872f4a94d2
M51_LOOP_RUN="$TMPDIR/early" "$P" -B -m unittest test_m51_loop >"$TMPDIR/tests.log" 2>&1
"$P" -B m51_loop.py smoke "$TMPDIR/timeout" 0 100 200 300 >"$TMPDIR/timeout.log" 2>&1
"$P" -B m51_loop.py terminal "$TMPDIR/live" 0 5200 5600 6000 6400 8000 2>"$TMPDIR/live.log"
"$P" -B m51_loop.py verify "$TMPDIR/live"
~~~

terminal 在当前首帧上调用 #81 propose，核对 comparable 榜单 SHA-256（含 scene_sha256，排除耗时），再由 resolve 执行 m51_examples/collaborate 中已审查的决策。首轮是复用审查，smoke 是 L0 接口脚本。后续每次提示时由当前决策者读取公开误差和剩余帧，输入一行 JSON，如 `{"action":"continue","reason":"再测一个曝光"}`、`{"action":"reject","reason":"暂不执行"}` 或 `{"action":"stop","reason":"证据已足够"}`。自动管道输入属于脚本回放。run 可注入 decide(session, state)，collaborate 可另传假设与 reviewer，首轮 index 为 null 表示拒绝并可重审。连续三轮没有时间推进则停止，运动轮数不限。

#80 搜索只在帧 0 发起。#81 按 5200 帧顶视起伏 RMS 排序，再用 5600 帧检验。追加运动沿末段平面方向每 400 帧最多 6 mm，按剩余整曝光缩短。#77 在两个估计世界从头连续预演全部已执行命令与追加包，真实工位仅接收新增包。追加段受工作空间、工位控制器和联锁限制，未复现首轮全部载荷筛查。只以匹配端点的新曝光排序，两种解释都保留。排序不代表物性真值，追加段未搜索全新接触方向。

result.json 保存公开回执索引与任务揭示。每个预算取不晚于该点的最近已完成决策冻结包，早停后共用最终 SHA。冻结世界保留初态，历史记录交互，加载世界不会改变目标工位。verify 在新进程校验 #83 清单并实际推进各解释。工位在掉落和超时时只接受冻结回执，安全终止会拒绝揭示。断连不重发。公开端 frame 是最后确认帧，through 是计划上界。会话关闭后仅评测器从审计生成 cost.json，frame 是实际推进，contact_ticks 是工位直接记录的工具接触，noncontact_ticks 是其余时间，motion_ticks 是非零关节速度命令帧，与接触可重叠。无逐帧接触真值，不能把整段非接触时间都解释成主动观察。仿真与推理按墙钟秒另计，后者含等待决策时间。

## 2026-12-26 公开验收

首帧哈希 bae70456c5ed3dc277867ff17247c61fedccce0515b4f3f77fb6c79621deed23。首轮采用 #81 已审查的索引 2（−x，索引 1 安全筛查失败），表面摩擦系数假设 0.20 和 0.65。首次终端实测由本次 Codex 在 5600、6000 帧查看误差后分别继续，6400 帧两项误差连续上升，排序稳定，选择停止。同方向追加两次属于一次连续推行，未证明三次独立接触。

|帧|0.20 RMS / mm|0.65 RMS / mm|
|---:|---:|---:|
|5200|24.57|46.53|
|5600|26.74|47.86|
|6000|27.51|49.53|
|6400|30.37|50.11|

实际推进 6.400 s，接触 1.927 s，非接触 4.473 s，运动命令 6.400 s。候选及追加预演合计 128.21 s，重建、提案其余开销、追加评分与终端等待合计 86.98 s。#81 resolve 内的评分包含在 resolution.execution_s，与实际运动重叠，不另作推理拆分。冻结后进入 development，揭示 pose。8000 帧复用 6400 帧包。首轮终端实测只在决策间冻结，5200 曾沿用 0 帧。随后增加同一决策内跨预算前的冻结，保存到该端点为止的观测，不提前写入 #81 的 5600 帧结果。

用以下脚本复核相同选择和中间快照。M51_LOOP_CAPTURE 可选，指向 #81 公开 scene.json，用于注入掉落和安全终止回执。脚本与终端实测分目录保存。

~~~sh
printf '%s\n' '{"action":"continue","reason":"replay 5600"}' '{"action":"continue","reason":"replay 6000"}' '{"action":"stop","reason":"replay 6400"}' >"$TMPDIR/replay.jsonl"
"$P" -B m51_loop.py terminal "$TMPDIR/replay" 0 5200 5600 6000 6400 8000 <"$TMPDIR/replay.jsonl" >"$TMPDIR/replay.log" 2>&1
M51_LOOP_REPLAY="$TMPDIR/replay" "$P" -B -m unittest test_m51_loop.Loop.test_reviewed_continuous_replay
~~~

真实 smoke 在 500 帧预算下于 300 帧早停，300 帧上限时工位因 timeout 结束，末次公开观测 200 帧。掉落与安全联锁为协议注入测试，未在目标工位刻意制造事故。渲染器报告 ARB_clip_control 不可用，深度精度受限。
## 隔离与复核

上述 smoke、terminal 均须 macOS 原生沙箱及图形会话。评测端在启动前写 budgets.json，另起工位与研发进程。研发端先用空场景预热 Metal，再采用 #79/P0 的 sandbox_init 默认拒绝策略，只读公开模块、示例、Panda 和运行库，仅可写 public。isolation.json 记录同一进程实测无法读取 station.audit、budgets.json，无法绑定网络或探测父进程。隔离失败即退出。评测端只转发公开探索请求和终端提示，研发进程退出后按预算逐档核对 #83 清单摘要，独立保存 receipts.json，然后用末档摘要请求揭示。直接调用 run 仍是进程内开发接口。

评测端保管 budgets.json、receipts.json，复核时两者均必需。旧输出缺少独立清单，不能事后用 result.json 补造。verify 对比完整档位和冻结回执，逐份加载，逐回包检查 top、wrist、encoder 时间不超过 frame × 0.001 s，容许 1 ns 浮点误差。此机制信任评测端和本地固定程序，未提供对评测目录整体被改写的认证。

~~~sh
"$P" -B m51_loop.py terminal "$TMPDIR/short" 0 5200 5600 6000 </dev/null >"$TMPDIR/short.log" 2>&1
"$P" -B m51_loop.py verify "$TMPDIR/short" >"$TMPDIR/verify.log" 2>&1
~~~

本轮隔离复核沿用上文环境和审查摘要，5600 帧 EOF 脚本早停，接触 1163 帧，6000 档复用末包。未调用在线 Agent。

评测进程还在每次封存时接收回执，用自己转发的工位回包维护 frame 和 through，据此更新未跨过的预算档。研发进程退出后逐档比对最终索引与在线记录，不允许在写入 receipts.json 前将中间档替换成较早的合法包。连接丢失且无法提交末次回执时拒绝验收。
