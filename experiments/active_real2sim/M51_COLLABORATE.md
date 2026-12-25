# M5.1 开发者审查与试验（#81，父 #62）

依据 GLOSSARY、ADR 0008 和 M5_STATION。接口 4c01e1c，合入 research/m5-p1 的 8060dcd 后为 4607aae。仅为仿真开发示例，B/dev，工位种子 24，notched-1 单刚体，固定 Panda，本方法无抽样。未揭示任务。独立作者先看公开首帧给出假设，随后审查者根据公开预演作决定。m51_examples/collaborate 下两份原文仅用于复现这次试验。

## 复现

在 experiments/active_real2sim，沿用 M5_STATION.md 的 P、D、M4_PANDA、PYTHONPATH 与 Mac 图形会话。

~~~sh
export TMPDIR=$(mktemp -d "$D/p1-81/repro.XXXXXX")
export PYTHONPATH="$PWD:$PYTHONPATH"
cp m51_examples/collaborate/*.json "$TMPDIR/"
(
  set -e
  cd "$TMPDIR"
  "$P" -B -m m51_agent capture24 pack 24 >pack.log 2>&1
  "$P" -B -m m51_collaborate preview capture24/public/scene.json >preview.log 2>&1
  "$P" -B -m m51_collaborate_check >execute.log 2>&1
  M51_81="$PWD" M51_RESULT="$PWD" "$P" -B -m unittest -v test_m51_collaborate test_m51_search >tests.log 2>&1
)
~~~

新试验每次使用空目录。仅将 capture24/public/scene.json 给假设作者，收 hypothesis.json 后运行 preview，仅把 shortlist.json 给审查者，收 decision.json 后运行 check。勿暴露评测器、种子、审计和新观测。check 负责本地工位，方法端 execute 仅通过 JSONL 请求公开数据。它重算预演，除墙钟耗时外严格匹配完整公开列表，再比对实时公开首帧。保留 result.json 和两次曝光 top.json。单独的决定文件只有序号和理由，调用方须按轮隔离，无法从其文本自动认证作者或识别跨目录误投。

## #84 连续调用

~~~python
from m51_agent import packet
from m51_collaborate import propose, resolve

scene = packet(client.call("capabilities"), client.call("sense"))
p = propose(scene, panda, hypothesis)
# 保存 p.shortlist，交给独立审查者，保留原 p
result = resolve(client, p, decision)
~~~

每轮从新复位开始，支持同一 Python 进程多轮。保留原提案供执行前校验，勿修改其首帧、世界、候选或预测数组。两种桌面滑动摩擦系数须不同且在 [1e-5,10] 内，无量纲。rationale、reject_if 为作者文本，由审查者解释。objective 可选 sensitivity（#74 编码器噪声归一化响应）或 disagreement（#77 可见高度分歧，s⁻¹）。同时记录两项，#80 choose 在可行项取指定最大值，顶层 index 仅为推荐。rows 从 0 起，保留失败、轨迹、诊断和墙钟成本。decision 必须含 index 和非空 reason。null 不发指令，非法或失败行拒绝。中断查看 failure，勿重发。执行成功返回 top、回执、误差及 updated_mu，供调用方保留或另起试验。

## 实测

用公开帧 0 建场，比较 μ=0.2 与 0.65，历史残差初值 0，深度噪声 1 mm。按 +y、+x、−x、−y 预演，得分依次 1.3687、未通过安全检查、7.3291、1.5437 s⁻¹。原审查轮四项共 46.26 s，执行前复核 39.34 s。审查选择 2，预计顶视高度 RMS 差 42.04 mm，接触切换使局部线性诊断失效。L1 位置 m，四元数 wxyz，关节 rad，每帧 1 ms，四包回执末帧 1800、3600、5200、5600，用满本轮 5600 帧。会话关闭后仅评测端查 end_exploration 得 1163 个接触帧，预演接触为模型预测。

5200 帧两成员与观测的共同可见高度 RMS 为 24.633、46.554 mm，更新保留 base。5600 帧为 26.745、47.863 mm，基准改善 0 mm。后一次曝光仍属同一动作。遮挡、配准误差与 Mac ARB_clip_control 缺失均可能影响深度。单次试验不能说明真实摩擦恢复、留出收益或跨对象泛化。

合并后用同一首帧与作者文件复跑。新增首帧摘要与原执行记录一致，去掉墙钟字段和新增摘要后，公开列表逐项一致。预演 90.21 s，复核 111.23 s，执行 6.40 s。实际指令、回执、接触帧数和选择相同。5200 帧 RMS 为 24.682、46.565 mm，5600 帧为 26.664、47.811 mm。两轮观测误差略有波动，原因未分离。
