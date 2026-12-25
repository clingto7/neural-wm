# #86 冻结世界的动作排序

基于 research/m5-p1 e624cf0，M5.1 B，MuJoCo 4.1.0，Python 3.12。沿用 M5_STATION.md 的环境，从 experiments/active_real2sim 在有图形上下文的 Mac 运行。整个目录仅评测端持有。

~~~sh
set -e
R=$(mktemp -d "$D/p1-86/run.XXXXXX")
export PYTHONPATH="$PWD:$PYTHONPATH" TMPDIR="$R"
cd "$R"
"$P" -B -m m51_ranking paired "$M4_PANDA" >cli.log 2>&1
"$P" -B -m unittest test_m51_ranking >tests.log 2>&1
cat paired/private.json
~~~

#65 m5.1-dry-2 固定 SHA-256 9bbb40d11cf25c2f2f015fd1ea1802009cb6be4db3a34a6a3ee46d1fcd42bf48。notched-1 dev 24 和公开替身 unseen 91（几何种子 2⁶⁴ + 91），测量种子分别为 24、91。每对象从同一帧 0（真值 xy 和 yaw 为零）的 B 档顶视 RGB-D 和关节 rad 重建，#83 m51-freeze-1 按 0.25、0.40 kg 顺序冻结并核验。估计保留测量误差。仅评测端持有动作，先完成全部预演与选择，再运行 #65 replay。无未来编码器、奖励回传或包内程序执行。此处验证数据流，同账户无文件隔离。

每次复位执行 L1（m、wxyz，每帧 1 ms），取计划末帧两任务共用的物体投影。按 #65 顺序排除初态不同的 initial，索引从 0 开始。iid、direction、speed、region、continuous、miss、rejection 首段至 1500，末帧依次为 2800、2800、3300、2800、3800、2800、1501。miss 无接触仍计分，rejection 第二段被拒，停在 1500。预演和实际共用 m5_geometry.score，目标质心或方形中心 (0.045, 0.080) m，Pose 相对 +0.4 rad 的 IoU，Region 半宽 0.115 m 的覆盖率。固定诊断目标，无部署成功率含义。

#88 可在评测端调用 predict(m51_freeze.load(path, pin), commands_by_action)，传入同序指令列表，限 #67 帧零单层等高挤出。保存返回值后调用 compare(predictions, actual)，actual 含按相同顺序的 pose、region 收益数组。单任务可用 select 和 metrics。调用者负责跨批次动作顺序和初态一致。

收益无量纲，保留十位小数。预测并列选首项，实际并列最优均命中。Spearman 使用双方有效项的平均秩，常量或不足两对返回 null。无效用 null 表示。Regret 为所有实际有效项最大值减已选实际值，预测全失败或所选实际无效计零收益且未命中，不重选。实际全失败则三指标均 null。全零有效收益仍按并列处理。

| 对象 | 任务 | Spearman（0.25 / 0.40 kg） | 两者 Regret |
|---|---|---|---|
| dev | Pose | 0.485714 / 0.485714 | 0.085726 |
| dev | Region | 0.485714 / 0.485714 | 0.025343 |
| 替身 | Pose | −0.428571 / −0.371429 | 0.051362 |
| 替身 | Region | 0.463817 / 0.521794 | 0.022388 |

每行每世界 6 对有效，全部选 direction，两个世界各命中 0/4。iid 实际最优，替身 Region 的 speed 同为 1。替身 Pose 排序反向，改变质量未改变选择。仅公开开发样例，无法据此归因物性、证明泛化或支持真机决策。Mac 渲染器提示 ARB_clip_control 不可用，深度精度受限。
