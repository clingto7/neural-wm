# M4.20 · PIN-WM Push-T 辨识复核（#41）

验证范围是原生环境下的视觉物性辨识与冻结重放。按 [PIN-WM](https://arxiv.org/abs/2504.16693) 的[公开实现](https://github.com/XuAdventurer/PIN-WM/tree/99d3fde5d233aeffabfa287f94831cf7c7afee64)提供的可微模拟器、2DGS 和渲染损失执行。使用已知网格、初态、相机和工具控制规律。与 M4 未知对象、无复位探索、视觉策略部署分开报告。共同工位适配见 #43，数字近亲和策略训练见 #42。

## 版本与计算边界

- 本机独立仓库 `~/ws/pin-wm-repro`，上游基准 99d3fde，复现分支 repro/push-t。radar 上的 `~/ws/pin-wm-runs/round2-run` 的 fit 和 evaluate 日志记录 0949819f36710b539348e26627c6dee9089fab0d。当前 4145d18 仅追加检查器。用本机该仓库的 git diff 99d3fde..0949819 可核对本地补实现，包括无窗口采集、可配置路径、配对训练、参数封存与留出动作回放。论文完整训练与部署结果不在本记录中。
- 服务器现存 `~/ws/pin-wm-runs/full/2dgs/logs/2026-12-20_09-37-00/point_cloud/iteration_30000/point_cloud.ply` 的 SHA-256 为 `f81bac82b5599871236ec88abc32e20872bf28fc9e9dbde2e2fb37d7d3a96fbe`。历史进程的精确依赖版本与加载文件绑定未重新确认。本轮仅在 Mac 复算 JSON 归档，未重训、重渲染或重新生成盲测。记录的 RGB 摘要来自 fit，未以像素重算。
- 对象为 cube_t。PyBullet 参考轨迹与可微模拟均采用 240 Hz，图像 800×800、24 Hz。坐标单位 m，位姿为 xyz + xyzw，最后时间为 −1/24 s 的背景图不计入动态序列。推杆从 (0.05, 0.05, 0.05) 出发，以目标与当前位置的 XY 差乘 5 控制水平速度，每帧推进 10 步。
- 初值种子 0、1、2。每次 64 次更新，每次使用帧 0–11 的 RGB。single 只用 A (−0.006, 0.04)，repeat 交替 A 与其独立重复采集（前 12 帧像素摘要相同），paired 交替 A 与 B (0.05, −0.025)。优化器沿用复现脚本的分组与学习率。冻结后打分 left (−0.011, 0.062)、diagonal (0.006, 0.016)、down (0.05, −0.015)、oblique (0.042, −0.034) 的帧 0–31。未用留出位姿优化参数。
- 保留平面、物体、工具三组原始和激活参数。质量下界 0.1 kg，对角惯量下界 0.001 kg·m²，摩擦与恢复系数经 sigmoid，接触对按双方系数乘积计算。脚本不使用单参数真值固定诊断。跨引擎迁移前仍需检验惯量可实现性和接触响应。

## 本机离线复核

在本实验目录执行。输入为评测者私有，含参考轨迹，禁止传给被测 Agent。每个种子和动作分别计算 32 帧位置 RMSE、最短旋转角平均误差和末帧位置误差，再对每组 12 条轨迹等权平均。输出 JSON 包含所有材料、接触对、逐帧误差、训练损失和文件摘要。用原始轨迹和冻结状态可进一步复查残差。

~~~sh
q="$HOME/Documents/tmp/neural-wm-active-real2sim/pin41"
python3 -B -m unittest test_pinwm_eval
python3 -B pinwm_eval.py "$q/round2-run" 535ef76e34b22f31812b491d5f963f2c4e1af9f7daa66d75c1168ad761dead3b > "$q/audit.json"
~~~

2026-12-24 核对 81 个输入文件。对相对路径到 SHA-256 的排序 JSON 映射取 SHA-256 为 `33e475ea7a281db08da268fbca2d8811f75cd6396a44aa28b19b989e037f1d77`。本次归档摘要为事后固定，仅用于复核一致性，不能独立证明历史封存时间。

| 组 | 位置 RMSE (mm) | 角度 MAE (°) | 末帧位置 (mm) |
|---|---:|---:|---:|
| single | 10.3012 | 5.2603 | 12.3754 |
| repeat | 10.5891 | 5.4942 | 12.7010 |
| paired | 9.4419 | 5.0727 | 11.3876 |

种子 2 的 paired 位置 RMSE 达 14.4330 mm，差于 repeat 的 11.9305 mm。三个种子和同一已知物体不足以证明策略收益或稳定优势。该组后续按开发回归使用。

## 新运行

使用已审版本和独立 CUDA 环境，在 PIN-WM 复现仓库根执行。P 指项目环境 Python，D 为获准的新空运行目录，PIN_MODEL 为固定 2DGS 模型目录（包含 point_cloud）。记录 Git 版本、环境清单、硬件与实际权重摘要。若缺权重，先用 collect_2dgs_data 和 train_2dgs 生成新版本并单独标记。避免混用其他运行目录或遗留预测。

~~~sh
set -eu
: "${P:?}" "${D:?}" "${PIN_MODEL:?}"
export PIN_MODEL PYTHONDONTWRITEBYTECODE=1
git rev-parse HEAD
mkdir "$D/paired"
"$P" -m scripts.collect_video_data --data-path "$D/train" --frames 32 --no-vis
"$P" -m scripts.paired_push fit "$D/paired"
sha256sum "$D/paired/sealed.json"
~~~

先将摘要独立留存，再由评测者执行下列命令。R 为神经世界模型实验目录，SEAL 为上一步留存的摘要。

~~~sh
"$P" -m scripts.paired_push evaluate "$D/paired"
"$P" -B "$R/pinwm_eval.py" "$D/paired" "$SEAL" > "$D/audit.json"
~~~

## M4.21 · 独立 RGB PPO 补实现（#42）

[论文 v2](https://arxiv.org/pdf/2504.16693v2) 式 12、IV.A、附录 A 规定以辨识值为中心做 ±10% 均匀扰动，对每个高斯单独扰动球谐参数。32 个独立 Bullet 世界共享 PPO，逐回合重新采样初态和近亲。输入只有 RGB，奖励为负平移距离减旋转距离，Push 评测 100 个回合，每回合最多 100 步。论文按成功率趋稳停止。公开仓库 99d3fde 未提供这套训练程序。

本地实验是原生环境下的补实现。使用复现仓库 4145d18 的平面、双移动关节推杆和 T 形物体 URDF。训练只读 #41 的 0-single/end.json（固定第一组种子和首条推动），SHA-256 为 45ff572b2c8940d921c370f18404177a320caef6979b966e81f86edd319c5897。禁止将评测汇总、参考位姿或留出轨迹传入训练。训练使用 source 物体，替换质量、对角惯量及三方材料摩擦和恢复系数，各分量独立扰动。推杆和地面惯性沿用资产。部署使用独立加载的 target 物体，目标域奖励和终止判据仅供此原生环境的离线测试。接入共同工位须换用公开接口和私有评测协议。

实现差异及开发约定：

- Bullet TinyRenderer 输出 48×48 RGB，沿用采集相机。当前以物体颜色扰动近似视觉差异，没有实现 2DGS 逐高斯 SH 扰动，不能当作完整 PADC 复现。
- 目标固定在 (−45, −25) mm，朝向 0。XY 初态在 ±8 mm、偏航在 ±0.1 rad 内独立均匀采样，拒绝与工具间隙小于 0.2 mm 的初态。每步每轴最多平移 10 mm，工作区每轴 ±150 mm，24 Hz、每步 10 个物理子步。平移欧氏距离用 m，偏航绝对误差用 rad。成功条件为同时小于 15 mm 和 0.15 rad。这些数值是本地开发配置。
- 4 个串行向量环境，CPU 单线程，Stable Baselines3 CnnPolicy，学习率 0.0003，64 步采样，batch 64，每次更新 4 轮。仅运行 32 次更新，未达到收敛验收。保留所有结果，禁止与论文表 I 数字等同比较。
- 首次尝试遇到 PyBullet 图像一维返回，已显式还原 RGBA。另一次 512 步预跑发现部分初态有穿透，已弃作正式对照。旧日志位于临时根目录 pin42smoke.log 和 pin42b.log。

在实验目录执行。以下命令使用独立环境与新目录。曲线和部分采样参数保存在 curve.jsonl，模型与配置摘要见 manifest.json，部署日志含每一步动作、评测位姿和终止标志。相同种子下配对比较冻结 PPO 均值动作与零动作，另做随机动作诊断。

~~~sh
export D="$HOME/Documents/tmp/neural-wm-active-real2sim"
export PIN_ASSETS="$HOME/ws/pin-wm-repro/envs/asset"
export MPLCONFIGDIR="$D/pin42-mpl"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
X="$D/pin42env/bin/python"
# 仅首次准备独立环境
uv venv --python 3.11 "$D/pin42env"
uv pip install --python "$X" numpy==1.26.4 torch==2.15.0 pybullet==3.2.7 stable-baselines3==2.7.1 gymnasium==1.2.3
"$X" -B -m unittest test_pinwm_ppo
R="$D/pin42c"
"$X" -B pinwm_ppo.py "$PIN_ASSETS" "$R" train "$D/pin41/round2-run/0-single/end.json" --envs 4 --updates 32
"$X" -B pinwm_ppo.py "$PIN_ASSETS" "$R" evaluate --episodes 100
"$X" -B pinwm_ppo.py "$PIN_ASSETS" "$R" evaluate --episodes 100 --sampled
~~~

2026-12-24 开发记录，训练种子 42，8192 步，训练 26.68 秒，90 个已结束训练回合中成功 13 次。冻结包摘要 6488cae485d491e863a0c58649d81cf2d0a8682548c89f06ddfe227e2c6d187f。评测种子 10000–10099，两个部署日志分别以 summary 独立检查配对、包摘要、步数和阈值。随机采样诊断在观察到确定性策略失败后追加，属于开发诊断。

| 策略 | 成功数 / 100 | 平均步数（含失败） | 终点距离均值 (mm) | 终点角误差均值 (rad) |
|---|---:|---:|---:|---:|
| 零动作 | 0 | 100 | 49.726 | 0.04617 |
| PPO 确定性 | 0 | 100 | 49.728 | 0.04633 |
| 均匀随机 | 12 | 91.44 | 41.977 | 0.41824 |
| PPO 采样 | 0 | 100 | 46.797 | 0.15433 |

本次仅证明训练、导出和部署可运行。确定性均值动作在首个样例移向目标反方向，最终误差与零动作近似，采样亦未带来成功。后续需检验奖励尺度和训练收敛性，补齐渲染路径，使用新划分重新评测。

### 控制变量实验与改进奖励

同一套原生配置，分别开关物性扰动和颜色扰动，随机数消耗及首个初态保持一致。每回合结束自动重置，策略不同会改变每次更新所见的回合数。用 d 表示位置误差（米）、a 表示角误差（弧度）、S 表示当步成功指示量。以 C = d / 0.05 + 0.3 a 作尺度调整。paper 继续使用 −d − a，balanced 为 −C + 5S，progress 为 10(C上一步 − C当前) + 5S。后两项及动作初始对数标准差调整属于本地改动。训练奖励需要模拟器内部状态，冻结策略只接收 RGB。这些实验均未访问共同工位数据。

运行上一节的环境变量导出，使用空的输出路径。下表先在种子 20000–20019 上进行开发比较，每行独立训练 8192 步，训练种子相同。零动作 0/20，平均终点误差 48.804 mm、0.05015 rad。训练列为探索策略成功数与已结束回合数，部署列为冻结确定性策略成功数。所有误差均包含失败。

| 奖励 | 物性 | 颜色 | log σ 初值 | 训练 | 部署 /20 | mm | rad |
|---|---|---|---:|---|---:|---:|---:|
| paper | 无 | 无 | 0 | 26/103 | 0 | 41.67 | 1.364 |
| paper | 有 | 有 | 0 | 13/90 | 0 | 48.81 | 0.050 |
| balanced | 无 | 无 | 0 | 8/88 | 0 | 27.30 | 0.783 |
| balanced | 有 | 无 | 0 | 28/106 | 0 | 36.66 | 0.772 |
| balanced | 无 | 有 | 0 | 2/82 | 0 | 48.67 | 0.051 |
| balanced | 有 | 有 | 0 | 0/80 | 0 | 48.81 | 0.050 |
| progress | 有 | 有 | 0 | 22/97 | 4 | 45.57 | 0.661 |
| progress | 有 | 有 | −1.5 | 39/105 | 17 | 13.33 | 0.095 |

~~~sh
fit_actor() {
  r="$D/pin42-$1"
  "$X" -B pinwm_ppo.py "$PIN_ASSETS" "$r" train "$D/pin41/round2-run/0-single/end.json" \
    --seed 42 --envs 4 --updates 32 --reward "$2" --delta "$3" --color-delta "$4" --log-std "$5"
  "$X" -B pinwm_ppo.py "$PIN_ASSETS" "$r" evaluate --seed 20000 --episodes 20
}
fit_actor paper-none paper 0 0 0
fit_actor paper-both paper .1 .1 0
fit_actor balanced-none balanced 0 0 0
fit_actor balanced-physics balanced .1 0 0
fit_actor balanced-visual balanced 0 .1 0
fit_actor balanced-both balanced .1 .1 0
fit_actor progress-0 progress .1 .1 0
fit_actor progress--1.5 progress .1 .1 -1.5
for name in paper-both progress-0 progress--1.5; do
  "$X" -B pinwm_ppo.py "$PIN_ASSETS" "$D/pin42-$name" evaluate --seed 30000 --episodes 100
done
~~~

另用种子 30000–30099 比较三个冻结双扰动模型。初始动作噪声标准差从 1 降到 exp(−1.5) 约 0.223。三个模型的原生留出集结果如下。

| 配置 | 成功数 /100 | 平均步数 | mm | rad |
|---|---:|---:|---:|---:|
| 零动作 | 0 | 100 | 49.232 | 0.04994 |
| paper | 0 | 100 | 49.235 | 0.05005 |
| progress | 26 | 76.58 | 40.734 | 0.67579 |
| progress，低动作方差 | 96 | 34.26 | 13.558 | 0.08025 |

低方差模型 SHA-256 为 0598a979048cd2c4ccfc6cb0e4ea3e51a185928c2f559dee29754aeeaf8bfbb7。新种子仍来自相同且很窄的初态分布，固定资产和目标允许近似开环解。以上仅为单个训练种子的开发结论，尚不能说明视觉闭环能力、扰动的独立收益、跨目标泛化或论文结果复现。

## M4.22 · 共同工位移植（#43）

**独立辨识和训练**。Mac B 档 16 秒探索上限，seed 22 的独立开发会话执行一次偏心正推（6.7 s）。只用公开顶视 160×160 RGB-D、标定和 100 Hz FK。pinwm_probe 录制 4 个回复，SHA-256 为 48a745f1ca0db702efdf10f7867ce8e9048d53a4acdc975aa3b7c1f164e0adda。该开发会话在采集后关闭，另用冻结快照进入配对部署会话。没有用本项目的拟合器、参考资产、评测分数或 #41 的原生参数。

- 先验为直立红色 T、青色标记、平面台面、初始偏航近零。首帧深度投影估计宽、长、厚、竖杆宽、横杆宽分别为 193.26、189.11、35.64、47.30、43.16 mm。合成两个 Bullet 盒体，推头用半径 13 mm、高 36 mm 的运动学圆柱。质量固定 220 g，物体摩擦固定 1，恢复系数 0。对质心 xy、桌面与推头摩擦做 54 组搜索，重放测得的工具轨迹，步长 5 ms。工具高于 140 mm 时用红色点云质心作视觉损失。帧时刻为 0.1–1.1 和 4.8–6.7 秒，每 0.1 秒一帧。最低误差参数为 (0,0) m、0.25 和 0.65，平均误差 14.26 mm，末帧 4.01 mm。遮挡和噪声会偏移质心，次优结果仅差 0.23 mm。仅说明拟合，不能据此认定真实材料参数。
- 从该快照逐回合独立扰动物性 ±10%，用输入层的质心误差近似视觉噪声，物体和目标分别加 3 和 8 mm 标准差的高斯噪声。用双隐藏层 MLP PPO 学习单推的侧移和行程。训练特征为合成的相对 xy，部署由 RGB 质心和标定得到，未使用深度或末端真值。目标朝向没有进入网络，奖励是 −d / 0.04 − |yaw|。L1 接近、落下、推动、提起和返回共 8 s。该版本属独立适配，未实现 PIN-WM 的逐高斯损失、完整物性辨识和逐帧视觉 PPO。PyBullet 训练省略机械臂和上升段动力学。部署使用公开 Panda L1，物理时钟持续运行。
- seed 42，2048 回合，48.51 s，前后各 256 回合平均终点距离 36.70 和 32.66 mm。NumPy 导出通过 64 个合成输入与 SB3 的一致性测试。快照 SHA-256 为 c7aa1b39754260aff0007ce4db8b8c13ce4d69853b0655da46494c4ffc74146d。冻结包为 4f358f7156eced7564b0eb5711862d26e4c7d7e0f0e155315dca87e8233345bd。重新运行的耗时、归档摘要和时钟噪声可变。

**直接迁移诊断**。另将原生 PPO 的均值网络导出，32 个合成输入与 SB3 的动作偏差小于 1e-5。按初始红色和青色中心的相对方向旋转相机平面及动作坐标，把顶视 RGB 重采样为 48×48。保持每次动作 4 步，共 6 次，单次每轴最多 40 mm。该路径没有共同工位辨识。pin43-shift 首次尝试 24 次往返，首例超时。pin43-paper 仍用全量样本回复，区域第 2 例超时，其余正常停止，六例均无接触。pin43-progress 使用最新样本回复，三例有接触。二者通信负担不同。

与 [MPC 开发对照](M4_MPC.md) 逐例核对种子 24、B 档、每次 16 秒、K=2、初态、目标与任务。两任务各 3 例，无重试。连续误差为 1 减去 Pose IoU 或 Region 覆盖率。首次成功率按全部 3 例计。

| 配置 | Pose 成功 | Pose 平均误差 | Region 成功 | Region 平均误差 |
|---|---:|---:|---:|---:|
| 原生 paper 权重 | 0/3 | 93.23% | 0/3 | 41.00% |
| 原生 progress 低方差权重 | 0/3 | 91.80% | 0/3 | 39.36% |
| 共同工位辨识 + PPO | 0/3 | 73.38% | 1/3 | 10.40% |
| 多步 MPC | 0/3 | 54.16% | 2/3 | 4.70% |

重新辨识版本逐例重叠为 Pose (0.407, 0.136, 0.255)，Region (0.9998, 0.836, 0.852)。六例均正常停止，8.337–8.792 s，接触 1.235–1.265 s。失败均未达到阈值。原生 96/100 的冻结模型经最小移植后为 0/6，两套任务与分布不同。共同工位辨识版本同时改变了动作、观测和模型，不能单独归因于辨识。这是开发对照，未在正式隐藏任务上评测。

沿用上文 X 和 D，M 使用 M4 环境。需在空输出路径上运行。pinwm_pair 在部署结束后读取私有日志，仅用于开发复核。

~~~sh
M="$D/m4-env/bin/python"
PANDA="$HOME/ws/asid/env/robot/inverse_kinematics/franka/panda.xml"
"$X" -B -m unittest test_pinwm_bridge test_pinwm_ppo test_pinwm_eval
"$M" -B pinwm_probe.py "$D/pin43-probe" "$PANDA"
"$X" -B pinwm_identify.py "$D/pin43-probe/public.jsonl" "$D/pin43-model.json"
"$X" -B pinwm_train.py "$D/pin43-model.json" "$D/pin43-fit"
"$M" -B pinwm_transfer.py "$D/pin43-fit" "$D/pin43-fitted" --panda "$PANDA"
"$X" -B pinwm_transfer.py "$D/pin42-progress--1.5" "$D/pin43-lowstd"
"$M" -B pinwm_transfer.py "$D/pin43-lowstd" "$D/pin43-progress" --panda "$PANDA"
for name in pin43-fitted pin43-progress pin43-paper; do
  "$M" -B pinwm_pair.py "$D/$name" pose "$D/mpc.D6Zmdp/run"
  "$M" -B pinwm_pair.py "$D/$name" region "$D/mpc.0IkDXt/run"
done
~~~

原生 paper 的历史包在 pin43-paper/actor.zip。按上文替换为 pin42-paper-both 可重建最新样本回复的变体。

### 单会话入口

在 M4 运行时调用 `pinwm_system.method(client, panda, out, python, cases, retries)`。out 为已有空目录，python 传入独立环境 `pin42env/bin/python` 原路径，保留虚拟环境的符号链接。panda 参数仅为接口一致，方法只通过客户端下达 L1 指令。外部 Python 子进程负责 Bullet 搜索和 PPO 训练，均限制到单线程，日志在 out 下。

同一客户端先探测，写出 public.jsonl、frozen.json，提交快照 SHA-256 后获取 brief.json。此后才训练，校验快照与训练副本一致，导出 package.zip 和 digest。先对每个实例各执行一次，若指定重试则按相同顺序对每个实例重试，始终沿用同一包。重试次数须小于工位 K。actions 只记录公开通信，方法不接收审计文件、初态表或结果。该入口不要求跨会话复用开发快照。维护者在服务退出后另行核验和计分。
