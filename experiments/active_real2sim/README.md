# Active Real2Sim · Push-T v1

M0、M1 是历史回归和受控诊断，见 [ADR-0006](../../docs/adr/0006-active-real2sim.md)。当前开发计划遵循 [ADR-0007](../../docs/adr/0007-target-world-observations.md) 和 [GitHub Spec #6](https://github.com/clingto7/neural-wm/issues/6)。下表为验收目标，实测结果见文末。

## M2–M3 开发计划

统一从独立客户端使用公开目标世界协议验收。方法只能使用工位先验和传感器观测。评测端在运行结束后独立核对记录，评分不回传。M2 用简单程序验证流程，M3 在相同边界内检验新动作预测。

| 阶段 | 可演示的结果 | 验收证据 |
| --- | --- | --- |
| M2.1 | 外部进程观察、发送一次安全运动、重新观察 | 可复现会话、非法请求拒绝记录、公开字段检查 |
| M2.2 | 回放顶视与腕部 RGB-D 和编码器运动 | 同步视频、实测轨迹、理想与分级误差对照 |
| M2.3 | 客户端以关节和末端轨迹连续探测 | 自定义路径、无复位、统一安全限制与预算记录 |
| M2.4 | 无目标探索后揭示两类视觉任务，部署、失败、重试 | 事故与复位用例、首次和累计表现、私有评分与尝试记录对账 |
| M2.5 | 自由编程的独立 Agent 只经协议操作 | 隔离验证、工具和代码版本、过程回放 |
| M2.6 | 第二种独立方法不依赖本项目的辨识算法完成评测 | 可复现的接入示例、同条件运行记录 |
| M3.1 | 仅用公开多视角观测和工位先验建立可执行估计世界 | 配准叠图、碰撞代理及模拟视频，检查对象先验 |
| M3.2 | Agent 自定物性初值、范围和更新子集并模拟 | 参数快照、物理约束检查和引擎映射 |
| M3.3 | 重放实测运动，从轮廓再到轮廓加深度更新连续物性 | 梯度方向检查、遮挡处理、相同片段的损失对照 |
| M3.4 | 单一估计跨多次连续探测更新并用于下一次决策 | 每次更新前后模型、留出预测与失败记录 |
| M3.5 | 多初值拟合，比较相容解释及其预测分歧 | 弱信号和多解案例、敏感度诊断 |
| M3.6 | 独立 Agent 自主建场、辨识并选择后续动作 | 记录诊断依据，冻结后独立评估留出干预及成本 |

隔离通过前只用受控客户端。通过后由无内部上下文的独立 Agent 补测 M2.3，并在 M2.5、M3.1、M3.4、M3.6 留下独立试用记录。每轮固定版本、对象、划分、种子、帧号、时钟、单位和复现命令，区分传感器读数、方法推断和私有真值。保留未改善和中断的运行。

M3 初期固定两类几何。后续优先探索碰撞几何修正。专门的主动辨识算法是后续必做目标，正式策略训练、基线对照和真机接入另行排期。

## 复现

在本目录运行。轻量测试只依赖 NumPy。完整实验使用 Linux、Python 3.12、MuJoCo 和 mujoco-mjx 4.1.0、JAX 0.10.2、NumPy 2.4.6、SciPy 1.17.1、Torch 2.6.0、nvdiffrast 0.4.0。MJX 使用 CPU 双精度，MuJoCo 相机使用 EGL，视觉反传使用 CUDA。运行前确认已有环境和可用资源，选择已授权且不存在的输出目录。每次保留提交版本和原始输出。

```sh
python -B -m unittest -v test_protocol
export JAX_PLATFORMS=cpu MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# D 指向新的实验输出目录，python 指向已有实验环境。
mkdir "${D:?set D to a new run directory}" || exit 1
git rev-parse HEAD > "$D/revision"
python -Bu check.py --out "$D/dev" > "$D/replay.log" || exit 1
python -Bu calibrate.py > "$D/pose.log" || exit 1
python -Bu visual.py "$D/dev/straight.npz" > "$D/frozen.log" || exit 1
python -Bu score_visual.py "$D/frozen.log" > "$D/heldout.log"
```

## 交互和观测约定

- 单个自由刚体，橙色 T，由两块无重叠盒体组成，横杆 160 × 40 × 40 mm，竖杆 40 × 120 × 40 mm。桌面 z=0，物体局部原点为外接框中心。所有轨迹使用世界系，米、秒、千克，旋转为 wxyz。首版只改变桌面接触摩擦。竖直胶囊近似圆柱推杆，半径 12 mm，两平移关节，固定高度。两端均用相同的代理和显式接触对。
- 动作为推杆中心终点 x、y 和匀速指令段步数，其后保持终点。采集 240 Hz 共 240 步，包含初态 241 条遥测。command[i] 在 tick[i] 施加，xy[i]、velocity[i] 为该步执行前的实测值。固定姿态下平面位置足以确定推杆位姿。相机 30 Hz，步 0、8、…、240 共 31 帧，256 × 256 RGB。像素中心偏移 0.5，光轴朝前、图像 y 向下。K 和 camera_to_world 随视频保存。
- target.execute 只返回 Episode。复位由实验脚本控制，连续调用保留状态及绝对时钟。诊断与评估进程才可访问私有轨迹。当前隔离依赖进程分工和文件字段白名单，开放给任意 Agent 代码前仍需隔离目标世界进程与文件权限。
- Estimate.replay 每一步用遥测覆盖推杆位置与速度，沿用已知伺服律并保留推杆有限质量的接触响应。物体始终由估计端推进。measured=False 只重放指令。此实现仍依赖步内伺服模型。连续重放要传入上一段返回的估计状态。

## 校准与留出

- M0.1 使用 protocol.DEV 的正推、偏心推、斜推和静止。比较相同摩擦 0.25、错误摩擦 0.55 与仅指令重放。检查 RGB 归档、复位、连续时钟、漂移与运动响应。5 mm 和 2° 为当前开发回归阈值，取自初跑后的量级。
- M0.2 仅供调试。calibrate.py 用正推的 31 帧物体原点 xy 优化摩擦，起点 0.15、0.45，范围 0.05–0.65，最多 20 次函数评估。中心差分只核验导数。冻结后评测 TEST 两次推动。
- M0.3 的 visual.py 只读取公开正推 NPZ。首帧由标定、已知桌面和物体高度、颜色反差、几何面积中心及 1° 角度搜索估计初态。只渲染 T 的顶面，用 RGB 的红蓝通道差抑制背景和推杆。1、4、16 像素平均池化后计算多尺度均方差，借助 nvdiffrast 位姿梯度与 MJX 轨迹雅可比回传，按梯度符号回溯，最多 10 轮。未使用引擎掩码或物体位姿。已知水平支撑、静止初态、固定相机、几何和颜色均为显式先验。
- score_visual.py 在单独进程读取冻结的两个结果，再生成独立留出动作 right_fast 和 left_slow。每次从该次首帧重新配准。位置误差为 241 个时刻物体坐标系原点的三维欧氏距离 RMSE，单位 mm，旋转为四元数测地角 RMSE，单位度。contrast_mse 为 31 帧单尺度颜色反差均方差。留出动作不参与拟合或选步。观察过结果后视为回归数据。
- M0.4 计划在视觉监督下加入二维质心和增量更新。M0.5 计划在等交互预算下比较随机、几何瞄准、固定互补与预测分歧选推，分别报告有效接触率与留出预测。以上尚未实现。

## 2026-12-21 首轮开发检查

23cf5b8 采集与位姿调试，3300da2 视觉拟合与独立评测。相同摩擦下偏心推实测重放位置误差 1.71 mm，仅指令 2.05 mm，错误摩擦 19.29 mm。原生仿真最大穿透 3.31 mm。位姿调试两次都用满 20 次评估，终值 0.242、0.237。低初值的导数在扰动 1e-4 下与差分不符，在 1e-6 下相对误差小于 1e-6。尚需检查接触切换。

视觉初始配准 y 偏差约 0.98 mm。真实摩擦 0.25，两个初值共用一段视频。

| 动作 | 初值 | 终值 | 位置校准前后 mm | 旋转校准前后 ° |
|---|---:|---:|---:|---:|
| right_fast | 0.15 | 0.22 | 23.03 / 4.89 | 3.08 / 1.17 |
| right_fast | 0.45 | 0.25 | 18.29 / 5.69 | 8.12 / 0.55 |
| left_slow | 0.15 | 0.22 | 14.54 / 1.52 | 2.28 / 2.54 |
| left_slow | 0.45 | 0.25 | 10.96 / 3.30 | 2.14 / 1.63 |

四组位置与颜色反差误差均下降，一组旋转误差上升。只验证一个合成物体、一个物性世界的闭环。未验证真实视频、主动选推收益或真机迁移。

## M0.3 扰动与回放 v1

固定正推拟合。目标桌面接触摩擦依次为 0.25、0.18、0.38。每种物性各有两个静止初态（物体横移、偏航）为 (0 mm, 0°)、(6 mm, 8°)，按此顺序编号 0–5。拟合初值 0.15、0.45。冻结后各测两条新动作，east 为 (0.043 m, 0.030 m, 79 步)，west 为 (−0.032 m, 0.022 m, 112 步)。时钟、拍摄与误差定义同上。所有录像只在仿真中生成。

1. clean 使用原始视频。noise 将目标 RGB 乘 0.90，再按每通道标准差 8 加独立高斯噪声，四舍五入截断到 0–255。种子序列为 (20261221, 场景编号, 动作编号)，训练、east、west 对应 0、1、2。推杆遥测不变。
2. bias 在估计端首帧注册后加世界系 x 偏移 4 mm、偏航 3°。refine 沿用同一偏差，先用首帧顶面颜色反差优化平面初态，再冻结初态校准摩擦。所有条件都在每段留出动作开始时从首帧重新估计位姿。refine 是发现失败后追加的诊断，共用原测试数据，不视作独立盲测。
3. 服务端分进程运行。指定新的 D，不复用旧输出。沿用前文已有环境、CPU 线程和 EGL 设置。相机参数固定。拟合函数只接收公开片段、相机、视觉初态及估计器。私有真值用于评估和可视化。未实现针对任意代码的访问权限隔离。

```sh
for stage in capture fit evaluate repair recheck; do
  python -Bu sweep.py "$stage" "${D:?}" || exit 1
done
python -Bu trace_frames.py "$D"
python -Bu trace_frames.py "$D" --extra
python -Bu audit_visual.py "$D"
```

Mac 只需取回 D 根目录下的 jsonl 和演示 npz，排除 private-* 和 public 子目录。用 NumPy、Pillow、系统字体和 FFmpeg 生成慢放，输出目录需全新。viewer.py 将四段 H.264 视频、封面和统计嵌入单文件，并导出 96 条留出评分。

```sh
python3 -B movie.py "$D" "$D/movies"
python3 -B viewer.py "$D" "$HOME/Documents/report"
```

上排采用同一 MuJoCo 相机绘制目标和估计轨迹，估计物体运动来自 MJX，推杆用实测位置。下排为目标红蓝通道差与顶面投影的有符号残差。中段固定物理时刻，按接受顺序重放各步估计，损失取全片。首组展示场景 0，故障与修正展示事后选取的场景 5，均使用初值 0.45。回放慢放时保留 31 个相机帧，端点暂停。

| 条件 | 位置 RMSE 均值 mm，前 / 后 | 旋转 RMSE 均值 °，前 / 后 | 位置改善 | 摩擦 MAE |
|---|---:|---:|---:|---:|
| clean | 15.85 / 4.74 | 3.02 / 2.36 | 19/24 | 0.0150 |
| noise | 16.38 / 4.56 | 3.23 / 2.66 | 20/24 | 0.0171 |
| bias | 13.10 / 49.13 | 3.13 / 11.85 | 14/24 | 0.1256 |
| refine | 12.75 / 6.19 | 2.56 / 2.27 | 18/24 | 0.0338 |

a438493 首轮，bd978b0 追加配准修正，40b7e9a 梯度检查。每组 12 次拟合、24 条留出评分，初值和扰动共用录像。bias 有 6 次拟合触及下界 0.05，位置误差中位数为 6.64 mm，均值受滑出画面的失败轨迹影响。refine 同时改善测试初态和训练校准，不能把全部收益归给摩擦恢复。留出动作目标世界记录的最大穿透为 3.43 mm。

audit-v2.jsonl 在 48 个已记录的初始估计上检查梯度。物体原点轨迹对摩擦的导数在中心差分步长 1e-6、1e-4 下分别有 46、10 次相对误差小于 1%。沿 RGB 负梯度符号移动 0.0025，仅 31 次降低损失，24 次优于反向等步长。保留回溯与拒绝更新。GPU 重复配准存在微小差异，最大平移差约 0.0013 mm。后续重放训练片段固定为拟合记录中的位姿，独立记录重复配准差异。

## M0.4 v1 · 固定动作下的三参数增量辨识

实验版本 76fe13f，使用 Push-T v1 的几何、240 Hz 控制、30 Hz 视频、同一相机和第 0–30 帧。先验为 (0.30, 0, 0)，后两项是物体坐标系中相对于均匀 T 形质心的 x、y 偏移，单位 m。均匀质心在几何原点的 y 正方向约 25.71 mm。三个合成目标分别为 (0.25, 0.009, −0.012)、(0.37, −0.008, 0.013)、(0.21, 0, 0)。仅改变惯性坐标原点和桌面摩擦，总质量与关于质心的主惯量保持固定。MJX 更新自由关节的等效逆质量，独立检查与 MuJoCo 重算结果的一致性。

每次推动独立复位，顺序见 joint.py 的 TRAIN（三次固定推动）。每次输入当前 Episode 的公开 RGB、标定与推杆轨迹，使用 M0.3 的首帧视觉配准和颜色反差损失。只在全部快照冻结后生成 TEST 两个未参与辨识的动作。每个参数条件与留出动作组合等权，位置与旋转按完整 241 采样点评分。

- latest 只使用最新片段的 27 个候选损失。cumulative 只累加各候选历次损失，不需重放旧片段。候选为摩擦 0.16、0.30、0.44，横移 −10、0、10 mm，纵移 −15、0、15 mm 的笛卡尔积。分数没有概率校准。
- estimate 另保存已见片段的目标函数。比较上一估计与累积网格赢家，在较优起点做至多三次归一化梯度提议，回溯后只接受已见片段总损失下降的提议。它的回放与计算成本高于纯网格组。
- oracle_physics 只在评分进程提供物性真值，仍须视觉配准，不能视为误差下界。该组与 prior 均无校准。

沿用 M0.3 环境，D 为新目录。单元测试与汇总只需 NumPy。

```sh
python -B -m unittest -v test_protocol test_belief
python -Bu joint_check.py
for stage in capture fit evaluate; do
  python -Bu joint.py "$stage" "${D:?}" || exit 1
done
python -B joint_summary.py "$D"
```

| 方法 | 第一次位置 RMSE (mm) | 第二次 | 第三次 | 最终质心误差 (mm) |
|---|---:|---:|---:|---:|
| 最新片段网格 | 8.19 | 8.50 | 13.18 | 16.42 |
| 累积网格 | 8.19 | 5.32 | 5.32 | 9.96 |
| 累积与梯度细化 | 6.62 | 4.63 | 6.00 | 7.53 |

初始物性位置误差 11.68 mm，真值物性 7.40 mm。梯度细化第三轮的摩擦 MAE 为 0.0316，最终角度 RMSE 为 3.03°。零偏移目标最终误估约 16.4 mm 的 y 偏移。两种非零偏移的同物性正推，在原生与 MJX 之间仍有约 3.3–3.6 mm 误差，中心差分与自动微分也有明显分歧。首轮验证了增量流程，未证明可靠恢复所有参数或主动选推有效。相同数据后续视作开发回归集。

## M0.4 v2 配对回归与 M0.5 离线预演

保留 v1 数据、单位、时间戳、动作和已有划分。以下均为开发数据。三个世界共用同一外形，不能推断跨物体泛化。不得把重放过的两个 TEST 动作用于后续盲测。

- b32e25e 的 stability.py 对训练和评估分别切换初始配准（原始或首帧优化），在相同条件下比较 27 点网格、125 点网格、27 点网格加梯度细化。密网格在每轴旧刻度间插入中点。六条留出轨迹的平均位置误差在 27 点网格原配准下为 5.32 mm，在 125 点网格原配准下为 6.69 mm，质心误差分别为 9.96 和 4.98 mm。加密网格不保证轨迹预测更准。
- 64f7f97 的 repeat_fit.py 复用记录的首帧位姿再拟合两次。三次拟合的最终平均质心误差，原配准为 5.06、6.98、6.40 mm，优化配准为 2.57、6.54、4.70 mm。每次 27 点累积网格赢家相同。梯度细化路径仍有波动，尚未定位全部原因。
- 8cdbe6e 的 second_push.py 只比较已有两种第二推动作。第一推统一正推，首帧 RGB 配准后用 125 点网格累计损失。按初始全部候选或首推损失最小的八个候选，以指令开环预测 31 帧四个代理点的世界位置，计算这些位置对候选均值的均方根偏差，选择较大者。候选集是启发式近似，不是校准后的后验。规划函数不读取未来推杆遥测。先固定三个选择，再独立重放两种实际分支，重新拟合后评分。随机对照为两种动作等概率的精确期望。两动作方向、长度与速度同时不同。
- 初始候选全部选右，更新后分别选右、左、右。第三轮只作为 M0.4 数据，未用于第二推决策。一次正推位置 RMSE 均值为 8.14 mm。第二推固定右、固定左、均匀随机、自适应分别为 5.32、6.24、5.78、6.24 mm，质心误差分别为 10.94、4.98、7.96、4.98 mm。只有世界 1 的左右选择产生不同参数赢家。预演只说明机制可运行，尚未显示自适应优于固定动作。

沿用 M0.3 环境。V1 指向 joint.py 的既有输出，V2 和 PILOT 分别指定未使用的新目录。任务失败时检查输出，避免覆盖已有快照。

```sh
python -B -m unittest discover
python -Bu stability.py fit "$V1" "$V2"
python -Bu stability.py evaluate "$V1" "$V2"
python -Bu repeat_fit.py "$V1/public" "$V2"
python -B stability_summary.py "$V2"
for stage in plan fit evaluate; do
  python -Bu second_push.py "$stage" "$V1" "$PILOT" || exit 1
done
python -B second_summary.py "$PILOT"
```

## M0.5 · m05-budget-v1

数据格式 push-t-v1，已知 T 几何，单相机。6 个独立设置按左右镜像配成 3 对，依次为 (μ, dx mm, dy mm) = (0.19, ±7, 11)、(0.28, ±3, −12)、(0.41, ±9, −4)。共用一个初态和推杆起点 (0, −145) mm，每次完整复位。每个设置录制 5 条可复用的候选视频，每条分支只消耗所选的 1、2、3 条。预算是模拟一次策略执行所需的尝试次数，采集整个库共花 30 次，另有 24 次独立评分。

首推沿 +y，动作 1–4 的终点 x 依次为 +35、−35、+68、−68 mm。指令行程均为 190 mm、96 tick，之后保持。实际行程和接触点由动力学决定。固定序列为 0→1→4。随机基线对 4×3 个不放回序列等权平均。先验分歧始终使用全部 125 个假设，主动分歧使用已选视频累积 RGB 损失最小的 8 个假设。二者用指令展开预测，计算 T 形四角在帧 0–30（240 Hz 下每 8 tick 一帧）的 RMS 分歧，取未执行动作中最大者。所有分支共用首帧配准，按各自观测的累积损失取单个最优模型，无梯度细化。

冻结 fits.jsonl 后，独立评分 4 个新动作 (x mm, y mm, tick) = (±24, 33, 82)、(±56, 39, 110)。仅用初帧配准与推杆实测轨迹回放，物体真值仅评分可见。位置为刚体原点三维距离，角度为四元数相对旋转角，分别对 tick 0–240 求 RMSE，再等权平均动作、分支和设置。位置与角度分别报告。此协议不测连续多推动作、控制器开环误差或真机迁移。

在本目录用已有 MJX、Torch 和 nvdiffrast 环境运行，OUT 须为新目录。汇总仅需 NumPy，可在本地对两份 JSONL 运行。

```sh
export MAX_JOBS=2 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
OUT=../../../m05-budget-v1
for stage in capture fit evaluate; do
  taskset -c 0-3 ~/ws/.venvs/mesh/bin/python -Bu exploration.py "$stage" "$OUT" || exit 1
done
python3 -B exploration_summary.py "$OUT"
```

首轮结果（每格为 mm / °）

| 方法 | 1 推 | 2 推 | 3 推 |
| --- | --- | --- | --- |
| 固定 014 | 7.728 / 3.295 | 6.169 / 3.991 | 7.896 / 3.986 |
| 随机期望 | 7.728 / 3.295 | 7.688 / 3.630 | 7.164 / 3.066 |
| 先验分歧 | 7.728 / 3.295 | 9.793 / 2.890 | 8.395 / 2.986 |
| 主动分歧 | 7.728 / 3.295 | 9.807 / 3.146 | 7.042 / 2.992 |

三推后主动在位置和角度上各有 3/6 个设置优于随机期望。事后检查随机库中的 6 种动作对，同一对调换顺序的最终指标一致。固定 012 得到 4.873 mm / 2.718°，该序列经本轮评分筛选，仅作开发诊断。后续须在全新设置上独立比较。当前没有稳定的主动优势证据。

### m05-budget-v2 · 预先固定的复测协议

仅替换目标物性，保持 v1 四个留出动作、辨识网格和动作集合不变。六对镜像设置 (μ, |dx| mm, dy mm) 为 (0.18,4,−9)、(0.22,8,6)、(0.26,6,14)、(0.32,9,−13)、(0.36,2,3)、(0.42,7,−2)。固定 012 直接取穷举库中对应分支，比较原固定 014、随机期望、先验和主动。按物体分别计算 4 个留出动作的平均误差，事后分别取位置、旋转最优的动作对，报告与全局最优固定对的差距。两项极值可能来自不同序列。第二推和第三推均在主动方法实际前缀下比较各候选的预测分歧与留出误差下降，逐设置报告排序一致性，平局单列。所有事后诊断均不参与选推。

复测命令沿用上文环境变量，在同一目录运行。

```sh
OUT=../../../m05-budget-v2
for stage in capture fit evaluate; do
  taskset -c 0-3 ~/ws/.venvs/mesh/bin/python -Bu exploration.py "$stage" "$OUT" --version v2 || exit 1
done
python3 -B exploration_summary.py "$OUT" v2
```

排序检查按每个前缀内两两比较候选。若分歧较大的动作带来的误差下降也较大，记为一致，反之为相反，任一相等记平局。第二推每组有 6 对比较，第三推有 3 对。第三推的随机参照条件为已经执行了相同的前两推。比较共享前缀，镜像也共享物性，计数仅作描述。

v2 结果，单位 mm / °。首推共用 6.392 / 3.055。

| 方法 | 2 推 | 3 推 |
| --- | --- | --- |
| 预先固定 012 | 5.235 / 2.843 | 5.213 / 3.001 |
| 原固定 014 | 5.235 / 2.843 | 5.754 / 2.659 |
| 随机期望 | 6.356 / 3.049 | 6.240 / 3.019 |
| 先验分歧 | 7.222 / 3.552 | 7.907 / 3.766 |
| 主动分歧 | 5.397 / 2.694 | 5.530 / 3.023 |

三推后主动和 012 有 7/12 组选中相同模型。仅 2/12 组存在同时严格改善 012 两项指标的动作对。逐物体事后取最小值，位置从全局最佳固定 012 的 5.213 降至 4.627 mm，旋转从全局最佳固定 014 的 2.659 降至 2.274°。仅限当前动作库、拟合器与首推。

第二推排序一致 / 相反 / 平局为位置 34/25/13，旋转 33/26/13。第三推两者均为 8/13/15。相同前缀下主动相对随机的误差降低量分别为第二推 0.959 mm、0.354°，第三推 0.354 mm、−0.008°。第二推位置收益在 v1 为 −2.119 mm，方向不稳定。以上是小规模开发诊断。

## M1 首次任务执行 · m1-push-v1

复用 m05-budget-v2 的 12 组开发对象和 RGB 首帧配准。程序策略仅从 fits.jsonl 取初态与所选分支的模型，不读留出评分或私有参数。未校准使用 (0.30,0,0)，不消耗辨识推动。固定 012 和主动各消耗 3 推。每种模型在估计世界里从同一初态预测 42 种单推指令，终点 x ∈ {0, ±20, ±40, ±60} mm、y ∈ {10,30,50} mm，时长 80 或 112 tick。目标改变时复用预测，按位置、朝向误差分别除以容差后的平方和最小选指令。

在独立 MJX 参考 T (0.33,0,0) 用 push_task.REFERENCE 中 6 条不同于候选的指令生成固定目标，仅将终点 (x,y,yaw) 提供给策略。先写完 plans.jsonl，随后在 MuJoCo 中逐项复位、执行原始指令，目标世界的物体真值仅用于离线评分。240 Hz，终点 tick 240。刚体原点平面距离 ≤15 mm 且最短偏航角差 ≤10° 记成功。阈值为运行前选定的开发默认值。精确复位、已知几何、开环单推，不保证每个目标对每个对象都可达。此处未增加探索动作，扩展的是任务指令库。

复用 M0.5 环境变量与目录结构，运行如下命令。

```sh
OUT=../../../m1-push-v1
for stage in plan execute summary; do
  taskset -c 0-3 ~/ws/.venvs/mesh/bin/python -Bu push_task.py "$stage" "$OUT" --source ../../../m05-budget-v2 || exit 1
done
```

| 校准 | 估计世界预计成功 | 目标世界成功 | 平均终点距离 mm | 平均角差 ° |
| --- | --- | --- | --- | --- |
| 无 | 72/72 | 25/72 | 17.13 | 9.26 |
| 固定 012 | 58/72 | 55/72 | 10.33 | 5.26 |
| 主动 | 59/72 | 50/72 | 10.52 | 6.03 |

216 条目标执行记录逐项匹配冻结计划。此开发集支持校准有助于单推任务的初步判断，未体现主动选推优于固定序列。72 次来自 12 个重复使用的物体设置，不能当作 72 个独立物体。尚未测量真实机器人迁移。

## M1.2 · m12-multi-v1

已知几何 T 和 L，L 将横杆沿局部 x 平移 +60 mm，竖杆不动，截面、质量和高度不变。几何同步进入碰撞、惯量、视觉配准、顶面渲染与分歧计算。每形状两组 (μ, dx mm, dy mm) = (0.22,8,6)、(0.36,−2,3)，复用开发物性。push-t-v1，采集 tick 0–240 每 8 tick 一帧。起点在下、上、左三侧距原点 145 mm，局部推动方向分别旋转 0、180、−90°。每次复位。

探索 0–4 依次为下直推、上直推、左直推、上偏 +35 mm、左偏 −35 mm（局部横向），行程 190 mm、96 tick。固定 012 和主动分歧各用 3 推，未校准仅共用初帧视觉配准。各侧用当地坐标的 M1.1 指令库 42 选 1，目标取同形状参考模型的 REFERENCE[2:4]，先冻结后执行。每种方法 2 形状 × 2 物性 × 3 侧 × 2 目标，沿用 15 mm 和 10° 联合阈值。

| 形状 | 未校准 | 固定 | 主动 |
| --- | --- | --- | --- |
| T | 8/12 | 8/12 | 9/12 |
| L | 8/12 | 9/12 | 10/12 |

## M1.3 · m13-feedback-v1

沿用上述 4 个对象各自的主动辨识结果。每个对象两个参考目标，参考模型用两条连续指令生成终点。任务初始只复位一次，第一推到 (0,−20) mm、82 tick，保持至 tick 240。用末帧 RGB 重新配准，结合推杆遥测位置，从 30 条候选中选第二推，目标世界连续运行到 tick 480。程序检查两段 tick、推杆及目标物体接缝状态，真值仅用于检查与评分。估计端在接缝假设静止，物性不更新。每次任务有一次中途视觉反馈，探索采集仍独立复位。

沿用 M0.5 环境变量，按顺序运行。

```sh
OUT=../../../m12-multi-v1
for stage in capture plan execute summary; do
  taskset -c 0-3 ~/ws/.venvs/mesh/bin/python -Bu multi_push.py "$stage" "$OUT" || exit 1
done
taskset -c 0-3 ~/ws/.venvs/mesh/bin/python -Bu continuous_push.py "$OUT" ../../../m13-feedback-v1
```

8 次连续执行均通过接缝检查。T 成功 2/4，平均终点误差 23.95 mm、9.54°，两次失败均在第一组物性。L 成功 4/4，平均 5.94 mm、0.94°。中途视觉位置误差均值为 T 0.08 mm、L 0.03 mm。合成环境小样本仅检验接口，未比较无中途反馈对照。

## M1.4 · m14-rgbd-v1

本轮先验证合成三视角 RGB-D → 显式建模 → 视觉辨识 → 单推任务。0 为 T，1 为 L，每种静态场景建一次，在两组隐藏物性间复用。rgbd_capture.py 在交互前将推杆移出视野，采集俯视和两张斜视 480×480 RGB、光轴深度（m）、内外参。views.npz 无分割标签、物体形状名或目标状态。假设已标定，桌面为 z=0，物体为橙色、平放、轴对齐、两根等厚正交条拼接，横杆在上且偏移非负。真实质量分布未知，总质量先验 0.28 kg。

rgbd_solid.py 将红蓝差大于 65 的像素反投影，以各视角前景高度 80% 分位数的中位数定位顶面，融合顶面上下 0.6 mm 的点，按边界和悬伸区恢复尺寸。近对称与齐边容差 1.5 mm。输出局部闭合 metric.obj 和含初态的 solid.json。估计端从 solid.json 同源生成顶面三角形和双盒碰撞体，按均匀密度分配质量，再由 RGB 首帧修正位姿。对象编号仅路由录制文件与对应任务。显式模型没有从 raw.glb 提取。

另用现有 mesh_world/reconstruct.py 的 SAM2.1 和 Hunyuan3D 2.1 跑单视图对照。observations.npz 仅含俯视，深度提示分割，单张 RGBA 生成 raw.glb，未做米制配准，未参与任务。固定权重和推理参数见 [mesh_world](../mesh_world/README.md)。两次均有 sam2_video 配置加载为 sam2 的警告，均已输出掩码与 GLB。

复用 m12-multi-v1 的全部探索录像、公开目标、阈值与目标执行环境。三视角静态只取 tick 0，辨识仍用 31 帧视频，执行到 tick 240。沿用 M0.5 环境变量，目录为当前实验目录。

```sh
set -e
P="$HOME/ws/.venvs/mesh/bin/python"
M="$HOME/ws/neural-wm-runs/mesh-v2/models"
D=../../../m14-rgbd-v1
export HF_HUB_OFFLINE=1
taskset -c 0-3 "$P" -Bu rgbd_capture.py "$D"
for i in 0 1; do
  taskset -c 0-3 "$P" -Bu ../mesh_world/reconstruct.py sam "$D/$i" --weights "$M/sam"
  taskset -c 0-3 "$P" -Bu ../mesh_world/reconstruct.py shape "$D/$i" --weights "$M/hy"
done
taskset -c 0-3 "$P" -Bu rgbd_solid.py "$D"
for stage in goals plan execute summary; do
  taskset -c 0-3 "$P" -Bu reconstructed_task.py "$stage" ../../../m12-multi-v1 "$D"
done
```

| 重建对象 | 未校准 | 固定 | 主动 |
| --- | --- | --- | --- |
| T | 7/12 | 7/12 | 8/12 |
| L | 8/12 | 10/12 | 9/12 |

任务与 M1.2 逐项核对，72 个目标一致，42 个指令相同且实际终点相同。所有执行与冻结计划匹配。新旧输入同时改变几何和初始配准。开发集结果不证明一般形状重建、主动探索优势或真机迁移。

## M1.4b · m14b-mesh-v1

本轮直接读取 m14-rgbd-v1 各目录的 raw.glb 和 views.npz，未读取 solid.json 或 metric.obj。mesh_asset.py 使用 trimesh 5.2.5、fast-simplification、OpenCV 简化至 1536 面，取最薄轴竖直，用三视角顶面点与三角网格投影的 IoU 在正反面和四个直角方向间配准。按轴缩放到观测外包范围，z 贴桌，局部 xy 使用任务复位坐标系。输出米制 registered.obj、asset.npz 和含输入 SHA-256 的 geometry.json。保留平放、轴对齐、橙色前景、标定相机和 0.28 kg 总质量先验。

视觉损失和首帧细化用完整简化网格。碰撞使用网格俯视投影在 160×160 栅格上的递归矩形分割，最多 5 个不重叠底面，统一高度，按面积分配质量。当前两例均自动分成两个盒。碰撞没有使用逐三角面接触。投影 IoU 是配准过程的内部指标，不能说明背面或接触位置准确。连续任务先用代理轮廓粗定位，再用三角网格细化。目标真值不传给估计端。

在本目录沿用 M0.5 环境变量。需 M1.2 的探索录像、目标与评估环境。已跑的各阶段按 build、plan、execute、summary、feedback 顺序执行，以下入口封装相同的独立子进程。使用新目录复跑。

```sh
P="$HOME/ws/.venvs/mesh/bin/python"
taskset -c 0-3 "$P" -Bu mesh_pipeline.py ../../../m12-multi-v1 ../../../m14b-mesh-v1 --raw ../../../m14-rgbd-v1
```

如需重新采集并生成，用新输出目录并将 --raw 及其参数替换为 `--weights "$HOME/ws/neural-wm-runs/mesh-v2/models"`。合成采集、SAM 和 Hunyuan 将先写入同级带 -capture 后缀的目录。本轮实际复用上次的 GLB，未重复推理。

单推沿用 M1.2 的预算、帧号和 15 mm / 10° 终点阈值。与 M1.4 的 72 个目标相同，42 个指令相同且实际终点相同。所有执行与冻结计划匹配。四组主动辨识均选 0→4→1。

| 对象 | 配准 IoU | 未校准 | 固定 | 主动 |
| --- | --- | --- | --- | --- |
| T | 0.9804 | 6/12 | 7/12 | 8/12 |
| L | 0.9823 | 8/12 | 9/12 | 8/12 |

连续两推复用主动模型，与 M1.3 的 8 个目标和首推终态逐项一致，接缝和 tick 0–480 连续性检查通过。T 成功 1/4，中途定位平均误差 1.50 mm、0.18°，L 成功 4/4，平均 0.95 mm、0.49°。仅验证合成环境内闭环。

## M1.5 · m15-panda-v1 · 七关节机械臂

目标世界与估计世界均用原生 MuJoCo 和 ASID 工作区的 Panda MJCF，仅读取外部资产，不改原文件。模型 XML 的 SHA-256 为 6c3f63b32ddd35d2e0433c3f142f68050c5fb7f9c76426a860c1b6bafcbf3747。保留运动链、关节范围、连杆惯量和网格。运行时基座移到 (−0.47,0,0) m，手部沿局部 z 固定 180 mm 推杆，尖端半径 12 mm。采用阻尼最小二乘逆运动学、带速度前馈和位置反馈的限幅速度伺服、偏置力补偿与 implicitfast。设 armature 0.05、阻尼下限 0.05，按轴设置速度增益，速度指令限幅 2.6 rad/s。不是厂商控制器或真机指令。连杆网格与桌面及物体可接触，未模拟全臂自碰、杆身碰撞或手指抓取。

沿用 M1.4b 的注册网格、碰撞代理及六个单推目标，M1.2 的两个物性设置和三侧起点。静态建场在机械臂移出画面时完成，本轮复用缓存。探索每物体录制五条独立复位的轨迹，每分支使用三条。外部相机 (0.39,0,0.73) m 斜视，RGB 含真实渲染的连杆遮挡。每条 240 Hz、tick 0–240，RGB 取 0,8,…,240。附录 joints 前七列为 rad，后七列为 rad/s，tcp 单位 m。辨识时逐步重放实测关节位置与速度，物体独立模拟，125 组物性通过网格轮廓 RGB 损失选择。预测分歧及任务搜索仅用关节控制模拟，不读候选执行日志。沿用每侧 42 选 1、15 mm / 10° 终点判定。原生模拟不提供 MJX 梯度。

连续测试沿用 M1.3 的公开目标，使用主动分支模型。第一推末帧从 RGB 重估物体姿态，物体速度近似为零，估计机械臂从实测关节位置和速度启动，30 选 1。目标机械臂与物体不复位，核对 tick 240 处关节、末端与物体状态，执行至 480。视频左为全景，右为算法使用的 RGB，30 fps 采集以 15 fps 播放。每个独立试次的起始关节通过 IK 初始化，尚缺从待机位进场、撤退及跨试次复位。继续完善前需检查遮挡下定位、可达性、非预期接触和真实控制时序。

复现时在当前目录沿用 M0.5 环境变量，R 为新目录。外部资产目录需包含 mesh 子目录。

```sh
set -e
A="$HOME/ws/asid/env/robot/inverse_kinematics/franka/panda.xml"
P="$HOME/ws/.venvs/mesh/bin/python"
S=../../../m12-multi-v1
R=../../../m15-panda-v1
B=../../../m14b-mesh-v1
for stage in capture plan execute summary; do
  taskset -c 0-3 "$P" -Bu arm_task.py "$stage" "$A" "$S" "$R" "$B"
done
taskset -c 0-3 "$P" -Bu panda_feedback.py "$A" "$S" "$R" "$B" ../../../m13-feedback-v1
```

| 目标 | 未校准 | 固定 | 主动 |
| --- | --- | --- | --- |
| T | 6/12 | 10/12 | 10/12 |
| L | 9/12 | 8/12 | 9/12 |

单推 72 次均与冻结计划匹配，推杆平面跟踪 RMSE 的逐次均值 1.56 mm，峰值 7.88 mm。主动均选 041，T 的两种探索均得到相同模型。连续两推 T 成功 2/4，L 成功 4/4，第一组 T 两次失败。中途定位平均误差分别为 5.08 mm / 0.05° 和 4.08 mm / 0.15°。20 次探索、72 次单推和 16 段连续推未检测到连杆网格接触或关节位置越界。仅为开发检查，不代表硬件安全或策略迁移验证。

## M1.6 · m16-vip-v1 配对环境检查

参照 [AP-SysID §4.1](https://arxiv.org/html/2612.07122v1#S4) 的物体与视觉条件。T 块 200×200×40 mm，条宽 50 mm，底座 140 g。30×30×15 mm、125 g 配重固定在顶面，在物体原点坐标下中心 (mm) 为 (−85,75,27.5)、(85,75,27.5)、(0,−85,27.5)。MuJoCo 根据质量和位置重算组合质心、主惯量及主轴。配重不参与接触，可见与隐藏只切换 alpha。水平桌面 700×700 mm，摩擦 0.30。沿用 M1.5 的 Panda 与外部相机，1 ms implicitfast、椭圆锥，10 ms 关节伺服，RGB 320×320 每 100 tick 一帧。未复现 FR3 阻抗控制或论文随机场景。

固定直推，末端从 (0,−145,125) mm 下降 100 mm，沿 +y 推 160 mm，抬起再回到出发位。三列依次左、右、底，第一行可见，第二行隐藏。tick 0–11400，每次 115 帧。目标为从初态平移 120 mm、无旋转。位置取 T 底座投影面积中心，联合检查 ≤7 mm、≤7°、刚体原点抬升 <10 mm、回到准备位最大关节误差 <0.01 rad（本地定义）。本轮不做辨识或策略训练。

```sh
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
A="$HOME/ws/asid/env/robot/inverse_kinematics/franka/panda.xml"
taskset -c 0-3 "$HOME/ws/.venvs/mesh/bin/python" -Bu vip_push.py --rescore ../../../m15-panda-v1/tasks.jsonl --arm "$A" --out ../../../m16-vip-v1
```

同配重两种可见性下全程关节与物体 qpos、TCP 逐步相同，三种隐藏初帧像素一致。左、右、底的终点偏航分别为 +19.65°、−19.34°、−0.18°，面积中心误差 30.13、29.94、7.71 mm。六次均回位，均未达到联合条件。峰值 TCP 速度 0.068 m/s。数据为 3 个物理设置的配对检查。

M1.5 旧单推记录另按面积中心重算，24 次中位姿达标数如下。没有补推断旧日志未保存的回位和抬升。

| 位置与角度 | 未校准 | 固定 | 主动 |
| --- | --- | --- | --- |
| ≤7 mm / ≤7° | 6 | 9 | 8 |
| ≤15 mm / ≤10° | 16 | 19 | 19 |
| <30 mm / <20° | 22 | 24 | 24 |

## M1.6 闭环开发 · m16-scan-v1 / m16-asset-v1 / m16-loop-v1 与 v2

沿用配重 T 和 Panda。先在标准放置、配重隐藏条件下建立共享资产。虚拟腕部 RGB-D 固定在手部局部 (0,−160,10) mm，初始化到中心扫描姿态，再通过关节伺服横移至 −55、+55 mm。实际采集 tick 400、1900、4500，480×480，保存相机外参与关节位置。第一视角送入 SAM2.1 和 Hunyuan3D 2.1，三个视角用于配准和碰撞分解。生成网格 237344 面，简化至 1536 面，配准投影 IoU 0.969。使用共享的标准几何，未从每个随机初态各自生成网格。

seed 161，左、右、底三个区域各抽一组配重坐标，摩擦 U[0.21,0.39]，初态为 x ±20 mm、y ±15 mm、yaw ±5°，目标相对平移 x ±15 mm、y 100–135 mm，转角 ±18°。每个物理设置分别可见与隐藏，各执行一次。固定外部顶视相机 256×256，10 Hz，坐标系、标定、总质量、配重规格及 T 块评分原点定义已知。控制循环仿真 1 ms，关节指令与偏置补偿每 10 ms 更新。每推都进场、下降、推动、提起并回到抬高的准备位。没有试次内重置。

首推按 10 个候选模型的预测分歧从三个 55 mm 动作中选取。模型由两档摩擦与五个配重位置组合，重算惯量。每推后以 100 Hz 实测关节状态同步模拟，投影完整简化网格，对已观测 RGB 红蓝差轮廓累计 MSE。物体状态用顶视 RGB 配准更新，预测选推不读未来遥测。最多再规划两推，动作按估计物体局部系从竖杆底端接近，代价为位置和偏航误差分别按 15 mm 和 10° 归一化的二范数。保留 M1.6 联合成功条件。v1 只有 66/112 mm 行程，v2 增加 24/38 mm 直推，若所有预测均不优于当前估计则停止。这里的 v2 是同一开发集上的修正，非独立测试。离线以 0.5 mm 栅格估算底座 IoU 与交集占物体面积比 IoP。

在本目录运行，复用 M1.5 的 A、P，使用新目录。

```sh
set -e
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl HF_HUB_OFFLINE=1 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=../../../m16-scan-v1
B=../../../m16-asset-v1
M="$HOME/ws/neural-wm-runs/mesh-v2/models"
taskset -c 0-3 "$P" -Bu vip_scan.py scan "$A" "$D"
taskset -c 0-3 "$P" -Bu ../mesh_world/reconstruct.py sam "$D" --weights "$M/sam"
taskset -c 0-3 "$P" -Bu ../mesh_world/reconstruct.py shape "$D" --weights "$M/hy"
taskset -c 0-3 "$P" -Bu vip_scan.py build "$D" "$B"
taskset -c 0-3 "$P" -Bu vip_loop.py "$A" "$B" ../../../m16-loop-v1
taskset -c 0-3 "$P" -Bu vip_loop.py "$A" "$B" ../../../m16-loop-v2 --fine
for v in v1 v2; do
  "$P" -B vip_audit.py "../../../m16-loop-$v"
done
```

| 开发配置 | 中心误差 mm | 偏航误差 ° | IoU | IoP | 联合成功 | 平均仿真秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 | 50.20 | 4.99 | 30.1% | 41.8% | 1/6 | 29.2 |
| v2 | 17.97 | 5.98 | 61.2% | 74.5% | 2/6 | 18.7 |

v2 六次均先探测再执行一次任务推，随后因没有预计改善的动作而停止。无人选中新增短推。仅左配重两例达标。两个版本均通过回合内相邻片段的 RGB 和关节接缝、时间戳、累积损失赢家和计分核对。可见配重未单独建模，手臂遮挡未掩蔽，不能据此比较可见性收益。腕部为固定外参的模拟传感器，初始化到首个扫描关节姿态，扫描与操作分阶段执行。尚未实现自主视角选择或真机验证。

### M1.7 连续扫描和四向推动

在 M1.6 的环境变量和同一目录下运行。每个输出目录须为新目录。

```sh
L=../../../m17-live-v1
I=../../../m17-blind-v1
taskset -c 0-3 "$P" -Bu vip_live.py "$A" "$M" "$L"
taskset -c 0-3 "$P" -Bu vip_live.py "$A" "$M" "$I" --reuse "$L" --interactive
"$P" -B vip_live_audit.py "$L" "$I"
```

开发样例取 scenes(171) 第一组隐藏配重与摩擦。暂用轴对齐、居中的 T，目标为包围盒原点 (45,75) mm 和 −12°，对外给面积中心。每回合只初始化一次目标世界，扫描三帧，仿真暂停等待建场，关节插值移动到准备位并稳定至 tick 6400。第二回合重新扫描，逐数组核对视图、标定、时间和关节等输入相同后复用生成资产。保留第一回合 raw.glb 和 asset，因为重新生成不保证逐位一致。

动作使用标称 T 尺寸与面积中心偏移先验。底端、顶端、两侧各三个起点。首推 55 mm，按十个模型预测的终点中心和角度标准差选取，归一化尺度为 15 mm 和 10°。用实测关节回放、视觉损失最小的模型从首推后视觉估计状态出发，每个可达动作仿真一次，行程为 35、55、85、115 mm。用 seed 171 的 256 个局部目标重标记相对停止的平方代价改善，最小二乘拟合每动作线性价值。它等价于固定局部位移的单步贪心近似。部署最多三推，每次视觉更新并检查 IK，冻结权重，后续拟合只记录。无多步 RL 或真机部署。

交互模式每轮只将 request-N.json 交给操作者，输入选中的 ID 或 −1 停止。observed、goal 为面积中心 x/y (mm) 与 yaw (°)。options 各行是 ID、预测 x/y/yaw 和分歧。首轮为模型均值，后续是当前累积视觉损失赢家的单模型预测。操作员可以在线重规划，两种模式计算预算不同。score.json 仅供结束后审计。

5eacb1d 的单例，生成网格 238584 面，简化后实际 2596 面，配准 IoU 0.7974。学习策略使用 48 次单步仿真，依次执行 7、2、34、37。独立 GPT-6.2 Astra 会话逐轮接收转发的观测和全部预测，执行 7、37、2、33。两次腕部输入及过渡关节序列相同。按每轮局部编号重放需要相同资产及相同可达集合。离线面积中心误差和偏航分别为 5.71 mm / 2.76°、4.17 mm / 2.87°，均达标。终帧网格估计的中心误差为 20.70、10.07 mm，已知顶面高度下的无掩挡橙色轮廓中心诊断为 5.87、3.92 mm。该诊断未参与决策。两个回合都用完预算，不能据此推断可靠停止、策略优劣或辨识收益。

### M1.8 独立操作员与短时域策略

开发集固定为 scenes(181) 三个初态及隐藏配重、摩擦，依次取目标包围盒原点 (50,65,−15)、(−55,60,12)、(42,−50,18)，单位 mm、mm、度。每回合重新扫描，用顶面最小外接矩形和接近正放的先验消除 90° 歧义。复用 M1.7 已生成资产的几何，按新点云配准并重新分解碰撞体。已知桌面、相机、近似 T 尺寸、总质量和配重规格。固定橙色前景，外部顶视图在每次回到准备位后定位。

- v1 采用网格估计朝向和可见轮廓中心。局部遮挡时，可见中心可能偏移，朝向可能跳变。
- v2 加 `--track`，将腕部扫描的顶面栅格化到 1 mm，在顶视图上从十二个初始角拟合刚体变换，仅惩罚可见像素投影到模板外的距离。严重遮挡仍可能多解。网格仍参与碰撞和视频辨识。两版在相同开发场景上迭代，不构成独立验证集。

**策略** 首推按十模型终点分歧最大选取，随后在赢家模型中采集局部动作位移。linear 用 M1.7 单步策略。dp 将位移视为物体系内可复用的确定性转移，重算剩余目标的坐标和朝向。用两次 Bellman 备份与一次在线动作比较覆盖最多三推。局部网格间隔 7.5 mm 和 5°，范围 ±180 mm 和 ±90°，超界的中间状态给予高代价。每推代价 0.08，停止代价为归一化残差平方和。仿真数据和策略在探测后冻结。它是简化转移模型上的有限时域动态规划，未训练神经网络，也未仿真整棵动作树。

**独立操作** 另取场景 1，在本机启动 vip_relay.py，子会话只在新建的公开目录内运行 `python3 -B vip_client.py` 和 `python3 -B vip_client.py STEP ID`。每轮 options 为可达动作编号和预测终点面积中心 x/y、yaw 的均值及标准差，单位 mm、mm、度。首轮用十模型，后续按已有视频累积损失取最优三个。标准差仅反映模型分歧。可用 −1 停止。提交后最多等 90 秒，pending 时无参数查询。服务端每步最多等 600 秒。v2 结束包只含末帧视觉估计和目标，不给真值分数。公开目录是数据接口，未提供操作系统级读取隔离。

仿真端按 M1.6 环境设置 P、A、MUJOCO_GL 和线程限制。使用新输出目录。首次 v1 仿真提交 9bc3afe，v2 为 d8179c0。v1 去掉 --track 并改版本号即可重跑。不要并发更新仿真端代码。

```sh
for mode in linear dp; do
  for i in 0 1 2; do
    taskset -c 0 "$P" -Bu vip_suite.py "$A" ../../../m17-live-v1/asset \
      "../../../m18-$mode-$i-v2" "$mode" "$i" --track
  done
done
```

本机操作员回合与审计命令如下。BOX 应指向不存在的目录，RUNS 包含下载的 m18-*-v2 目录。启动 relay 后从另一个会话操作客户端。

```sh
python3 -Bu vip_relay.py "$BOX" ssh -o ClearAllForwardings=yes radar '
  cd ~/ws/neural-wm-runs/active-real2sim/code/experiments/active_real2sim &&
  export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 &&
  taskset -c 3 ~/ws/.venvs/mesh/bin/python -Bu vip_suite.py \
    ~/ws/asid/env/robot/inverse_kinematics/franka/panda.xml \
    ../../../m17-live-v1/asset ../../../m18-agent-1-v2 agent 1 --track'
python3 -B vip_compare.py "$RUNS" v2 "$BOX"
```

2026-12-22 开发集结果。每个版本两种冻结策略各跑三个场景，另用一个全新 Codex-spray GPT-6.2 Astra high 会话直接操作场景 1。每个版本内同场景扫描数组、过渡关节及资产逐项相同。不同版本的操作员不共享会话，未获真值。四推上限，中心 ≤7 mm、偏航 ≤7°、抬升 <10 mm、回位偏差 <0.01 rad。

| 版本 | 方法 | 中心误差均值 mm | 偏航误差均值 ° | 联合成功 |
| --- | --- | ---: | ---: | ---: |
| v1 | linear | 55.87 | 37.75 | 0/3 |
| v1 | dp | 61.64 | 19.31 | 0/3 |
| v1 | agent | 5.76 | 23.72 | 0/1 |
| v2 | linear | 14.53 | 8.18 | 1/3 |
| v2 | dp | 8.53 | 4.21 | 1/3 |
| v2 | agent | 6.74 | 0.49 | 1/1 |

v2 三条路线分别在场景 0、2、1 达标。操作员依次提交 10、46、10、25。三组自动策略均选择 10 探测，尚未证明按物性自适应探测的收益。操作员每轮可使用新仿真预测，冻结策略仅刷新视觉状态。结果用于检验流程，不能据此比较方法优劣。追踪仅在当前标定、颜色与静止回位条件下测试。

### M1.9 仅开放实验工具的独立操作员

使用 M1.8 场景 1 和同一 M1.7 资产。初始放置、物性、其他方法选择与评分只在可信端可见。操作员是本机 Codex-spray GPT-6.2 Astra high 的全新临时线程。可信宿主 vip_host.py 持有模型连接和 SSH 子进程。使用 Codex CLI 0.179.0 app-server 实验接口，启动与每轮均指定空 environments，要求 isolatedDynamicTools、ephemeral 和模型名回执。没有向操作员提供终端、文件读写、联网、MCP、子代理、任意 Python 或 SSH。若宿主不确认隔离则中止，无普通会话回退。隔离信任 Codex 运行时、本机宿主和仿真程序；不防拥有宿主权限的用户修改代码或重写整份日志。

控制面只传固定长度的 [递增序号, 操作名, 有界整数]。本机保留每次调用的目的摘要，不把它拼接到命令里。远端独立校验。回复仅允许顶层固定字段、布尔结束标志、步数与有界数值数组。原始 stdout、异常、真值与评分不回传给操作员。操作员仅接收处理后的视觉估计及估计世界计算结果。没有给模型开放任意建模和训练代码。

| 操作 | 可选值及语义 |
| --- | --- |
| build | 首次调用，0 用网格朝向和可见中心，1 用扫描模板。都复用已有生成网格并重新配准 |
| simulate | 0 用十个假设评估短推，1 用当前最佳假设评估全动作，2 用前三假设评估全动作。辨识前按固定先验顺序 |
| identify | 0 重放所有尚未处理的已执行片段，按视觉损失更新模型排名 |
| train | 1 单步或 3 三步，基于当前最佳模型训练。返回样本数和第一步建议 |
| push / deploy | 指定 0–47 或部署已训练策略一步。两者合计至多四推，无强制探测或自动辨识 |
| stop | 0 提前结束。达到四推自动结束 |

预算 20 次调用，第 20 次只可 stop。任务成功阈值同 M1.8。每次回合选择一个新的本地日志路径与远端输出目录。以下从 Mac 本目录运行，要求已登录指定配置，服务器已检出相应版本。用受管终端运行，保留退出时打印的日志尾摘要作独立核对。完成后下载输出再离线审计。

```sh
export CODEX_HOME=/Users/m1zu/.codex-spray
D="$HOME/Documents/tmp/neural-wm-active-real2sim/m19"
mkdir -p "$D"
python3 -Bu vip_host.py "$D/trace-v3.jsonl" ssh -o ClearAllForwardings=yes radar '
  cd ~/ws/neural-wm-runs/active-real2sim/code/experiments/active_real2sim &&
  export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 &&
  taskset -c 0-2 ~/ws/.venvs/mesh/bin/python -Bu vip_operator.py \
    ~/ws/asid/env/robot/inverse_kinematics/franka/panda.xml \
    ../../../m17-live-v1/asset ../../../m19-operator-v3'
scp -o ClearAllForwardings=yes -qr radar:ws/neural-wm-runs/active-real2sim/m19-operator-v3 "$D/"
python3 -B vip_trace.py "$D/trace-v3.jsonl" "$D/m19-operator-v3"
```

时间戳为 UTC。日志逐行落盘，包含启动配置、有效请求及简短目的、完整公开结果、操作员对外消息、完成或异常标记。采用 SHA-256 前序摘要链，不是数字签名。无效调用不执行，异常标记只记类型。后验核对动作编号、观测、关节与 RGB 时间接缝、训练产物和计分。实验中的建场与视觉拟合结果依赖具体渲染环境，重跑不保证相同的模型决策。

2026-12-22，v1 的 NumPy 标量被回复校验器拒绝，v2 指向不存在的资产，两次均在实际推动前中止。v3 使用 f963fa9 和 m17-live-v1/asset。隔离操作员发出 13 次调用，扫描模板、四次模拟、三次辨识、一次三步训练、一次策略部署与三次直接选推。动作 10、37、46、13。最终中心误差 17.44 mm、偏航误差 3.51°，未达标。末推前三模型平均预测与实测视觉中心相距 12.14 mm，模型间 x/y 标准差为 0.04/0.52 mm。这是一次预测分歧小但执行偏差大的观测，尚不能确定偏差来源。日志尾摘要为 `6e6a521732bdd266c73b29cddf3f65377b97ebe6f1d3207cc45620744f2d93f1`。

### M1.10 三场景独立操作与事前预测检查

沿用 M1.8 三个场景及 M1.9 权限、模型与预算。每次启动全新的隔离线程，仿真端固定场景编号，不传入操作员上下文。新增可选调用 check(0)，只返回最近一次已完成推动的视觉观测减事前预测，按推动前损失排序，含十个模型的中心 x、y (mm) 及偏航差 (°)。不更新辨识排名，不额外执行动作。首次辨识前按固定假设顺序，前三个并非拟合结果。每次执行前在私有目录保存 forecast-k.npz，固定视觉初态、实际下发的关节参考、动作编号、损失、模型顺序和十个预测终点。该记录不能由 Agent 读写。

使用 M1.9 的本机启动命令，D 改为 $HOME/Documents/tmp/neural-wm-active-real2sim/m20，每个 i=0,1,2 分别使用 trace-i.jsonl，仿真末尾改为 `../../../m17-live-v1/asset ../../../m20-operator-i --scene i`，i 替换为整数。按编号使用独立 CPU 核。三次全部完成后下载 m20-operator-i 目录。运行以下离线诊断，复用同一 Panda 路径和 Python 环境。输出目录及文件应为新路径。

```sh
set -eo pipefail
for i in 0 1 2; do
  ssh -o ClearAllForwardings=yes radar "
    cd ~/ws/neural-wm-runs/active-real2sim/code/experiments/active_real2sim &&
    export JAX_PLATFORMS=cpu MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 &&
    taskset -c 0 ~/ws/.venvs/mesh/bin/python -Bu vip_measured.py \
      ~/ws/asid/env/robot/inverse_kinematics/franka/panda.xml ../../../m20-operator-$i" |
    sed -n 's/^REPLAY //p' > "$D/replay-$i.jsonl"
done
python3 -B vip_forecast.py "$D"
```

vip_forecast 逐推输出推动前排名前三和全部十个模型的四个量，均为 mm。依次为平均预测终点至后续视觉观测的距离、预测终点相对均值的均方根距离、事后最近的单个模型误差、沿均值误差方向的最小非负分离距离。最后一个量给出任意非负归一化加权平均预测误差的下界。此处 7 mm 用作与任务同尺度的诊断阈值。运动预测以视觉观测为参照，任务成功用离线真值另算。已执行动作存在选择偏差，测量回放只是事后对照，不提供给操作员。

2026-12-22，在线版本 ac67286，离线回放 559d434。每个场景各一次，三个独立会话分别通过 12、15、12 次工具调用审计，均选择扫描模板、辨识、三步训练和一次策略部署。使用 check 的是场景 1 第二推后和场景 2 第一推后。未做禁用该工具的配对消融。

| 场景 | 动作顺序 | 中心 mm | 偏航 ° | 联合成功 |
| --- | --- | ---: | ---: | --- |
| 0 | 2、35、8，主动停止 | 6.60 | 2.26 | 是 |
| 1 | 10、37、45、45，预算耗尽 | 7.63 | 8.30 | 否 |
| 2 | 17、26、16，主动停止 | 5.81 | 2.34 | 是 |

十次推动中，十模型事后最近预测仍偏离后续视觉中心超过 7 mm 的为场景 0 第二推、场景 2 第一及第三推。先重算验证原预测，再以 100 Hz 实测关节输入替换指令驱动的自由运行。三次最近误差分别由 8.78、8.22、8.73 mm 变为 6.93、8.28、8.76 mm。后两例回放后的凸包距离下界仍有 7.75、8.76 mm。对应文件为 m20-operator-2 下的 push-0.npz、push-2.npz 及同编号 forecast 文件。此结论只适用于已执行动作和现有离散模型，无法分离几何、接触、视觉估计与候选物性覆盖的影响。

按场景 0、1、2 排列的日志尾 SHA-256 摘要如下。

```
efcd5dff57918f174a43688553792daa7e9bd221efb8a09fe26c9031f326af28
0305c048e6495068ec767a9d27575b125b7c0b6fd97e9901bbff734470707a71
0982e35531a63c369ef0449cc35a524e25051cbdeca6287ac1e34f0181f4d3fc
```

### M1.11 离线几何与物性对照

只使用已结束的 M1.10 三场景十段推动，不改变 Agent 观测、策略或任务计分。固定每段视觉初态、实际下发的参考和 100 Hz 实测关节轨迹。用同一台 Panda 在原生 MuJoCo 中回放，和该段结束后的视觉面积中心 (mm)、偏航 (°) 比较。零起始物体速度、估计高度与观测误差仍可能影响回放。

```sh
set -eo pipefail
D="$HOME/Documents/tmp/neural-wm-active-real2sim/m20"
ssh -o ClearAllForwardings=yes radar '
  cd ~/ws/neural-wm-runs/active-real2sim/code/experiments/active_real2sim &&
  export JAX_PLATFORMS=cpu MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 &&
  taskset -c 0-1 ~/ws/.venvs/mesh/bin/python -Bu vip_ablation.py \
    ~/ws/asid/env/robot/inverse_kinematics/franka/panda.xml \
    ../../../m20-operator-0 ../../../m20-operator-1 ../../../m20-operator-2' |
  sed -n 's/^ABLATION //p' > "$D/ablation-cross.jsonl"
```

3dd7c3e。每段 pred、position、yaw 依次三行，对应原 Mesh 分解代理、腕部顶面点云拟合的对称 T 双盒、参考几何。每行前十列沿用原假设顺序，最后一列用参考摩擦与配重。swapped 两行在参考物性设置下分别为原代理配双盒惯性参数、双盒配原代理惯性参数（质心、主轴及主惯量一起换，总质量一致）。真值仅限离线诊断。双盒使用已知对称 T 拓扑，四个平面尺寸和厚度由腕部点云估计，未从参考几何取尺寸。

十推参考摩擦与配重下，三种几何位置误差中位数为 3.005、0.409、0.392 mm。场景 2 第 1、3 推原代理为 8.257、8.991 mm，仅换惯性参数为 8.229、8.927 mm，仅换碰撞几何为 0.386、0.349 mm。此归因仅适用于这两个接触，其他推动的惯性影响可明显不同。固定当时已选出的模型 ID，排除每个场景首次无辨识推动，余下七推从原代理改成扫描双盒后位置误差全部降低，中位数 4.270 → 1.004 mm，偏航中位数 1.289 → 0.442°。这是同一开发集上事后的结构先验对照，未重做辨识或下游策略评测。

### M2.1 external encoder smoke session (#7)

Run from `experiments/active_real2sim`. The client needs only Python's standard
library. The server owns the ASID Panda XML and meshes (XML digest checked by
`panda.configure`), the existing hidden bottom-weight fixture, and a fresh
private audit file. One deterministic session starts at the elevated scan pose.
There is no dataset split or random sampling.

```sh
python3 -m unittest -v test_m21
run=$(mktemp -d)
mkfifo "$run/requests"
python3 m21_server.py --panda ~/ws/asid/env/robot/inverse_kinematics/franka/panda.xml \
  --audit "$run/audit.jsonl" <"$run/requests" 2>"$run/server.stderr" |
  python3 -I m21_smoke.py >"$run/requests"
```

Each UTF-8 JSON line receives one reply in order. EOF ends the session.
`{"op":"observe"}` reads seven simulated joint encoders (radians, Panda joint
order), zero-offset encoder calibration and target-world seconds. Reads at the
same tick return the same sample. `{"op":"jog","delta_rad":0.01}` changes the
joint-1 target relative to its measured angle. The allowed request range is
±0.01 rad, the target stays within ±0.02 rad of the initial joint angle, and
all seven commanded velocities are bounded at 0.15 rad/s. One accepted command
runs 100 steps of 1 ms. The smoke client checks frames 0 and 100 and writes its
verdict to stderr.

The audit associates raw requests, rejections, actual servo commands,
post-step encoder readings and observation replies by zero-based request
sequence. For this session expect five requests, one rejection, three
observations and 100 execution records. These measurements do not label
contact. Camera acquisition (#8) can extend the observation builder and
trajectory execution (#9) can reuse the per-step recorder. Run only trusted
smoke clients under this same-user pipe setup; OS-enforced isolation is M2.5.

## M2–M3 开发验收记录

以下为单工位仿真开发样例。方法端只读公开协议。集成入口为 [station](station.py)、[任务阶段](M24life.md)、[私有审计](M24audit.md) 和 [隔离操作员](M25.md)。历史单模块 CLI 只用于受控诊断。

- ad8aa03 的外部客户端经管道控制 MuJoCo Panda。5 次请求，1 次越界被拒，前后时间与编码器相同，合法动作记录 100 个执行步。双视角与运动联测见 [M22](M22.md) 和 [M23](M23.md)。b32e60b 起等待稳定也计费，7.4 秒的两段路径实际用时 7.8 秒。
- 6b338ec 的两类任务在主协议下首帧相同，揭示后标记分别可见。243183b 的 pose 示例用前五条命令中断，首次尝试以 stream_closed 保留。完整十条命令保留两次失败，IoU 为 0.112820、0.125487。验证的是记录链路，策略没有推动目标。
- 109ad39 的隔离预检拒绝不存在的检查文件。固定 Python 3.12.16 镜像、无网络、无宿主挂载、只读根目录、非特权进程。固定程序两次动作累计 0.4 秒。Codex CLI 0.179.0、GPT-6.2-Astra、B 档 seed 22、8 秒预算，独立操作员读取画面，先后编写两次关节运动，改变了视角。容器检查只覆盖已测试边界。
- 0a06f18 的独立建场试用，沿用 M25 的 operator 命令，将模式替换为 reconstruct。模型仅接收传感器与从中估出的几何。0 和 0.7 秒两次重建分别获得 157+33、123+70 个 1 cm² 单元（双视角共同观测加遮挡补全）。[M31](M31.md) 的深度建场基线使用水平桌面、单个低矮物体和连通表面的假设。111dd7f 已用配准产物运行重力与滑动视频。没有恢复真实物体的完整三维细节。
- eb6f9e9 的 [M32](M32.md) 两组物性均通过 100 步重置复现。将下述 train 轨迹的编码器 FK 按时间去重并线性插值至 2 ms 步首，传给 replay 的 --tool-xyz 和 --steps 3200。0.2 kg 初值重放 6.4 秒，模型原点从约 (0, 27.63) mm 移至 (−17.50, 119.08) mm。仅验证执行和重复性。

### 固定动作数据与视觉校准

受控采集使用 b32e60b 的 station，e3e7d66 记录同样的 L1 坐标和步数。ASID Panda、200 mm T 形开发件、隐藏底部配重，工作台坐标为米。B 档 seed 22，每份记录从独立会话启动，continuous 文件内部不复位。train 与 held 覆盖 0–6.4 秒，continuous 覆盖 0–14.6 秒。参考帧每毫秒一步，公开编码器 100 Hz、相机 10 Hz。采集时间和遮挡以公开记录为准。触碰不能仅据命令标注。

```sh
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for split in train held continuous; do
  budget=12
  if test "$split" = continuous; then budget=22; fi
  mkdir "$OUT/$split" || exit 1
  "$P" -B probe_stream.py "$split" | "$P" -B station.py --panda "$A" \
      --audit "$OUT/$split/private.jsonl" --profile B --seed 22 --budget-s "$budget" \
      > "$OUT/$split/public.jsonl"
done
```

P 为实验 Python，A 为已核验的 Panda XML，OUT 为已分配的新运行目录。实际采集的公开 JSONL SHA-256 如下。浮点和渲染环境可能改变重采哈希。

| 划分 | SHA-256 |
| --- | --- |
| train | 916c3143a30fb2c8a5e3115b7fa28547987ca7bfd1c9112f5afb577631eb2ce5 |
| held | 6e5b99293bc8fc5cf2c3cb6f3aa63abbbd9804a561e429b33c08ea4de49769c1 |
| continuous | 52406a69db54ff3ba383b63dd7adb0ef0eca0a0291524d4af8c27f673ca7ce59 |

575f433 的 [M33](M33.md) 使用 16 个顶视帧、100 Hz 末端重放和固定碰撞代理，四步 Adam，按训练损失选中第 2 步。等效桌面摩擦从 0.5 更新至 0.534722。训练轮廓损失 0.500077 降至 0.499228，冻结后的 held 损失从 0.391164 升至 0.408640。单例没有显示迁移收益。仅将 held 用作离线比较，不参与初始化、更新或选模。该求导路径使用平面近似接触模型，与 M32 的 MuJoCo 重放有模型差异。

### M2–M3 后续验收（#13、#17–20）

- [M26](M26.md) 双客户端在 B 单步与 C 两步部署均完成，四次均未达标。另有一次沙箱执行失败。C 交互工位每轮首帧可读，后续引入时序误差。目标端中断前采到的公开帧也保留。纯 JSONL 接入不能证明策略身份，正式对照须使用可信执行宿主与离线封存校验。
- [M33 深度](M33depth.md) 按文中命令改用 --depth-start 1，4 步、权重 1 和 625。387b45f 的 m33d.bBjL4r 把约 84.42 m 的远平面当成桌面，留出深度 MSE 约 572 m²。ebbc30e 排除低于桌面 20 mm 以上的深度，m33d.u1NLsD 重新从同一初值训练。两组均选第 2 步。未更新、仅轮廓、组合监督的留出轮廓误差 0.391164、0.408640、0.404752，深度 MSE 依次为 4.44009、4.55484、4.52979 乘 10⁻⁵ m²。两组拟合各用 3.49、1.86 s，冷启动计入第一组，各评分约 0.108 s。组合监督仍未超过初值。
- [M34](M34.md) 在 3593c71 的 radar m34.ZBwgtt 使用同一初值。实时第二段瞄准 (−0.034,90) mm，留出轮廓 0.391164 到 0.390931。固定 continuous 回放第二段出现无可见前景帧，保留第一次更新并停止，未对不完整轨迹评分。两者各自留档。
- [M35](M35.md) 多假设与 [M36](M36.md) 独立操作已在相同工位跑通。后者给出两轮操作、分支残差、预算、冻结收据、留出评分和失败记录的复核方法。各模块文档中早期的待验收项以这里和 M36 为准。M3 的结论限于开发样例的可复核性。尚未证明主动选动作或物性更新能提高泛化和部署表现。

### 同一隔离线程的 Push-to-Pose 验收

6ce1f6d 在同一台 Panda 工位、同一个临时 Agent 线程上串联 M36 的探索、任务揭示、两次计划和部署。开发对象与 M36 一致，主协议 B 档，seed 22，16 s 每阶段，K=2，1 ms 控制步。探索 14.6 s，帧号沿用 M36。两次部署各 9350 步含稳定等待，阶段内视频帧 0–93。启动前一次预检发现未跟踪的可视化文件，记录于 accept.niJHXo，未启动目标。用同一提交的干净工作区复测，Mac 归档为 ~/Documents/tmp/neural-wm-active-real2sim/accept.gmthk6，radar 私有工位目录为 isolated.dtTfSw。评测端复核方法日志链、工位双向数据、模型和每次实际命令，工位 SHA-256 为 6983f3a3764825fb1948f1f6abb1118729a1bd188c8fda161df7f7a130fdbdec。

操作端在冻结前没有目标信息。揭示后 Agent 自行估计平移，假设初始朝向不变。每次仅预演一个命令方案，按 M35 近似模型返回三组预测，选定后按内容摘要绑定两段 L1 命令。沿途关节伺服闭环，物体层面单次部署开环。协议的 closed_loop 权限不代表策略实际使用了视觉反馈。部署间返回图像，允许调整下一次方案。两次均主动停止，IoU 为 0.659381 和 0.758023，低于 0.80。重置初态不同，不能把差异归因于学习。仅在结束后用 M36 的 held01 比较同轨迹三分支平均，轮廓误差 0.293462 到 0.294061。单一开发场景未显示物性更新改善迁移。

复现沿用 [M36](M36.md) 的 Mac 环境和预检路径，在干净且同版的两端运行。离线检查读取私有工位流，严禁作为 Agent 工具。失败时保留 operator 和私有日志。完整试验的离线示例：

~~~sh
set -eo pipefail
export CODEX_HOME=/Users/m1zu/.codex-spray
base=$(ssh radar 'cd ~/ws/neural-wm-runs/active-real2sim && pwd')
work=$base/code/experiments/active_real2sim
F=$(mktemp -d "$HOME/Documents/tmp/neural-wm-active-real2sim/accept.XXXXXX")
R=$(ssh radar "cd $base && mktemp -d isolated.XXXXXX")
station="cd $work && MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 0-1 ~/ws/.venvs/mesh/bin/python -Bu m24_life_demo.py serve --protocol main --task pose --panda ~/ws/asid/env/robot/inverse_kinematics/franka/panda.xml --audit ../../../$R/audit.jsonl --profile B --seed 22 --budget-s 16"
python3 -B m25_demo.py trial --acceptance --trace "$F/operator" --station "$station" \
  --private "$work/m21_panda.py" --evaluation "$base/life.XAvdaa/pose.audit"
ssh radar "cat $base/$R/audit.jsonl" | python3 -B acceptance_check.py "$F/operator" > "$F/eval.json"
receipt=$(jq -er .frozen "$F/eval.json")
ssh radar "cd $work && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 1 ~/ws/.venvs/mesh/bin/python -B m36_score.py /dev/stdin $receipt ../../../held01.S4djij/public.jsonl" < "$F/operator.frozen" > "$F/score"
python3 -B acceptance_video.py "$F/operator" "$F/media"
python3 -B acceptance_overlay.py "$F/operator" "$F/replay.png"
python3 -B -c 'from acceptance_overlay import *; d=Path(sys.argv[1]); outcomes(d/"operator",json.loads((d/"eval.json").read_text())).save(d/"outcomes.png")' "$F"
~~~

影像以 10 Hz 播放，更新停留各 4 秒。replay.png 的蓝绿色边界是估计包围盒顶面投影，标注损失覆盖整个片段。outcomes.png 和 eval.json 只供实验结束后的评测者查看。该接入使用受限的轨迹策略，未训练 RL，也未验证任意外部方法的代码身份或实现跨策略的统一算力计费。

### A/B/C 复验与辨识改进

沿用 ADR-0006/0007。参考世界仅提供观测，估计世界重放编码器 FK。物体、seed 22、B 档、控制步长、train01 与 held01 的摘要和 16 帧索引沿用上文与 M36.md。以下实验使用已有开发样本。没有用留出分数选迭代，亦没有新的跨对象测试。Mac 目录 ~/Documents/tmp/neural-wm-active-real2sim/abc.SxChJ6。基础改动在 724fde2。

**A　协议。** acceptance_check 增加单线程工具调用、阶段顺序、传感字段、预演命令、冻结与最后计划、部署权限、轨迹执行步数校验。归档 accept.gmthk6 的 50 条请求和应答经新状态机重放，日志末端摘要及两次绑定与原 eval.json 一致。原始私有审计保存在 radar，本次未重新读取。检查器专用于两次正常结束的完整会话，不能代替运行时隔离，也不能用它过滤掉失败部署。

**B　几何。** geometry_ab 从同一个公开首帧重建 M31，将旧 mesh_asset.partition 应用于观测足迹。两个版本共享 0.2 kg 均匀密度初始惯量与几何坐标系。20 行盒和 2 个合并盒的面积均为 0.019 m²，足迹之间的 IoU 为 1。合并盒使用局部高度中位数，内部接触边界和高度均会变化。另设显式先验实验，重用旧 160 mm 开发场景的 SAM/Hunyuan 登记资产 m14b-mesh-v1/0/asset.npz（SHA-256 9f8c776e0cb1c0bfc0ee209b069818559f71bb44b347af1c3d2c9c1dd3c22640），假设轴对齐并按当前观测包围盒缩放。导出 prior_mesh.npz 和 prior.json。仅用后者的碰撞盒顶面做拟合，未重跑生成模型，该先验不进入盲测。

**C　反传。** inertial.rollout 以 10 ms 步长积分平面质心、速度、偏航、角速度。固定 4000 N/m 工具接触刚度、12 mm 工具半径、软接触门和近似滑动阻力。最近盒选择分段可微。工具恢复系数是等效接触参数。假设刚度和固定惯量会影响质量敏感度。工具摩擦、桌面摩擦、质心 XY、质量、Izz 与工具恢复系数共七项通过短合成片段的自动微分和中心差分对照。没有验证全局可辨识性或真实材料参数精度。

视觉损失为归一轮廓误差加 625 倍深度 MSE（m²），使用顶视深度提取的前景与遮挡规则。默认 soft，另支持 nvdiffrast 三角形顶面抗锯齿，未做 RGB 光度优化。visual_refine 按量纲归一梯度，在物理边界内试步，拒绝变差的提案并缩小半径。每段最多五次提案，保留该段训练目标最优状态，跨段传递物性和估计位姿。仍可能遗忘前段证据。可在 M36 的 trial --acceptance 命令追加 --compact --refine-steps 5 使用新版软渲染路径。旧入口默认保持原行为。新版预演和拟合共用动力学，预演使用命令插值，拟合使用实测轨迹。

单推留出轮廓误差，列顺序为不更新、一次提案、五次提案。四参数为质心 XY 和两个摩擦。新旧求解器均采用同一新优化器。

| 几何及求解器 | 初值 | 一步 | 五步 |
| --- | ---: | ---: | ---: |
| 20 盒 legacy 四项 | 0.391164 | 0.405670 | 0.405670 |
| 2 盒 legacy 四项 | 0.278961 | 0.264801 | 0.208843 |
| 20 盒 impulse 七项 | 0.158607 | 0.163009 | 0.164653 |
| 2 盒 impulse 七项 | 0.109358 | 0.113226 | 0.113183 |

2 盒 impulse 只开四项，五步 0.113173。单独的 Hunyuan 先验四项从 0.096807 到 0.099605。A800 上 nvdiffrast 0.4.0、Torch 2.6.0+cu126 的 2 盒七项从 0.119737 到 0.121378，七项起始梯度均非零。不同渲染器的损失定义和栅格边界存在差异。

连续回放固定原 Agent 两次探索、三个初值及开放的四项参数。按先后次序处理公开记录，冻结后独立评分。先平均三个分支的预测轮廓，再计算留出误差。不更新、每段一次提案、每段五次提案分别为 0.115731、0.113199、0.102095。五步后各分支为 0.106375、0.116678、0.125772。第二次探索的横向转动仍有明显误差。重放原策略提案所得三分支平均前向位移约 143、108 mm，未再次执行策略。旧部署的私有原点位移与预测格点面积中心略有区别。没有新的成功率。

~~~sh
set -e
base=$HOME/Documents/tmp/neural-wm-active-real2sim
d=$(mktemp -d "$base/abc.XXXXXX")
train=$base/train01.f7rwY2/public.jsonl
held=$base/held01.Ok1ds3/public.jsonl
python3 -B geometry_ab.py "$train" "$d/g" --prior "$base/m14b-mesh-v1/0/asset.npz"
# rows、partition 或独立先验 prior。legacy 只用前四项。GPU 对照加 --renderer raster
python3 -B abc_demo.py fit "$d/g/partition.json" "$train" "$d/fit" --solver impulse --steps 5 \
  --open table_friction com_x com_y tool_friction mass Izz tool_restitution
python3 -B abc_demo.py score "$d/fit" "$held" "$d/held"
trace=$base/accept.gmthk6/operator
python3 -B abc_replay.py "$trace" "$d/continuous" --steps 5 > "$d/receipt"
python3 -B m36_score.py "$d/continuous/model" "$(cat "$d/receipt")" "$held" > "$d/score"
python3 -B abc_plot.py "$trace" "$d/continuous/replay" "$d/comparison.png"
~~~

### 联合拟合、公开观测建场和程序策略开发回归

工作假设为标定桌面上有一个平放的低矮物体。所有坐标、深度及尺寸用米，角度用弧度。物体、train01 与 held01 的文件摘要、取帧和 100 Hz 实测 FK 规则沿用 M36。先用训练轨迹更新并冻结，留出轨迹仅供离线评估。开发数据已反复查看，不能当独立测试集。归档位于 Mac 的 ~/Documents/tmp/neural-wm-active-real2sim/joint.Ni8wpR。

**连续轨迹**。在原两次探测上，第二次以第一次的拟合结果作为物性初值，拼接 100 Hz 的推杆位置，去重交界帧，从初始物体位姿重新积分。合计 31 个顶视监督帧，梯度经过两段轨迹。两段必须同一时钟且接缝 TCP 偏差不超过 2 mm。未复位。旧三假设、四个开放参数，五次试步。留出动作先平均三张预测轮廓再算误差，不更新 0.115731，逐段 0.102095，联合 0.100387。M25 开启方式是 trial --acceptance --compact --refine-steps 5 --joint。abc_replay 与开发回归均不调用 Agent。

~~~sh
base=$HOME/Documents/tmp/neural-wm-active-real2sim
d=$(mktemp -d "$base/joint.XXXXXX")
python3 -B abc_replay.py "$base/accept.gmthk6/operator" "$d/continuous" --joint --steps 5 > "$d/receipt"
python3 -B m36_score.py "$d/continuous/model" "$(cat "$d/receipt")" "$base/held01.Ok1ds3/public.jsonl" > "$d/score"
~~~

**静态资产**。public_asset.py 先用 M31 恢复足迹。两路相机各取第一张同步画面，按深度反投影并按足迹裁取点。915 个顶视点和 3879 个腕部点，3 mm 体素去重至 3043 个高斯。半径参数 2.6 mm，各向同性，不透明度 0.85，颜色来自观测。gsplat 1.5.3 随刚体运动渲染前景 RGB、累积深度和 alpha。桌面补齐透射深度，遮挡和有效像素规则沿用 M33。损失为轮廓项、625 倍深度项和遮罩前景 RGB 均方残差。碰撞继续用双盒。高斯位置、尺度和颜色未训练，未补全不可见面。单推七项五次试步，训练目标 0.435276 → 0.422229。留出轮廓 0.263241 → 0.279216，前景颜色 0.131225 → 0.135167。训练改善未迁移。

~~~sh
# Mac 生成 Gaussian 输入。radar 可用已安装 SAM 和 Hunyuan 的 mesh 环境额外生成网格
python3 -B public_asset.py "$base/train01.f7rwY2/public.jsonl" "$d/asset"
# radar 的 active-real2sim 输出根目录，使用未占用的输出名
OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" \
  nice -n 12 taskset -c 3-7 ~/ws/.venvs/mesh/bin/python -Bu code/experiments/active_real2sim/public_asset.py \
  train01.eJqFga/public.jsonl hy01 --weights ../mesh-v2/models --device cpu --steps 12 --resolution 128
# GPU 端在各自环境运行。C 为实验代码目录。输入为上述资产和固定摘要的公开日志
python -B "$C/abc_demo.py" fit gaussian.json train.jsonl gs-fit --renderer splat --steps 5 \
  --open table_friction com_x com_y tool_friction mass Izz tool_restitution
python -B "$C/abc_demo.py" score gs-fit held.jsonl gs-held
python -B "$C/asset_preview.py" gs-fit held.jsonl gs-frames.npz
~~~

**程序策略**。开发者使用公开客户端，固定复用既有探索动作和三个初值。每个种子各跑两个独立会话，每个会话 K=2。工位版本 ee4fa79，m24.1 主协议 B 档，Panda，16 s 预算，1 ms 控制步。14.6 s 连续探索，任务揭示后每次部署 9.7 s。重建用 compact，参数为质心 XY 和两个摩擦。通过顶视图橙色物体与青色标记的上边缘估计偏航和位置，假设初始朝向近似平行、向前推且横杆可见。比较 15 条直推轨迹在三个估计模型下的位置与偏航代价。执行至六成时再次观察并修正终点，单轴最大修正 15 mm。候选预演使用未分段的匀速轨迹，实际执行含中途停顿。未做 RL 训练。

- 初版 7d934a3 仅反馈位置，seed 22 的 live 对应 radar dev.DJzYhk，两次 IoU 0.72296 和 0.74558，均失败。
- 新版 2c16a47 加入方向反馈并细化候选，seed 22 的 angle 对应 dev.JlovXl。初值对照 initial 对应 dev.0QFSAM。初值 0.88303、0.72435，更新 0.89825、0.72435。
- seed 23 的 angle23、initial23 分别对应 dev.yOCGPr、dev.7e0yK1。初值 0.86864、0.79517，更新 0.86864、0.82712。
- 两组都运行了同样的辨识，区别仅在规划用初值还是拟合值。配对检查覆盖日志哈希链、冻结模型、策略文件、部署绑定、请求类型序列和任务起始传感器包。站端自行计算审计摘要并回读打分。未建立独立信任根，未使用 M25 隔离 Agent。不要将这四个起点的通过次数解释成泛化成功率。旧 accept.gmthk6 的私有记录本次已与 radar 重新核对，输出和旧 eval.json 字节一致。

~~~sh
# Mac 实验目录，radar 工位就绪后运行
for seed in 22 23; do
  python3 -B developer_station.py "$d/fit$seed" --seed "$seed"
  python3 -B developer_station.py "$d/init$seed" --seed "$seed" --initial
  python3 -B developer_check.py "$d/fit$seed" "$d/init$seed"
  python3 -B developer_preview.py "$d/fit$seed/outcomes.png" --run "$d/fit$seed"
  python3 -B acceptance_video.py "$d/fit$seed/trace" "$d/fit$seed/media"
done
~~~

**Hunyuan 实测**。radar hy01 在 ee4fa79 下读取当前公开相机对，用顶视点提示 SAM2.1，在顶视单张 RGBA 上运行 Hunyuan3D 2.1，种子 42、12 步、分辨率 128、CPU float32。出现 sam2_video 配置加载为 sam2 的警告。raw.glb 的 SHA-256 为 0de3aae722eea51ae95085d68a9baa3b446d3fc212efe3020e7f9f9abd0c4de7，共 163292 面。沿用旧薄轴判别时 IoU 0.444214，未通过 0.50 阈值。原始三轴范围 1.98715、1.98646、1.98754，厚度比例失真。83b9dc7 在 hy02 对同一个 GLB 枚举三个竖直轴、正反面和四个平面转角，按观测足迹选姿态，沿三轴独立缩放到观测范围。选择轴 2，投影 IoU 0.910554，顶面高度 37.04 mm。高度由两视角点云估计。没有恢复真实背面，也没有对视觉几何求导。该分数是在配准输入上计算，不能用于证明完整形状精度。

A800 2c16a47 固定同一 Hunyuan 双盒碰撞几何，单推打开七项，最多五次试步。完整表面和双盒顶面均用 nvdiffrast，七项初始梯度均非零。完整表面训练目标 0.179798 → 0.178699，留出轮廓误差 0.184000 → 0.191974。双盒训练目标 0.161486 → 0.161296，留出轮廓 0.165444 → 0.168114。以上为建场与物性学习的独立回放，未替换程序策略工位的 compact 建场。gsplat 与栅格目标、碰撞几何和观测分辨率有差异，跨表示不作直接排名。

~~~sh
# radar 保留已有 GLB 后单独复验。当前版本也可直接用 --weights 从头生成
OPENBLAS_NUM_THREADS=1 ~/ws/.venvs/mesh/bin/python -B code/experiments/active_real2sim/public_asset.py \
  train01.eJqFga/public.jsonl hy02 --raw hy01/raw.glb
# GPU 端使用 hy02 下的两个模型及同一组 train.jsonl 和 held.jsonl
for name in surface mesh; do
  python -B "$C/abc_demo.py" fit "$name.json" train.jsonl "$name-fit" --renderer raster --steps 5 \
    --open table_friction com_x com_y tool_friction mass Izz tool_restitution
  python -B "$C/abc_demo.py" score "$name-fit" held.jsonl "$name-held"
  python -B "$C/asset_preview.py" "$name-fit" held.jsonl "$name-frames.npz"
done
# Mac 汇总各帧。高斯为观测色，网格和盒子用高度着色
python3 -B developer_preview.py "$d/assets.png" --held "$base/held01.Ok1ds3/public.jsonl" \
  --render gsplat "$d/gs-frames.npz" --render surface "$d/hy/surface-frames.npz" --render boxes "$d/hy/mesh-frames.npz"
~~~

### 同一工位的建场、拟合、部署对照

本机输出 ~/Documents/tmp/neural-wm-active-real2sim/routes.Dr9dpK。延续上一节的 seed 22、B 档、两次连续探测、三个初值、四个开放参数、每段五次试步，任务揭示前冻结。使用同一份程序策略，直推中途视觉反馈。每行两次 9.7 s 部署。无 Agent、无真机。旧 compact 使用上节 angle，route_preview 会逐条核对探索期请求和回复及任务开始画面。共同探索序列的摘要为 81342e44c0aaf2d95052d01107f54aff1fdd5111418193368915843644349db8。

| 路线 | 统一留出轮廓误差，初值 → 第一段 → 联合 | 第一次 IoU | 第二次 IoU |
| --- | --- | --- | --- |
| compact | 0.115731 → 0.108100 → 0.100387 | 89.82% | 72.43% |
| gaussian | 0.115731 → 0.111934 → 0.102599 | 88.30% | 72.43% |
| mesh | 0.143567 → 0.145852 → 0.148384 | 86.35% | 66.24% |
| mesh-depth | 0.115731 → 0.115028 → 0.113017 | 89.82% | 72.43% |

- Gaussian 由当前首帧重建。mesh 复用上一节同一相机对生成的 hy02 配准结果。新缓存写入两路相机内容摘要，旧 hy02 只接受已核验的文件与观测摘要组合。缓存不匹配会中止。没有在每次会话重新运行 Hunyuan。mesh-depth 使用相同的完整网格渲染、双相机实测盒碰撞。碰撞盒还影响初始惯量、目标定位与接触点计算，不能把差异全部归因于求解器。
- e326a6e 的 gs 和 mesh 分别对应 radar dev.JyuFDg、dev.HCUH9F。585afcb 的 hybrid 对应 dev.nHvB2R。GPU 工作进程只接收方法侧资产、抽样顶视图、时钟、编码器和辨识任务。保留所有相机采样时刻，未入选顶视帧只传时间，省略腕部，故工作进程片段摘要不同于原始日志。c909df8 首次联调 gaussian 的 dev.QAQPUj 因远端工作目录导致版本检查失败，探索中止，未部署。
- transfer_check 用统一的 soft 轮廓渲染和各自的碰撞盒，先平均三分支预测再算误差。它测量代理几何的运动预测，不能用于比较原生渲染质量。单推旧实验的三个冻结结果在统一评分器下，保留其余更新、还原 com_x 后，Gaussian 留出误差 0.125997 → 0.109456，Hunyuan 表面 0.152804 → 0.149681，Hunyuan 盒子 0.151169 → 0.149815。替换单参数只用于离线归因。新闭环的动作、初值、参数集合和旧单推实验均不同。
- probe_check 在前一段预测末态基础上评估后一段，保留全长 100 Hz 运动，第二段只评分接缝之后的帧。--guard 可选，逐分支比较初值与更新后的轮廓加深度损失，两段均不变差且至少一段有改善才采用。仅使用探测数据，不能保证新动作泛化。旧单推三个模型离线在这两段探测上均被拒绝。新闭环离线检查只拒绝 mesh 的第一个分支。上表未启用回退。
- 另测 seed 24，guard24 与 init24 对应 dev.EYilLs 和 dev.khgHaO。初值 87.77%、78.36%，开启检查后的联合拟合 82.90%、78.36%。三个分支均通过检查，未实际回退。没有证据表明该检查提升成功率。

~~~sh
# Mac 的实验目录。先核对工位和 GPU 资源，GPU 工作区的 code 必须与本机 HEAD 一致
base=$HOME/Documents/tmp/neural-wm-active-real2sim
d=$base/joint.Ni8wpR
r=$(mktemp -d "$base/routes.XXXXXX")
# TRIAL_GPU 设置为已检查的空闲卡编号
export TRIAL_GPU
python3 -B developer_station.py "$r/compact" --seed 22
python3 -B developer_station.py "$r/gs" --route gaussian
python3 -B developer_station.py "$r/mesh" --route mesh --cache "$d/hy/surface.json"
python3 -B developer_station.py "$r/hybrid" --route mesh-depth --cache "$d/hy/surface.json"
for route in compact gs mesh hybrid; do
  python3 -B probe_check.py "$r/$route" > "$r/$route-check"
  python3 -B transfer_check.py "$r/$route/model" "$base/held01.Ok1ds3/public.jsonl" > "$r/$route-diagnostic"
done
python3 -B route_preview.py "$r/comparison.png" --run RGB-D "$r/compact" --run Gaussian "$r/gs" \
  --run Hunyuan "$r/mesh" --run 'Mesh + RGB-D contact' "$r/hybrid"
python3 -B developer_station.py "$r/guard24" --seed 24 --guard
python3 -B developer_station.py "$r/init24" --seed 24 --initial
python3 -B developer_check.py "$r/guard24" "$r/init24"
~~~

**侧推开发对照**。--lateral 仅用于上述近似平行、横杆在上的工位。绝对横向偏差达到 12 mm 才从侧面推动，随后按原有 15 个候选主推。9a51cc3 的 side 对应 dev.dTaCeO，第一次 89.82%，第二次因手臂遮挡重新定位错误，仅 13.29%，耗时 15.1 s。新版在侧推后将推杆升高移回观察位置，重估物体姿态，在预演时考虑当前朝向，沿用之前已读出的目标，并缩短第二段高位接近。默认仍为直推。

- seed 22，clear 对应 dev.a8OWBK。第一次 89.82%，第二次从直推的 72.43% 到 90.25%。
- seed 23，clear23 对应 dev.nOldbx。第一次 86.86%，第二次从直推的 82.71% 到 80.88%。
- 两组均为 compact 建场与联合拟合。第一次未触发侧推，耗时 9.7 s。第二次耗时 15.5 s，余量仅 0.5 s。不能推断收益来自物性学习，也不能外推不同形状与视角。侧推是按视觉偏差触发的固定动作，未在三假设上优化侧推本身。

~~~sh
for seed in 22 23; do
  python3 -B developer_station.py "$r/side$seed" --seed "$seed" --lateral
  python3 -B acceptance_video.py "$r/side$seed/trace" "$r/side$seed/media"
done
~~~

### Gaussian 第二推的主动选择

开发对照，非独立 Agent 验收。radar 工位 3fd193c，A800 与本机主动组 f708698，固定组 3fd193c。B 档同一 T，沿用上文 Gaussian 双盒、三假设、四参数、联合拟合与默认直推。首推后取共同估计姿态，对七条同预算轨迹预演。第二推目标 x=65 mm，y 见 gaussian_probe.py。以 100 Hz 预演中索引 315:601:10 的刚体高斯中心平面位移两两 RMS 的均值排名，最大者执行。只使用公开观测。探索后再揭示任务，评测在部署后独立执行。

本机 activegs.MzV3LY。首次主动组 dev.QSiwiJ 发生完全遮挡，未部署，保存在 occluded22。重跑两组主动探索均仅剔除第 130 帧（13.0 s）视觉项，编码器轨迹连续，端点缺失或多帧缺失拒绝。固定组没有缺帧。独立留出动作左右分别为 x=±14 mm，两侧各取帧 0,4,9,13,17,21,26,30,34,38,43,47,51,55,60,64。下表为统一软轮廓误差及两次部署 IoU。

| seed / radar | 第二推 y (mm) | 左 | 右 | 部署 1 | 部署 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 22 dev.XIUvF4 固定 | 42 | .102599 | .115344 | 88.30% | 72.43% |
| 22 dev.9FSfpU 主动 | 90 | .106802 | .107835 | 89.82% | 72.43% |
| 23 dev.iyuLzJ 固定 | 42 | .100215 | .090006 | 86.86% | 82.71% |
| 23 dev.PZB3M0 主动 | 90 | .103187 | .084436 | 78.58% | 82.71% |

离线保留首推后姿态、恢复初始物性再排名，两个 seed 仍选 90 mm。两侧误差变化方向相反，未证明学到的物性改变了探测选择，亦未证明策略获益。

~~~sh
# 在已核对空闲设备并设置 TRIAL_GPU 后，使用新的输出目录。
r=$(mktemp -d "$HOME/Documents/tmp/neural-wm-active-real2sim/activegs.XXXXXX")
for seed in 22 23; do
  python3 -B gaussian_eval.py "$r" --capture "$seed"
  python3 -B developer_station.py "$r/fixed$seed" --route gaussian --seed "$seed"
  python3 -B developer_station.py "$r/active$seed" --route gaussian --seed "$seed" --active
  python3 -B gaussian_eval.py "$r" --fixed "$r/fixed$seed" --active "$r/active$seed" > "$r/pair$seed.json"
  python3 -B gaussian_preview.py "$r" "$seed"
  python3 -B acceptance_video.py "$r/active$seed/trace" "$r/active$seed/media"
done
~~~

### 同轨迹辨识与策略首推对照

本机 ~/Documents/tmp/neural-wm-active-real2sim/paired.QOCvEJ，A800 工作区同名目录。训练 ab0548d。输入取上一节 fixed22、fixed23 两次探索的公开数据，保留初始同步双视角与两段连续 TCP（100 Hz，m），每段顶视图等距取 16 帧，接缝只计一次，实际 31 帧编号在 model 的 frames。仅训练端读取 input。离线评分重核输入摘要、留出命令与初始相机，留出帧号同上节。两个 seed 共四条留出轨迹，属于已使用过的开发集。

本轮每组一个共同初值，质量 0.22 kg，水平质心偏移为零，桌面与工具摩擦 0.4、0.45。先在双视角前景上等权拟合 RGB（Adam 12 步，学习率 .025，偏离观测色的均方正则 .01）。高斯中心、尺度、透明度与双盒不变。随后连续重放两段，一次联合拟合，最多五次物性试步。与上一节三假设、分段更新的数据不可直接排名。

| 方案 | 平均留出软轮廓误差 ↓ | 相比初值改变首推次数 / 4 |
| --- | ---: | ---: |
| 初值 | .111922 | 0 |
| 原色四项 | .108502 | 1 |
| 拟合颜色四项 | .107963 | 1 |
| 拟合颜色七项 | .111737 | 0 |
| 拟合颜色四项 RGB L1 | .106552 | 0 |

七项增加质量、Izz 与推杆恢复系数，后者均停在零。L1 参考 pin-wm-repro 4145d18 的 rendering_loss_batch，CHW 每帧平均绝对误差求和再除以通道数。保留共用深度前景与遮挡处理、31 帧、gsplat、求解器和优化器。只比较损失，未运行 PIN-WM 原系统。首推用两次部署起点各自的真实相机记录重新规划，只有 seed 23 第二个起点的两组横向改变 4 mm，未重新部署。

独立使用上节首次辨识结果，预演七个候选直到推杆退回。将高斯中心投到初始顶视相机，每点扩至 3×3 像素，排除越界候选，最大化三对预测轮廓中最小的 1−IoU。固定估计姿态，初值到更新后，seed 22 由 90 改选 70 mm，seed 23 保持 90 mm。未模拟手臂残余遮挡。在线入口为 developer_station.py 的 --route gaussian --active projected，沿用原色四参数三假设。radar SSH 握手超时，本轮只跑离线排名，未验证新动作的真实反馈。

~~~sh
# Mac。输入文件按原名传给已同步版本的 GPU 工作区，训练结果再按原名取回。
r=$HOME/Documents/tmp/neural-wm-active-real2sim/activegs.MzV3LY
d=$(mktemp -d "$HOME/Documents/tmp/neural-wm-active-real2sim/paired.XXXXXX")
for s in 22 23; do
  python3 -B paired_fit.py export "$r/fixed$s/trace" "$d/input$s"
  python3 -B paired_score.py "$r" "$s" > "$d/rank$s"
done
# A800 已配置的 gsplat 环境中，C 指实验代码目录，D 指新运行目录。
for s in 22 23; do python -B "$C/paired_fit.py" train "$D/input$s" "$D/model$s"; done
# Mac
for s in 22 23; do python3 -B paired_score.py "$r" "$s" --model "$d/model$s" > "$d/score$s"; done
~~~
