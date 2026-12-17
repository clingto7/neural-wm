# 6D · 分阶段校准与跨动作检验

遵循 [ADR-0004](../../../docs/adr/0004-anonymous-scene-and-world-updates.md)。本目录包含两项独立实验。客厅复用已完成的 CUDA 训练，重新采集参考轨迹并在本机推演。简单房间已在 radar 用 CUDA gsplat 重建和校准。两项均为已知归属的对照，不能据此声称已从匿名高斯发现实体。

## 客厅 · 冻结 5D 参数

固定 2026-12-17 的 wm4c 存档，使用 interactive-gs 4b8a467 的 Blender 场景。5D 的 [wide_probe.py](../wide_probe.py) 与 [spin_worker.py](../spin_worker.py) 使用已重建的高斯、已知分组、作用对象 3、相机和释放动作。人为改过球的 RGB 与局部透明度。训练仅看正面高抛 RGB，初始间隙 0.44 m、水平速度 0.67 m/s。每轮分别用前 15、23、31 帧更新 22、12、12 步。

- P 仅优化物理 46 步。S 从 P 冻结物理再更新全场景高斯 46 步。两者物理参数逐项相同。
- J 联合 46 步。K 延续 J 再联合 46 步，物理学习率上限改为 0.3。S 和 K 总步数相同，各参数组的更新次数不同。
- 另存 5C 的 C、D 和 5D 的 gated 对照。fixed_g 只将已拟合重力替换为 9.81 m/s²，不再拟合。5G 的帧来自另一版资产，仅用于复核图像误差。

[actions.py](actions.py) 固定球底离桌间隙 0、8、17、25、35、52 cm 与水平速度 0、0.19、0.38、0.55 m/s 的笛卡尔积。只有球与桌子参与碰撞。另取原 train、slow、roll 验证 Blender 直接位姿与历史记录相等、MJX 复算误差小于 1e-6。三个校验动作均不计入 24 组结果。使用释放后第 0–30 帧，30 Hz，MJX 积分 960 Hz。每次计算三维球心位置的欧氏距离均方根，再对动作等权平均。接触和停稳由轨迹判断，无 Blender 直接事件标注。

`grid.json` 含输入拟合记录 SHA-256、逐动作误差与分组均值。`rollouts.npz` 保存预测位姿。`images.json` 来自存档视频，RGB MAE 为 0–255 量纲。side 是低抛的另一机位。逐像素时间均值和去均值残差的 MSE 分解只描述图像，不能直接对应外观与物理。24 个新动作只采集位姿，不输出新渲染图像。

本机使用 Blender 5.2.2、Python 3.11.16、MuJoCo/MJX 4.1.0、JAX 0.10.2、NumPy 2.4.6。图像步骤用系统 Python、NumPy、Pillow、STHeiti 和 ffmpeg。以下从仓库根执行，D 须为新目录。

```sh
cd experiments/calibration
W="$HOME/Documents/tmp/wm4c"
P="$W/mj/bin/python"
D="$HOME/Documents/tmp/wm6-gsplat-replay"
mkdir "$D"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python-exit-code 1 -P room_capture.py -- --spin --stage-grid "$HOME/ws/interactive-gs" "$D/grid"
JAX_ENABLE_X64=True "$P" -B stages/grid.py "$W" "$D"
python3 -B stages/photometry.py "$W" "$D"
python3 -B stages/plot.py "$D"
```

## 简单房间 · 多视角重建和单视角视频

用 [motion-b-v1](../motion_b/README.md) 的 impulse，三张已标定静态 RGB-D、384×216。重新反投影、按 1 cm 体素采样并核对 215318 个种子。static 目录只存匿名种子和三个机位的 RGB、内外参。control 另存直接归属标签、已知 0.22 N·s 冲量以及机位 0 的 RGB 视频。复用 [6A](../direct/dynamics.py) 的已知半径、初态、地面和接触律。该设置刻意排除归属错误。

```sh
"$P" -B stages/prepare.py "$HOME/Documents/tmp/wm-motion-b2-v1/final/data" "$D/room"
"$P" -B stages/check.py "$D"
```

仅在具备 CUDA PyTorch、gsplat、JAX 和 MJX 的环境运行下一条命令。将 P 指向该环境，D 指向已准备 room 的目录。没有 CPU 渲染回退。

```sh
JAX_PLATFORMS=cpu JAX_ENABLE_X64=True "$P" -B stages/gs.py "$D/room" "$D/cuda"
```

- 使用 gsplat 及三机位 RGB L1 优化 600 步，每轮打乱三个视角，种子 135。固定点数，开放位置、四元数、尺度、透明度和颜色。位置逐轴限幅 12 mm，对数尺度增量上限 0.85。输出 reconstruction.pt 和匿名 anonymous.npz。
- clean 从重建直接开始。tint 仅对所有点的 RGB logits 加 (0.35, 0, −0.35)。两组使用同一份重建，无人为几何或归属变化。
- 只用机位 0 的第 0–13 帧动态 RGB MSE。P 冻结高斯，通过 MJX 位姿雅可比更新质量和重力。V 冻结物理，更新高斯并加一张轮换静态视角的等权 MSE。J 让两组同时更新，静态项只影响高斯。各组 Adam 状态跨阶段保留。
- 比较 32P、32P 后 32V、32V 后 32P、四轮 8P 后 8V、32J 和 64J。32P 与 32J 直接取对应长实验的中间状态。32J 匹配两组各自更新次数，64J 匹配总迭代数。
- 每个条件的 evaluation.json 只在更新结束后读取评估输入。比较第四静态视角 MSE、机位 1 视频 MAE 和第 0–30 帧三维球心 RMSE（cm）。impulse 同动作，velocity 与 reverse 在本实验均未参与拟合。原始 velocity 属训练集，reverse 属开发集。接触 tick 来自 MuJoCo 直接记录。测试目录中的参考位姿和事件不参与优化。

## 6F · 用重放误差调节三组更新

固定 6D 的 motion-b-v1 单球房间，reconstruction.pt 的 SHA-256 为 `5c7872cbe9107d9755d00c060ae63e5cbbc33667dd8b285210438675f9631f24`。沿用 6D 的归属、初态、动作和接触模型。记录位置用米、质量用 kg、重力用 m/s²、相机偏移用像素、速度用 m/s、冲量用 N·s。RGB 在 [0,1]，30 Hz，MJX 960 Hz。未训练额外网络。

- [adaptive.py](adaptive.py) 每 4 步复用 6D 联合 Adam 提议。将质量与重力、全场景位置与四元数及尺度、全场景透明度与 RGB 分成三组。记当前加权残差为 r，单独接受第 i 组引起的残差变化为 D_i。求解区间 [0,1] 内的连续权重 w，最小化 ‖r + Dw‖² 加 0.01 倍各列 ‖D_i‖²w_i² 之和。用真实 MJX 和 gsplat 重放混合更新，只有分数改善才接受。Adam 矩在拒绝后保留。
- 梯度只用 impulse 机位 0 第 0–13 帧以及轮换的静态视角。打分用同视频第 1、4、7、10、13、14、18、22、26、30 帧和三个静态视角，动态和静态两组总权重相同。该分数包含拟合帧和未来帧，后者属于选模输入。连续三次未改善即取此前最低分的状态，上限 64 步。固定联合轨迹完整运行以记录第 32、64 步和全程最低分。stop 仅使用触发前的历史。各方案梯度步数上限相同，额外渲染成本不同。
- 设原色、6D 色偏、球的视觉中心沿 x 平移 1 cm、动态视频中心 24 像素竖条遮挡、动态视频水平右移 4 像素五种条件。registered 复用右移视频，利用配对静态图和动态首帧相位相关修正主点。这是额外对照，不重复计入均值。校准限定整像素画面平移。所有条件冻结后才读取测试数据。
- [paired.py](paired.py) 在本机生成 4 种水平速度与 3 种竖直速度的组合，每种给定速度和等效冲量各测试一次。仅离线生成配对动作时使用参考质量。检查 MuJoCo 参考轨迹相等并保存直接接触 tick。每条轨迹独立计算第 0–30 帧球心位置 RMSE（cm）并等权平均。gap 为同对干预的两条预测之间的距离 RMSE。
- [residuals.py](residuals.py) 仅离线使用参考位姿和初始重建确定低覆盖像素（alpha 小于 0.5）。joint32 和 joint64 视觉快照来自 6D，物理参数核对后用 6F 的重复结果。此诊断不参与训练和选模。
- [coverage_probe.py](coverage_probe.py) 重跑同一联合训练。分别用当前视觉参数和始终固定的初始视觉参数评价每个物理状态，按 10 帧动态 MSE 选择最低分。covered 变体预先从初始场景移除已知运动组，排除其余背景 alpha 小于 0.5 的区域，无参考位姿。此处不改变训练梯度。该追加对照由前述诊断启发，[score_coverage.py](score_coverage.py) 用种子 617 生成另一批 12 对方向与速度各异的动作，独立报告。两批均为同一合成世界内的重置，不能作为独立世界统计。

### 复现 6F

在已部署的 radar 工作目录运行，版本为 Python 3.12.3、Torch 2.6.0+cu124、gsplat 1.5.3、JAX 0.10.2、MuJoCo/MJX 4.1.0、SciPy 1.17.1、NumPy 2.4.6。输出目录须为新目录。

```sh
cd "$HOME/ws/neural-wm/experiments/calibration/stages"
R="$HOME/ws/neural-wm-runs"
export PATH="$HOME/ws/.venvs/neural-wm/bin:$PATH"
export CUDA_HOME=/usr CC=/usr/bin/gcc-12 CXX=/usr/bin/g++-12 MAX_JOBS=3 TORCH_CUDA_ARCH_LIST=8.9 CUDA_VISIBLE_DEVICES=0
export XDG_CACHE_HOME="$HOME/ws/.cache" TORCH_EXTENSIONS_DIR="$HOME/ws/.cache/torch_extensions" TMPDIR="$HOME/ws/.tmp"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=True OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
OUT="$R/6f-replay"
nice -n 10 taskset -c 0-5 python -Bu adaptive.py "$R/6d" "$OUT"
python -Bu residuals.py "$R/6d" "$OUT"
python -Bu coverage_probe.py "$R/6d" "$OUT"
```

将输出复制到本机 F 后，从仓库根目录执行。绘图使用 macOS 系统 Python、Pillow 和 STHeiti。

```sh
cd experiments/calibration/stages
F="$HOME/Documents/tmp/wm6f-radar"
P="$HOME/Documents/tmp/wm4c/mj/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$P" -Bu check_adaptive.py "$HOME/Documents/tmp/wm6-gsplat/room" "$HOME/Documents/tmp/wm6-radar/cuda" "$F"
"$P" -Bu paired.py "$F"
"$P" -Bu score_coverage.py "$F"
python3 -B plot_adaptive.py "$F"
```

## 6G · 低覆盖区的物理梯度和首次接触

继续使用 6F 的 motion-b-v1、同一份 6D 三视角重建（校验 SHA-256）、已知运动组与球形碰撞代理。五种条件沿用 6F，去掉 registered。所有参数估计只用校准动作（球心沿 x 施加 0.22 N·s）、机位 0 第 0–13 帧和三张静态图。训练帧率 30 Hz，仿真 960 Hz。参考位姿、物性和接触事件均不进入校准。

- [routing.py](routing.py) 从质量 0.30 kg、重力大小 8.7 m/s² 开始。P 冻结高斯，J 联合优化。每次重新初始化 Adam，固定运行 64 步。full 使用原 RGB 均方误差。mask 只保留当前预测全场景 alpha ≥ 0.5 的像素，掩码不求导，分母仍为全图。fill 在预乘 RGB 上加 (1 − alpha) 乘逐像素逐通道的训练视频时间中位数，梯度经过 alpha。该近似依赖固定相机和背景可见性，不生成额外高斯。P 比较全部三项，J 比较 full 和 fill。J 的视觉梯度始终来自原 RGB 和轮换的静态图。
- 以更新前步数 0、8、16、32、48、63 拆分 full。按全图分母独立反传低覆盖和其余像素，经 MJX 位姿雅可比投影到 Adam 使用的两个坐标（每单位 0.1 kg、2 m/s²）。记录平方误差份额、梯度范数比和有符号投影 g_low·g_full/‖g_full‖²。后者可以为负或超过 1。不同于 6F 的固定参考位姿掩膜。记录每步实际参数，离线重算 Adam 更新。
- [contact_scan.py](contact_scan.py) 是单独的训练动作诊断。固定初始重建和 6D clean 的第 32 步 P 质量，以对应重力为中心 ±0.1 m/s²，每 0.0005 取一点。用原生 MuJoCo 展开并与 MJX 抽样核对，记录每个积分步直接报告的接触。比较第 14、18、22、26、30 帧平均 RGB MSE 的相邻绝对变化，并用间隔两点的网格复核。不用于选择参数。
- [tick_check.py](tick_check.py) 在四种积分频率下比较相邻预测球心，保持仿真秒数、帧号和动作固定。以 960 Hz 的 MJX 球心对重力的局部导数和向前有限差分的内积符号检验方向，分别拼接第 0–13 帧与上述五帧。窗口重叠。另对 25 条实际优化轨迹逐步计算质量和重力联合变化的一阶位移，与更新前后重放的位移做内积。每步用原生 MuJoCo 核对位姿并直接读取估计世界的首次触地时刻。该检验不等于 RGB 损失梯度检验。
- [score_routing.py](score_routing.py) 固定第 32、64 步和最后 16 步物理参数均值，再生成种子 6701 的 24 对留出干预。水平方向均匀，水平速率 0.35–0.98 m/s，竖直分量 −1 至 1 m/s。每对分别设初速度与给等效冲量。仅离线生成配对及参考轨迹时使用真值。在 960 和 1920 Hz 分别以相同频率生成参考和预测。960 Hz 参考逐条核对原始房间，预测逐组抽查第一对 MJX。以参考世界第一次检测到接触的零基积分步 t 分段，经过不超过 t 次积分的帧为撞前，其余帧为撞后。每条轨迹独立计算 0–30 帧三维位置 RMSE（cm），动作和条件等权。全部动作共享同一房间，不视作独立世界。

### 复现 6G

radar 沿用 6F 环境变量和工作目录。首次使用空输出目录，重复执行将跳过已完成的 64 步轨迹。

```sh
OUT="$R/6g-replay"
nice -n 15 taskset -c 0-5 python -Bu routing.py "$R/6d" "$OUT"
nice -n 15 taskset -c 0-5 python -Bu contact_scan.py "$R/6d" "$OUT"
```

将 JSON 输出复制到本机 G 后，从仓库根目录执行。

```sh
cd experiments/calibration/stages
G="$HOME/Documents/tmp/wm6g-radar"
P="$HOME/Documents/tmp/wm4c/mj/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$P" -Bu tick_check.py "$HOME/Documents/tmp/wm6-gsplat/room" "$G"
"$P" -Bu score_routing.py "$G" "$HOME/Documents/tmp/wm6-radar/cuda" "$HOME/Documents/tmp/wm6f-radar"
python3 -B plot_contact.py "$G"
```
