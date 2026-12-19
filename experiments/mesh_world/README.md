# Mesh World · 单物体滑动 v2

[实验边界与系统目标](../../docs/adr/0005-mesh-world.md)。初始标定 RGB-D 只用一个视角。校准用固定相机的一段 RGB 视频和已知释放速度。冻结相机、几何、质量和实体归属，仅估计物体与桌面间的等效动摩擦系数。V2V 只读取冻结后的输出。

| 组 | 几何 | 校准监督 |
| --- | --- | --- |
| A1 | 已知盒 | Blender 实例标签 |
| A2 | 已知盒 | SAM 2.1 |
| B1 | SAM + Hunyuan3D 2.1 + 深度配准 | Blender 实例标签 |
| B2 | 同 B1 | SAM 2.1 |

B 组建场不使用标签、三维真值或手填尺寸和位姿。首帧深度中高于桌面 5 mm 的区域提供正点，之后只用上一帧的 SAM 掩码提示。两个片段共享首帧，网格只生成一次。Hunyuan 使用种子 42、30 步、引导强度 5、八叉树分辨率 256。Blender 将网格简化到约 256 个三角面。假设直立盒的最薄轴竖直，标定已知，水平桌面占主要背景，顶面可见。深度顶面的最小面积矩形提供平面内尺度、中心和朝向，顶面与桌面高差提供高度。按轴缩放生成网格，再由其局部包围盒派生碰撞体。长轴仍有 180° 歧义。

## 数据、划分与评价

- 使用启用 Principled BSDF 的彩色合成采集版本（84dea16），与早期灰度采集分目录。z 向上，米、秒、千克，姿态为 wxyz。参考盒 22 × 13 × 7 cm，质量 1 kg。PyBullet 与 MJX 都以 240 Hz 推演，第 0–240 步每 8 步采一帧。Blender 输出 256 × 160，30 Hz，帧号 0–30，深度是光轴距离。相机及动作定义见 world.py。
- 参考摩擦 0.18、0.32 分开拟合。各自只观察一次 (0.95, 0) m/s 滑动，分别从 0.11、0.42 开始。解析基线将前 7 帧的掩码质心反投影到质心高度，以已知初速度拟合减速度。其余方法使用全部 31 帧。质心像素距离平方除以 400，轮廓为 1 减软 IoU，联合损失取两者之和。nvdiffrast 抗锯齿轮廓对位姿求导，乘以 MJX 前向导数。棱锥接触，有界 L-BFGS-B，范围 0.07–0.5，最多 20 步。保留异常停止。
- 冻结后用 (0.6, 0)、(1.15, 0)、(0, 0.85)、(0.65, 0.65) m/s 四个新动作，等权平均各自的三维质心 RMSE。另测静止。逐动作记录末帧误差、停止帧差、最大穿透和最大转角。停止由水平帧间速度最后一次超过 0.02 m/s 推断，末帧仍移动记空。这些动作已用于开发诊断。
- inversion.py 单独使用 MJX 和二值化的 CPU 凸轮廓生成监督。CPU 光栅化近似只支持凸投影，边界宽度 0.55 px。早期 A1 的 evaluate.py、check.py、replay.py 分别用于 CPU 梯度检查、回归和摩擦锥诊断。椭圆锥求导曾出现 NaN，仅用于冻结后回放。

## 复现

在 experiments/mesh_world 下执行。每次使用空目录。两端 D 指各自的数据目录，P 指对应 Python。Mac 使用 Python 3.11、PyBullet 3.2.7、Blender 5.2.2、FFmpeg，另需 trimesh。两端使用 NumPy 2.4.6、JAX 0.10.2、MuJoCo/MJX 4.1.0、Torch 2.6.0、SciPy。radar 使用 Python 3.12.3、CUDA 12.4、torchvision 0.21、transformers 4.57.6、nvdiffrast 0.4.0、diffusers 0.38.0、hy3dshape（Hunyuan3D-2.1 82920d6）与 EdenLive（2ea0162，含配置文件）。

Mac 生成参考与独立诊断。

```sh
set -e
P="$HOME/Documents/tmp/wm4c/mj/bin/python"
export PYTHONPATH="$HOME/.cache/uv/archive-v0/YCDh3mNQv4zBVYf1"
D=$(mktemp -d "$HOME/Documents/tmp/wm-mesh-v2.XXXXXX")
BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
"$P" -Bu world.py "$D"
"$BLENDER" -b -t 4 --factory-startup --python-exit-code 1 -P capture.py -- "$D"
"$P" -Bu observations.py "$D" "$D/observations.npz"
"$P" -Bu inversion.py "$D"
```

仅传 observations.npz 和独立的 labels.npy 至 radar。设置 M 为权重根目录。ModelScope 的 facebook/sam2.1-hiera-large 放入 sam，Tencent-Hunyuan/Hunyuan3D-2.1 的 hunyuan3d-dit-v2-1 子目录保留在 hy 下，VAST-AI-Research/EdenLive 放入 eden。校验值见 weights.sha256。

```sh
set -e
P="$HOME/ws/.venvs/mesh/bin/python"
M="$HOME/ws/neural-wm-runs/mesh-v2/models"
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
"$P" -Bu reconstruct.py sam "$D" --weights "$M/sam"
"$P" -Bu reconstruct.py shape "$D" --weights "$M/hy"
```

取回 sam.npz、input.png、raw.glb 后在 Mac 简化和配准。

```sh
"$BLENDER" -b -t 4 --factory-startup --python-exit-code 1 -P simplify.py -- "$D"
"$P" -Bu reconstruct.py build "$D"
```

将 low.glb 和 body.npz 传到 radar，运行四组校准。

```sh
for g in A1 A2 B1 B2; do "$P" -Bu matrix.py fit "$D" "$g" --backend cuda; done
```

取回四个 *-cuda.json 后在 Mac 评分，生成代理视频。

```sh
for g in A1 A2 B1 B2; do "$P" -Bu matrix.py score "$D" "$g" --backend cuda; done
"$P" -Bu replay.py "$D" --group B2
"$P" -Bu video.py "$D"
"$P" -Bu verify.py "$D"
```

将 video 目录传到 radar。固定示例取第一段 B2 联合拟合、初值 0.11，使用留出快动作。软件深度缓冲渲染 512 × 320 代理画面，按 24 Hz 覆盖 0–1 秒，保存 25 帧、掩码、深度和轨迹。EdenLive 使用首帧 RGB、代理视频和固定文本，640 × 384，文本编码器放 CPU。

```sh
(cd "$M" && sha256sum -c -) < weights.sha256
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$P" -Bu eden.py "$D" --weights "$M/eden" --check
"$P" -Bu eden.py "$D" --weights "$M/eden"
```

取回 eden.mp4 后在 Mac 再运行 verify.py 并启动实验台。

```sh
test -s "$D/eden.mp4"
"$P" -Bu verify.py "$D"
"$P" -Bu demo.py "$D" 8793
```

打开 http://127.0.0.1:8793/ 。拖动旋转，Shift 拖动施加水平初速度。三列是正交投影，使用冻结的联合拟合结果。请求至首帧时间包括本地回放、传输和画布绘制调用，首次请求可能触发 JIT。下方视频为固定示例，交互不会重新训练或实时生成视频。

## 第二轮 · 摩擦锥与梯度

沿用彩色 B2 数据、网格、监督、初值与联合损失。只校准原来的 X 向动作。先确定独立动作集，再评分。速度为 0.72、1.04 m/s，方向为 10° 至 340° 每隔 30°，共 24 个动作。每种配置对两个材料和两个初值等权平均。原四动作和静止另列，程序按新 24、原四、原斜向、静止的顺序打印厘米 RMSE。停止帧差按 30 Hz 速度阈值推断。

- frozen 直接复用 B2-cuda 联合拟合值，default 取初值，oracle 只在评分时使用参考摩擦。
- guard 在独立单线程训练进程中临时替换 MJX 4.1.0 求解模块的平方根处理，在零处约定零切向导数。只影响导数追踪，退出时还原，未改动安装包。依赖 MJX 内部实现，不用于在线服务。原始 JVP、保护后的前向一致性、三个步长下的三维质心导数误差在 cone-fit.json。该检查不涵盖像素损失梯度。
- fd 仅将位姿对摩擦的导数换为中心差分（步长 1e-4），其余梯度仍经 nvdiffrast。两种新方法均使用椭圆锥拟合，全部五组分别用两个锥回放。
- reference.py 事后比较 PyBullet 平面与顶面同高的 4 × 4 × 0.1 m 桌板，频率分别为 240 和 960 Hz。比较终点垂直初速度的位移、相对理想匀减速直线的水平 RMSE、相对使用真值摩擦的椭圆锥 B2 轨迹的三维 RMSE。未用于选模。

沿用上文环境变量。radar 在原 B2 目录运行第一条，将 cone-fit.json 取回 Mac 同一数据目录后执行其余命令。实验台的 B2-cuda、B2-guard、B2-fd 显示所选材料、初值和回放锥下的 24 动作均值。固定视频仍为首轮示例。

```sh
"$P" -Bu cone.py fit "$D"
# Mac
"$P" -Bu cone.py score "$D"
"$P" -Bu reference.py "$D"
"$P" -Bu demo.py "$D" 8793
```

## 第三轮 · 陶瓷杯

合成蓝色带把手空杯，物体质量固定 1 kg。沿用 v2 的相机、两种摩擦、两种初值、采样频率、31 帧、单位和固定 X 向训练视频规格。参考由 cup_reference.py 生成，空心杯身和管状把手分别做均匀密度积分，连接处体积重叠未扣除。PyBullet 碰撞体为圆柱加 11 个球，平面支撑。参考模型、标签及三维姿态只在生成和评价时使用。只把 observations.npz 送入 SAM 和 Hunyuan。

从首帧深度拟合桌面、杯口圆和把手方向。依赖杯子直立、杯底和杯口近圆、把手可见、生成模型 Y 向上。低模约 1024 面，底圈给出中心，按径向分位数和高度配准。四组共用配准后视觉网格、质心、质量和完整惯量张量。C1 为定向包围盒，C2 为杯身圆柱，C3 为全网格单凸包，C4 为 CoACD 1.0.7 的四凸包近似（每块上限 48 点，种子 42）。四块上限可能阻止达到目标凹度 0.035。碰撞体统一落桌，使用第二轮的椭圆锥和零点梯度保护。只学习接触对摩擦，使用 SAM 联合监督。

校准后冻结参数。保留原四个平移动作与静止，另外在侧向和斜向动作上分别加 ±2 cm 偏心距。对质量 1 kg 的物体，水平冲量 J 的数值等于初速度。作用点相对质心为偏心距乘以 (Jy, −Jx, 0) / |J|，释放时角动量增量为 (0, 0, 偏心距 × |J|)。分别由各自惯量求解角速度。比较绝对质心轨迹 RMSE 和相对首帧的旋转变化之间的 SO(3) 测地角 RMSE。角度以度计，静止单列，均值保留异常停止。耗时是预热后 Mac 上 240 个物理步的单次前向中位数，不含渲染。额外以 0.005 步长扫描训练损失，仅作优化诊断。

复用前述 P、BLENDER、M 和环境变量，C 为两端独立的空输出目录。

```sh
# Mac
"$P" -B cup_reference.py "$C"
"$BLENDER" -b -t 4 --factory-startup --python-exit-code 1 -P capture.py -- --cup "$C"
"$P" -B observations.py "$C" "$C/observations.npz"
# radar 收到 observations.npz
"$P" -B reconstruct.py sam "$C" --weights "$M/sam"
"$P" -B reconstruct.py shape "$C" --weights "$M/hy"
# Mac 取回 sam.npz、raw.glb、input.png
"$BLENDER" -b -t 4 --factory-startup --python-exit-code 1 -P simplify.py -- --cup "$C"
"$P" -B cup_geometry.py register "$C"
# radar 收到 cup.npz、low.glb
"$P" -B cup_geometry.py decompose "$C"
for g in C1 C2 C3 C4; do "$P" -Bu cup.py "$C" "$g"; done
"$P" -B cup_sweep.py "$C"
# Mac 取回 parts.npz、C1.json 至 C4.json、sweep.json
"$P" -B cup_score.py "$C"
"$P" -B video.py "$C" --cup
"$P" -B cup_check.py "$C"
# radar 收到 video 目录
"$P" -B eden.py "$C" --weights "$M/eden"
# Mac 取回 eden.mp4
"$P" -B demo.py "$C" 8794
```

实验台下方为固定的离线示例，使用 C3、第一段、初值 0.42、斜向正偏心距。切换实验台参数只更新几何回放。按住 Shift 拖动可改冲量，滑条设置偏心距，参考列始终显示参考网格。

## 第四轮 · 冻结视觉的多参数校准

本轮才开放碰撞几何，扩展 [ADR-0005](../../docs/adr/0005-mesh-world.md) 的首轮边界。估计端不改动视觉网格、相机、实体身份或颜色。以第三轮 cup.npz 为固定输入，SHA-256 为 114ed9cb3b65291b5b154d2656ef253ab1b40b2ca0d0339a8d54fbb664488d86。训练数据版本 d1 由 338fb08 生成。拟合首次运行使用 5ac6cef，几何扰动对照使用 1906f5a，逐片更新使用 413d70f。后续只增加评分、验证和改变墙方向的诊断。训练不使用 V2V、物性真值、实例标签、三维轨迹或参考接触时刻。

### 假设和限制

- 复用上一轮单只直立带把杯的重建，继承圆形杯口、可见把手、水平支撑、标定 RGB-D、公制尺度、固定视角和同姿态重置等先验。固定视觉几何已由上轮生成，本轮未重新建场。拟合模块输入为三角网格、初始参考系、基准惯量及控制量，无杯口或类别判断。两个合成世界共享同一物体外形，不能证明跨物体泛化。
- 已知地球重力、水平冲量及其水平作用线、固定墙面位置和方向。作用点在真实或估计质心的高度上，水平锚点固定为重建视觉坐标系原点，力臂按各自质心修正。设置初速度时不除质量，已知冲量按 J/m 计算线速度。角动量变化为有符号偏心距乘 |J| 再减去质心相对锚点位移与 J 的叉积。名义中心冲量仅对锚点居中。
- 视觉与碰撞共享刚体运动。碰撞代理为单凸包，只开放水平等比缩放和水平偏移，未学习高度、拓扑或把手分解。质心只开放水平偏移，惯量为视觉网格均匀密度的单位质量张量乘以质量和一个正倍率。它们不强制来自同一个密度场。碰撞体尺度和偏移以视觉原点为基准，不能把倍率当真实半径。
- PyBullet 3.2.7 参考中杯身圆柱加把手球，已知桌面和挡板摩擦分别为 1 和 0.2。估计使用 MuJoCo 4.1.0 原生 CPU Newton 椭圆摩擦锥，condim=3，8 次迭代，挡板简化为无限竖直平面。物体摩擦分别乘 1 和 0.2 得到接触对摩擦。固定求解器默认法向响应。只在一次重置中使用一个位置已知的固定挡板。两端均为 240 Hz。与上一轮 MJX 自动微分不同，本轮以实际重放的有限差分估计敏感度，nvdiffrast 只做前向掩码渲染。
- 两个参考世界的摩擦和质量分别为 (0.18, 0.82 kg)、(0.32, 1.18 kg)，二者共同变化。每个世界从 0.12、0.41 两个摩擦初值出发，质量均从 1 kg 开始。边界、差分量、归一化尺度是人为优化先验，见 physical.py 的 LO、HI、SCALE。前四项分别为摩擦、质量、惯量倍率、碰撞体宽度倍率，后四项为质心 xy 与碰撞体 xy 米制偏移。偏移边界各 ±15 mm。参数开放顺序、迭代次数、阈值及损失权重都是工作假设。
- base 使用原始代理。shift 将水平尺度初值增大 15%，代理水平偏移设为 (−6, +6) mm，几何冻结组也保留该偏差。no_wall 沿用 shift，仅将第四段的残差置零，计算调用次数不变。几何扰动与去墙为追加对照。均不改变观测或物理参考。

### 划分和算法

- 见 interventions.py。每个世界校准 4 段，分别为 X 向 0.95 m/s、X 向 0.74 N·s、(0.66, 0.25) N·s 加 25 mm 偏心距、沿 Y 轴以 0.94 m/s 撞向 y=0.124 m 的墙。256 × 160，30 Hz，帧 0–30，SAM 逐帧跟踪，首帧提示沿用无墙深度，挡板位于物体后方。只取帧 0、1、2、3、4、5、7、9、12、16、22、30。拟合最小化后 11 帧相对首帧的掩码质心位移残差除以 12 px 以及 4 × 4 平均池化的绝对轮廓残差除以 8 的平方和，按帧和片段平均。
- D1 至 D4 依次开放前 1 至 4 项。八参数 joint 同时开放，staged 每两轮开放前 1、2、3、4、8、8 项。adaptive 在拼接残差上按正反差分余弦和列强度筛选，并截断小奇异值。初版高摩擦起点存在所有列均被拒绝的情况，原样保留。查看首批结果后追加 local，按各片段的正反差分一致性对灵敏度加权，最低权重 0.1，再筛弱列。local 没有用动作类别指定参数组。边界处允许单侧差分。
- 均为阻尼最小二乘，12 轮，每轮每参数两次差分、三次真实候选回放，仅接受训练损失下降的候选。八参数各方法每次拟合 229 次目标计算，每次 4 段，分阶段同样计算全部列。D1–D4 调用量为 61、85、109、133，不能按相同预算解读。记录每轮有效列、损失、奇异值和接受情况。无额外模型训练。
- TEST 为首批，REPEAT 在观察第一次失败后另外冻结用于复核，各 10 个新动作及静止，分别输出 scores.json 和 repeat.json。directions.json 是事后追加的墙朝向诊断，四面各两次，距离初始视觉原点 141 mm。三批均不用于拟合。三维质心 RMSE 含初始配准误差，角度指标为相对首帧旋转变化的测地角 RMSE，先按动作再按两个世界两个初值等权平均，静止单列。停止帧由速度阈值推断。contact_steps 为参考模拟直接记录的挡板正法向力步号。穿透按采样帧几何计算。wall_face_mm 是初态 +Y 支撑边界误差，all_faces_mm 是每度采样的 360 个水平支撑边界绝对误差均值，均比较参考碰撞体，不能度量凹陷。reset_hull_cm 仅撤回碰撞体的缩放和偏移，保留其余学习量重放，不重新校准。

### 复现

沿用第三轮环境和目录 C。Mac 上 U 是与 cup 同级的新输出目录，radar 上 U 为独立运行目录。生成端使用 Blender 5.2.2。先在 Mac 运行前五条，传 observations.npz、cup.npz 到 radar。评估端取回 sam.npz、各次拟合 JSON 和两个子目录。两端均在 experiments/mesh_world 下执行。

```sh
mkdir -p "$U"
cp "$C/cup.npz" "$C/reference.npz" "$U/"
"$P" -B series_reference.py prepare "$U"
"$BLENDER" -b -t 4 --factory-startup --python-exit-code 1 -P capture.py -- --cup --series "$U"
"$P" -B series_reference.py export "$U"
# radar
"$P" -B reconstruct.py sam "$U" --weights "$M/sam"
"$P" -Bu identify.py "$U"
for case in shift no_wall; do
  "$P" -Bu identify.py "$U" --case "$case" --methods D3 D4 joint staged adaptive local
done
# Mac
"$P" -Bu identify_score.py "$U" shift no_wall
"$P" -B identify_check.py "$U"
```

## 第五轮 · 三维质心与自动微分

使用第四轮 d1 原始文件和划分。主实验 9255469，追加高度初值对照 bfdb3c8。沿用同一陶瓷杯、两组物性、两种摩擦初值、四段已知动作、相机和 SAM、帧号、单位、掩码损失及参数范围。首帧固定视觉位姿。第九项为质心 Z 偏移，尺度 8 mm，范围 ±15 mm。无 V2V、物性真值或三维轨迹监督。评分时用参考初态质心高度减去重建视觉原点高度定义目标偏移，包含配准差异。

- 特别约定来自 cup_reference.oracle。水平冲量作用高度跟随当前质心，水平锚点固定。偏心项的数值是 arm × 速度模，非标准力矩单位约定，仅用于复现已有合成视频。第四轮估计端使用 arm × 冲量模。92b7fcf 的 e1 还将作用高度固定在视觉原点。两处差异都在 e2 修正，e1 排除在主结果外。真实数据需要单独确定作用点和冲量。不可用跨轮差异隔离自动微分效果。
- MJX 4.1.0 CPU 双精度，固定凸包拓扑，只适用平面与凸包接触，更新顶点、刚体质量、惯量、逆权重和摩擦。沿用零范数导数保护。JAX 前向自动微分求位姿对参数的 Jacobian，CUDA nvdiffrast 反向求残差对位姿的导数，链式相乘。每帧两个质心分量及一个池化轮廓残差 L2 范数，保留平方目标，改变高斯牛顿近似。44 个非首帧等权。无光流。
- 每次 12 轮阻尼最小二乘，阻尼 0.01，归一化步长上限 1，回放 1、0.4、0.1 三个倍率和原点。fixed 开放前八项，joint 开放九项，staged 每两轮开放 1、2、3、4、8、9 项，svd 保留大于等于最大奇异值 3% 的方向。尺度和阈值为实验假设。drift 为除质量和摩擦外七项相对初值的归一化位移范数，不代表真值误差。REPEAT 十个非静止动作仅诊断。
- audit 在 base、第一组物性检查每个参数，依次记录归一化步长 1e-6 和 0.01 的中心差分与位姿导数相对差异、视频损失自动微分和 0.01 差分。接触切换和轮廓可见性可能导致局部导数无法预测有限步长。附加 probe 为 joint 初始 Z 改为 ±6 mm。所有拟合仅用已有视频。

复现时 U 指向第四轮 d1，E 指向新输出目录。前四个分片为主实验，后四个为初值对照。将拟合 JSON 同步回本地同名目录后评分。

```sh
# radar
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for shard in 0 1 2 3 4 5 6 7; do
  "$P" -Bu calibrate_ad.py "$U" "$E" "$shard"
done
# Mac
"$P" -B score_ad.py "$U" "$E"
```

## 第六轮 · 跨形状配准与物性不确定性

数据 f1，初版 8633e46，追加凸包质心边界对照 39debe7。斜楔 wedge、24 边扁圆盘 puck、方台体 taper，均为合成凸刚体。物体造型、尺度、起始位置和朝向只在参考端指定。每件物体两组物性和四个动作，沿用 d1 的相机、世界划分、单位、帧号、SAM 提示、掩码损失、九参数尺度及迭代预算。训练只对已有动作拟合，无留出动作选模。参考世界逐步检查挡板正法向力，接触必须与动作设置一致。施力约定改为所有物体共用已知世界锚点 (−0.12, 0, 0.052) m，偏心附加角冲量为偏心距乘冲量大小。锚点不是建场输入，但提供了物体附近的位置信息。参考端的真值网格、初始位姿、标签和轨迹均不上传用于拟合。

1. 复用 SAM、Hunyuan 和 1024 面简化预算。capture 和 simplify 的 --cup 开关仅选用网格输入和面数。cup.npz 是兼容第五轮的文件名。配准独立于类别，不读物体名称、杯口、把手或直立轴。取简化网格凸包最多 16 个不同的大面法向作为支撑候选，各试 24 个平面转角，前 12 名细化水平平移、平面转角和统一尺度。以 32 个投影支撑方向和可见深度点到凸包表面采样点距离打分，最低点贴桌。底面选择、单凸包、均匀密度惯量初始化、单物体、已知标定和水平支撑仍是先验，不能保证静态平衡。初帧 hull IoU 比较投影凸包与直接实例标签，SAM IoU 在全部帧上平均。
2. 每物体四个分片，依次为两组物性各两个摩擦初值。每分片 joint 与 svd 同初值，另做四个独立 svd 初值实验，仅改质心高度 ±6 mm 或惯量倍数 0.75、1.25。后验诊断 inside 保留 svd 的默认初值，将质心的逐轴 ±15 mm 限制改为沿中心射线投影至视觉凸包内。其余参数界限未变。该对照在发现斜楔配准误差后添加，所有对象同一规则。多次 GPU 回放可能有微小数值差异。
3. 每次拟合保存九维物性、归一化残差 Jacobian 的奇异值和弱方向投影矩阵。弱方向对应奇异值低于最大值 3%，投影矩阵对角线为各坐标落在弱方向中的平方比例。成对初值差取四分片绝对差均值。每个物性世界的 compatible 集合保留十次固定边界 svd 拟合中损失不超过该组最优值 1.1 倍的估计，逐参数记录范围及平均弱方向占比。10% 为探索性容差。初值、更新截断、边界及配准偏差都会影响这些量，不能解释为置信区间或后验概率。

### 复现

沿用上述 Mac 与 radar 环境，F 为各自的 f1 数据目录。按顺序对每个对象设置 dir 为 F 下对应子目录。Mac 仅运行一次数据生成。每个对象仅将 observations.npz 送到 radar，取回 sam.npz 和 raw.glb 后本地配准，再将 cup.npz 送至同一对象目录。最后取回 fit-*.json 评分。

```sh
# Mac，全部物体
"$P" -B solids_reference.py prepare "$F"
# Mac，每物体
"$BLENDER" -b -t 5 --factory-startup --python-exit-code 1 -P capture.py -- --cup --series "$dir"
"$P" -B solids_reference.py export "$dir"
# radar
"$P" -Bu reconstruct.py sam "$dir" --weights "$M/sam"
"$P" -Bu reconstruct.py shape "$dir" --weights "$M/hy"
# Mac
"$BLENDER" -b -t 4 --factory-startup --python-exit-code 1 -P simplify.py -- --cup "$dir"
"$P" -B register_solid.py "$dir"
# radar
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for shard in 0 1 2 3; do
  "$P" -Bu belief.py "$dir" "$shard"
  "$P" -Bu belief.py "$dir" "$shard" --inside
done
# Mac
"$P" -B belief_score.py "$dir"
```

## 第七轮 · 被动增量物性学习

训练 ec8a6e2，离线回放 e88150d。g1 复用 f1 的三物体、两组物性、已知锚点、固定视觉、九参数、尺度与固定边界。每段独立重置刚体。每个物性世界分别按自由滑动、定量推动、偏心推动、撞挡板及其逆序学习。初始摩擦 0.25，质量 1 kg。沿用 f1 采样帧和损失。预处理载入所有 SAM 特征，更新函数仅接收当前动作与该段特征，不使用历史视频、未来动作、真值或评估结果。

- 每段最多 6 步，候选步长与第五轮相同，若无下降提前停止。plain 只传递参数。memory 在归一化参数空间叠加每段末尾的截断 Gauss–Newton 矩阵，阈值为最大奇异值的 3%。用更新前估计为中心的二次惩罚约束当前更新。不存历史残差的一阶项。该矩阵近似局部敏感度，不能解释为已校准的后验精度。
- bank 复用 memory，加入两路不同初值，质量 0.75 或 1.25 kg、惯量倍数 0.75 或 1.25、质心高度偏移 −6 或 +6 mm。各自更新并保留，以至今各片段刚学完的损失之和最小者输出。约三倍单路预算上限，不按历史重新评估或融合。初始对照统一使用默认估计。
- 12 条序列，每条四条实际拟合路径。离线重放初始和每段后的快照，比较 nvdiffrast 掩码与 Blender 直接标签。每段按帧 1–30 平均 IoU，各段和各序列等权。forget 为前三段分别取刚学完减最终的 IoU 正部后平均，改善不能抵消退步。评估对象为已见动作。两种顺序共享数据。可视化使用正序，固定相机等比例裁切，黄色轮廓来自实例标签，青色为按模拟位姿投影的网格预览，IoU 用原始分辨率光栅结果。未做 V2V。

复现时 F 和 G 分别指向 f1 和 g1 目录。同步 radar 的 G 到本地后评分。回放视频使用 Mac 上有 Pillow、NumPy 和 SciPy 的 Python 3.11、PingFang 与 ffmpeg。

```sh
# radar
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for obj in puck wedge taper; do
  for shard in 0 1 2 3; do
    "$P" -Bu incremental.py "$F/$obj" "$G/$obj" "$shard"
  done
  "$P" -Bu stream_replay.py "$F/$obj" "$G/$obj"
done
# Mac
"$P" -B stream_score.py "$F" "$G"
"$P" -B stream_movie.py "$F" "$G"
```

## 第八轮 · 从 f1 观测到可交互回放和 EdenLive

本机运行 pipeline.py。输入是第六轮标定后的 observations.npz（首帧深度、相机、两组物性各四段 RGB，动作顺序与已知锚点同 f1），不是任意格式的视频。默认示例为圆盘第一组物性，按正序接收四段观测，使用 g1 memory 的第四阶段，重放第二段水平冲量 0.74 N·s，偏心距为零。未改变优化器。只上传观测文件，取回 SAM 和 Hunyuan 网格后本地简化配准，再传回重建体供增量校准。固定模型版本和环境见前文。radar 运行已同步的 research/mesh-world 代码，目录 ~/ws/neural-wm-runs/mesh-v2，SSH 使用 radar 别名。

D 为本地 wm-mesh-v2 根目录。首次建场用新的 h1 子目录。--finish 等价于建场后执行 studio.py，生成默认代理和 V2V。若已建场则只运行 studio.py 复用已校验物性和生成缓存。实验台对未重建的对象回退到 f1 的建场结果和 g1 的正序拟合。三个对象都需要有可用数据。服务启动时加载，重建后需重新启动。

```sh
"$P" -Bu pipeline.py "$D/f1/puck/observations.npz" "$D/h1/puck" --finish
# 单独重放默认动作
"$P" -Bu studio.py "$D" puck
# 使用带 Pillow 的 Mac 环境做圆盘对照
"$P" -B studio_check.py "$D"
"$P" -Bu studio_server.py "$D" 8795
```

打开 http://127.0.0.1:8795/ 。正序学习阶段 0–4，任意水平速度或已知冲量加偏心。两侧对比同一干预下的初始与所选估计。每次从初始位姿重置，MJX 展开 1 秒，前端以 30 Hz 播放。旋转和缩放只改变预览。模型按相机标定导出固定视角，25 帧、24 Hz，512 × 320。按钮显式启动单个离线任务，将当前片段和参考首帧、通用蓝色物体提示词送往 radar。缓存按数据来源、所选物性和动作区分。更换权重、代码或相机设定时需另用输出目录。没有连续游戏状态串接、实时 V2V 或任意视角视频细化。倾覆或移出画面时固定相机可能无法生成。模型依然受第六轮场景和已知干预假设限制。

studio_check.py 对圆盘示例按 EdenLive 的 [0,6,512,313] 裁切到 640 × 384，参考视频取最近时刻帧，比较蓝色区域中心的欧氏像素差。metrics.json 每项依次为平均、最大、末帧，包含首帧。该颜色规则仅用于离线诊断。comparison.mp4 与 GIF 是同一裁切的四路慢放，原始生成保存在 h1/clips/<动作键>/eden.mp4。建场和校准墙钟时间包含传输，generation.json 包含准备远端任务到取回并解码视频的耗时，不含本地代理导出。浏览器延迟为本地请求开始到调用首帧绘制完成，不含物理模型初次编译和实际屏幕扫描时间。

## 第九轮 · 多实例、倾斜平面与接触压缩

数据 i1。参考端 toy_capture.py 使用 Blender 生成一个原创熊玩偶和一颗条纹球。7° 斜面，熊从 143 mm 释放。参考端独立实现单侧弹簧阻尼，k/m = 1600 s⁻²，c/m = 13 s⁻¹，960 Hz。观测为已标定的首帧 RGB-D 和同一固定相机的单段 RGB，512 × 320、30 Hz、帧 0–30，光轴深度以米为单位。首帧为静止释放。truth.npz 中的平面法线、状态、实例标注只用于离线评分。合成数据与估计模型共享运动假设，结果仅证明在该设定下可以校准。该轮没有验证真实布料或真实视频。

### 建场与已知限制

- instances.py 反投影后以 RANSAC 加最小二乘拟合一个主平面。前景候选按绝对点面距离而非高度符号筛选，阈值为中位深度的 0.3%。取图像四连通区域，面积下限为 16 像素和画幅的 0.08% 中较大者。每个种子独立调用 SAM 和 Hunyuan。未指定数量或类别。接触、遮挡、背景杂物和其它平面可能造成合并或误检。每个掩码只是假设中的实体。
- free_pose.py 用首帧掩码、可见深度和低模进行自由三维旋转、三维平移和统一尺度配准。采样 512 个旋转、保留十个候选细化。初态不强制落桌。动力学阶段仍采用相机侧单侧支撑，对初始穿透做最小平移纠正。每个物体有独立状态，仅计算与主平面的接触，未求解物体间碰撞、转动、堆叠或局部形变。
- compliant.py 是独立的可微降阶落体求解器。沿法线压缩整个网格，切向速度接触时衰减，平滑尺度 0.8 mm。用 SAM 包围框四边相对首帧的像素位移、JAX 自动微分及 soft-L1 最小二乘拟合正值对数参数。初值为 800 s⁻² 和 25 s⁻¹，最大观测变化不超过 3 px 时不更新。只能估计刚度和阻尼与质量的比值。静止球沿用默认值，仍有小幅重力沉降。
- 实体使用按 ID 分配的纯色，整个背景同色。EdenLive 只接收首帧 RGB、25 帧 24 Hz 的代理视频和空字符串，动态提示列表为空。无颜色提取和纹理映射。toy_check.py 使用首帧最大 IoU 匹配直接标签，代理按最近参考帧评分。toy_follow.py 对生成视频重新做 SAM 跟踪，使用首帧原始 SAM 轮廓作为提示。其输出仅估计运动一致性，不是真值。

### 复现

使用与 h1 相同的环境。I 是本地 D/i1，先创建空目录。O 为新的输出目录。实验数据按下面各阶段使用同一份观测，也可以用 pipeline.py 的 --drop 入口串联。评分时将本地参考端 truth.npz 与 observations.npz 放在同一结果目录，不将标签上传。

```sh
"$BLENDER" -b -t 5 --factory-startup --python-exit-code 1 -P toy_capture.py -- "$I"
"$P" -Bu pipeline.py --drop --finish "$I/observations.npz" "$O"
# 分步运行时，在 radar 上执行，传回 entity-* 下的 raw.glb、sam.npz、input.png
"$P" -Bu instances.py "$I" "$M"
# Mac 每个实体执行 simplify.py -- --cup 后
"$P" -B free_pose.py "$I"
"$P" -B compliant.py "$I"
"$P" -Bu toy_video.py "$I" --eden
"$P" -B toy_check.py "$I"
"$P" -B toy_follow.py "$I"
# 仅将 follow.npz 送到 radar，运行 toy_follow.py "$I" "$M/sam"
# 取回 generated.npy 后在 Mac 重跑 toy_follow.py
"$P" -Bu studio_server.py "$D" 8796
```

http://127.0.0.1:8796/drop 使用已拟合状态在浏览器中重算释放高度、刚度和阻尼变化。右侧为固定回放。滑杆范围只约束演示输入。

### 刚体对照

原单物体 MJX 支路仍使用水平面和单体配准。incremental.py 从 040f325 起默认以正值更新替代前四项固定区间，质心投影到重建视觉凸包内，碰撞偏移开放，保留原始尺度、步长、迭代预算和初值。复现第七轮时加 --legacy-box。对 f1 三个对象分别按正序运行分片 0、2，输出至 i1/rigid/<物体>，使用 memory 路径和 g1 相同比较方式。新旧两版共用相同观测。新实验台优先加载这组数据。刚体与落体两支都使用空提示和实体色代理，早期 video.py 独立旧实验保留历史着色。不要将历史带颜色的缓存与本轮对照混用。
