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
