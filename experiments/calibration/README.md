# Neural WM · 校准实验台

在仓库根目录运行（本机 macOS arm64，Python 3.11）。局部 CFLAGS 用于绕开 PyBullet 自带 zlib 在 macOS 上的 fdopen 头文件冲突。

```sh
bounce() {
  CFLAGS="-include stdio.h" uv run --no-project --python 3.11 --with pybullet==3.2.7 --with numpy==1.26.4 --with torch==2.7.0 python -B experiments/calibration/bounce.py "$@"
}
bounce --evaluate
bounce --evaluate --target 0.7634
bounce
```

打开 http://127.0.0.1:8765/ ，从顶部切换滑块、视觉、梯度实验（端口占用可用 `bounce --port 8766`）。四页共用服务，均为预计算回放，不支持中途施力。

## 5E v1 · 本机交互实验台

几何与物性各自保存在观测快照中，刚体状态由每个浏览器标签页独立维护。使用下节已有 support 和 5C 的 spin 产物。工作目录从仓库根目录开始。本机已有 unified 产物时只需启动最后一行。

```sh
cd experiments/calibration/unified
root=/Users/m1zu/Documents/tmp/wm4c
py="$root/mj/bin/python"
"$py" -B prepare.py "$root"
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -t 5 --python-exit-code 1 -P backdrop.py -- /Users/m1zu/ws/interactive-gs "$root/unified"
"$py" -B appearance.py "$root"
"$py" -B check.py "$root"
"$py" -Bu serve.py "$root" 8787
```

[打开实验台](http://127.0.0.1:8787/) · 空格播放或暂停，R 重置。正面与侧面拖动改变高度，俯视拖动改变桌面位置。松手从静止释放。右向冲量为标准球 0.065 N·s，探球 0.024 N·s。每轮最多 10 秒。选择动作、观测或物性时重置，切换视角或外观保留状态。初始及后续阶段均显示移开遮挡物后的可操作支撑面，未知区域不建碰撞体。

- 代理几何来自 map0–3.npz 的支撑矩形。相同矩形驱动静态渲染、前景深度测试和 MuJoCo。桌面颜色由已观测高斯核归一化重采样，三机位 Blender 背景提前渲染。其余房间为视觉背景。茶叶盒和汽水罐用已知大致位置选择深度连通域生成固定包围盒。木块、杯子是先前观测的遮挡物，未加入交互场景。
- 5C D 的阻尼与摩擦从 spin/fit.json 读入，作用于标准球与支撑面。球半径、质量、初态、重力和刚度沿用 5C。单独的探球动作使用固定材质、质量、配色。原生 MuJoCo 4.1.0 每秒 960 步；每次请求从客户端的位姿、速度和求解器热启动状态推进。没有在线训练或自动选参。
- Sentry 原始 joint.pt 本轮不可用。动态标准球采用已知球面上的 4096 个局部高斯。位置由斐波那契球采样，宽度固定。初始颜色来自 5C train-initial 预测画面与预测位姿。更新颜色来自 train.mp4 及最终支撑面与 D 参数重放的位姿，使用可见球面稀疏核拟合。未覆盖部分取中位色。未加载原始联合场景权重，无留出图像、真值轨迹参与拟合。三机位均为正交相机。当前版本以浏览器归一化表面核和静态深度测试近似渲染，不可用于衡量原 gsplat 的保真度。
- checks.json 中 throw 是原 train，slow 与 roll 是留出动作。每组为默认和已校准物性下 31 帧球心三维 RMSE，单位 cm。参照原 Blender 动作，参考桌面无真洞，动作避开新增真洞。每个条件重复两次检查确定性。探球按真洞、原球位、原杯位、旧桌面顺序评分。双球接触直接取引擎 contact，单位 ms。与 5D 探球初测的积分步长和接触锥不同。

## 5D 与 5E 初测 · 2026-12-15

两个独立测试。第一个保留 5C 的实例与碰撞体，第二个独立从 RGB-D 构造支撑代理。二者还没有接成持续运行的系统。所有命令从仓库根目录进入实验目录，使用本机 5C 的 MJX 环境和现有 spin 目录。

```sh
cd experiments/calibration
root=/Users/m1zu/Documents/tmp/wm4c
py="$root/mj/bin/python"
"$py" -Bu wide_probe.py "$root"
"$py" -Bu sensitivity.py "$root/wide"
"$py" -Bu wide_probe.py "$root" --gated
uv run --no-project --python 3.11 --with pillow==13.0.0 --with numpy python -B wide_check.py "$root"
uv run --no-project --python 3.11 --with pillow==13.0.0 --with numpy python -B wide_check.py "$root" --gated
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -t 5 --python-exit-code 1 -P support_capture.py -- /Users/m1zu/ws/interactive-gs "$root/support"
"$py" -Bu support_map.py "$root/support"
uv run --no-project --python 3.11 --with pillow==13.0.0 --with numpy python -B support_movie.py "$root/support"
```

### 全场景参数压力测试

Sentry 渲染器版本 wm-wide-v1。分辨率、帧号、动作、5C 的初始色偏和密度扰动、联合重建权重及评分见下节。保留 ID 和球桌固定碰撞几何，其他物体仍是静态背景。全部 513125 个高斯可更新 RGB、不透明度、中心、三轴对数尺度和四元数，Adam 步长依次为 0.095（RGBA）、0.00025、0.012、0.008。不做增删或多视角回放。变化计数阈值为任一参数绝对变化超过 1e-6。

- 动力学向量为阻尼、摩擦、重力大小 (m/s²)、刚度和球质量 (kg)，初值 (110,0.006,9.81,40000,0.18)。更新质量时同步缩放惯量及逆权重。P 只更改物理，S 从 P 后切换到全场高斯，J 从初始开始联合，K 从 J 接着跑。每段 46 步，K 将物理学习率上限改为 0.3 并保留高斯 Adam 状态。S 与 K 各用 92 步，包含前一段。fit.json 保留日志和变化量，未导出全量更新权重。计时不含预热、视频导出及评估。
- sensitivity.py 在默认状态计算预测位姿雅可比，用相对参数的 10% 尺度归一化，以质心位移及球缘绕 y 轴转动弧长构造运动矩阵。unique_mm 表示其他列系数限制在 ±1 时的拟合残差，representatives 以最大剩余列范数逐次正交化，低于 0.5 mm 停止。两种指标仅为局部近似。碰撞切换处导数可能很大，数值不能当作真实大扰动预测。--gated 为附加探索，在每段前缀起点重算代表列，只有这些物性参与 J 更新。选参只用 train，roll 灵敏度仅离线诊断。

### RGB-D 支撑面与多刚体回放

- 新建 Blender 客厅变体，在木块下开 12 cm 方孔。顶视正交相机 z=2.4 m，380×220，5 mm/px，Cycles RGB 和射线光轴深度（米）。帧 0 初始，帧 1、2、3 依次移走球、杯、木块。仅建模最大水平支撑层。无实例标签、桌面高度、缺口坐标输入。用首帧深度峰附近点拟合平面。9 mm 内回投为切平面固定核高斯，旧样本更新颜色，新样本加入，σ=4 mm。比平面远 18 mm 以上记为空，近处遮挡保留未知。核覆盖大于 0.55 并取最大连通区域，矩形分解为 3 cm 厚代理。未知处暂不建碰撞体。fill 对照填满初始内部缺口。另测 3 个随机种子的 2 mm 深度噪声和 5% 丢失。
- 每次更新后重置原生 MuJoCo，只做前向评分。1 ms 步长，0–500 ms。半径 25 mm 的探球从 z=0.98 m 落向原球位、原杯位、真洞、旧桌面。support.json 按该顺序报告末高度超过 0.69 m。另将两个 30 mm 半径球置于 x=0.075、0.22 m，y=−0.10 m，z=0.7505 m，左球初速 +0.62 m/s。碰撞由引擎 contact 直接记录。support.mp4 上排真实合成相机帧，下方是模拟示意回放。位置只用于评估。此项不训练碰撞梯度，未恢复其余物体，也未用 V2V 伪造深度。

## 5C v1 · 同一刚体的高斯外观和物性

沿用下节联合权重与 Sentry 环境，工作进程标签 wm-spin-v1。Blender 5.2.2、MJX 和 ffmpeg 环境沿用客厅实验。选择新目录。离线拼图使用本机 STHeiti Medium 字体。

```sh
cd experiments/calibration
out=/Users/m1zu/Documents/tmp/wm4c/spin
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -t 5 --python-exit-code 1 -P room_capture.py -- --spin /Users/m1zu/ws/interactive-gs "$out"
/Users/m1zu/Documents/tmp/wm4c/mj/bin/python -Bu spin_probe.py --out "$out"
uv run --no-project --python 3.11 --with pillow==13.0.0 --with numpy python -B spin_check.py "$out"
# 另需同级 lift 目录的 train-table.mp4
/Users/m1zu/Documents/tmp/wm4c/mj/bin/python -B residual_probe.py "$(dirname "$out")"
```

- 384×216，30 fps，视频帧 0–30 对应 Blender 3–33。前两帧用于实现已知初速度。球 ID 3，初始中心 (0.11,−0.10,0.8065+间隙) m，沿 +x 移动。train 正面间隙 0.44 m、0.67 m/s。slow 正面 0.285 m、0.48 m/s。side 与 slow 同动作换斜侧相机。roll 斜侧从桌面 0.56 m/s 起动。后三段均留出。Blender 球和桌摩擦分别为 0.08 和 0.25，球恢复系数 0.76。其余物体为静态视觉背景。
- MJX 960 Hz，椭圆摩擦锥，condim=3。已知刚体、相机、初态、重力、质量、几何和接触刚度。阻尼与切向摩擦初值 (110,0.006)，边界 [5,180] 与 [0.001,0.3]。训练不读取 Blender 轨迹。联合高斯中球的 7728 个局部基元整体加色偏，局部 z < −0.04 m 的 786 个不透明度乘 0.12。仅放开球的 RGB 和不透明度，中心、尺度、协方差局部方向和其他实例冻结。渲染时整体按刚体平移旋转。
- 全图损失为首帧相对残差的 room_worker.loss 加原始 RGB MSE 的 15 倍。对首帧也回传。每次优化依次用前 15、23、31 帧各 22、12、12 步，Adam 更新外观，物性用分段重置动量的 Adam 并投影到边界。固定末步。A 仅物性，B 仅外观，C 复用 A 末值再更新外观，D 同步更新。C 从零运行计 92 步，D 为 46 步。fit.json 日志为帧数、步前阻尼、摩擦、损失、两项物性导数、外观梯度范数。A–D 的 npy 为球的 RGBA logits。
- 仅评估时使用 Blender 轨迹。results.json 依次记录三维球心 RMSE (cm)、差分速度向量 RMSE (m/s)、平均姿态角误差 (度)、参考球心投影近似圆盘 RGB MAE、前七帧圆盘 MAE、全图 MAE（0–255）及累计圆盘像素。圆盘分数混合运动与外观误差。姿态角包含球面视觉不可辨的对称旋转。
- residual_probe.py 额外检查 train 固定机位。5B 使用压缩拼图前两列，5C 使用参考与 C。按逐像素 RGB 绝对误差的时间中位数平滑（σ=3 px），每取峰值抑制半径 16 px。取完前十名才投影旧球和杯底中心，用于事后核对。只提出二维候选，不推断深度或修改场景。

## Gaussian 校准 · 联合重建上的抬杯与落球 v1

沿用下节环境。Sentry 运行 wm-lift-v1 的 lift_worker.py，读取 interactive-gs 的 outputs/joint.pt（SHA256 a76505106b0573ac1db5c5ef2464f700fee7bd32d9587f25337bbd3210c26371）。不读空房间或独立物体权重。联合权重初始化时用过深度和实例 ID。保留相机、桌面、实例归属和已知抬杯动作。外观和物性分阶段使用同一段 RGB 观测。

```sh
cd experiments/calibration
out=/Users/m1zu/Documents/tmp/wm4c/lift
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -t 5 --python-exit-code 1 -P room_capture.py -- --lift /Users/m1zu/ws/interactive-gs "$out"
/Users/m1zu/Documents/tmp/wm4c/mj/bin/python -Bu lift_probe.py --out "$out"
/Users/m1zu/Documents/tmp/wm4c/mj/bin/python -Bu lift_check.py "$out"
```

- 划分、坐标、帧率、落球与下节一致。杯子 ID 4，帧 0–8 匀速平移 (0.18,0,0.24) m 后悬停。仅在 train 第 8 帧对原杯底中心 (0.46,0.20,0.72) m 半径 10.5 cm 内的投影 RGB MAE 做 60 步 Adam。frozen 冻结原始场景。edit 更新桌面附近 214 个高斯的颜色与不透明度。grow 独立从原始场景出发，在已知平面上增加 673 个后更新。局部数组按中心、四元数、尺度、不透明度、RGB 排列。
- frozen 和 grow 分别拟合接触阻尼。compare 三列是 Blender、grow 默认物性、grow 校准后。table 四列为 Blender、frozen、edit、grow，后三列共用 grow 拟合后的物性。detail.png 取第 14 帧，上正面下斜侧。results.json 的 exposed 为原杯底半径 7.4 cm 圆盘投影内帧 9–30 的 RGB MAE（0–255），covered 为同区域第 0 帧，outside 为半径 14.5 cm 外全片。该区域与同事的全实例掩码不同。
- motion.json 只用于离线评分。用相邻帧高度差乘 30 估计竖直速度，低于 0.83 m 的严格局部极小值作为近桌反弹线索。没有直接标注接触事件。侧视与正面低处释放是同一物理条件。

## 04C-4 扩展 · 客厅落球 v1

Blender 5.2.2 和本机 interactive-gs 4b8a467 生成参考。沿用 MJX CPU 环境与 ffmpeg。Sentry 的 4c-code 使用 wm-room-probe-v1 渲染脚本，读取 interactive-gs 67b506e 的场景与已有独立权重。empty、obj1 至 obj5 的 pt 文件 SHA256 前八位依次为 41c32678、f716dc75、30ea7413、d5c94388、86bb67f4、0c3f6ddb。新实验使用空目录。

```sh
cd experiments/calibration
out=/Users/m1zu/Documents/tmp/wm4c/room
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -t 5 --python-exit-code 1 -P room_capture.py -- /Users/m1zu/ws/interactive-gs "$out"
/Users/m1zu/Documents/tmp/wm4c/mj/bin/python -Bu room_probe.py --out "$out"
```

- 各片 384×216，30 fps，视频帧 0–30 对应 Blender 1–31。蓝球 ID 3，质量 0.18 kg，半径 0.0865 m。桌高 0.72 m，重力 9.81 m/s²。Blender 刚体 240 Hz，球和桌恢复系数分别为 0.76 和 1。其余物体静止。
- 仅用 train 正面距桌 0.44 m 静止释放的视频。已知初态、相机和几何。冻结全部高斯外观，按球心平移。相对首帧的 RGB 残差和行列累积投影误差经 gsplat、MJX 960 Hz 的位置雅可比传至球桌直接格式阻尼 b。固定刚度 40000，b 从 110 起，范围 [5,180]。依次使用前 15、23、31 帧，保留每段训练损失最低的已评估点。results.json 记录各段停止状态，包括异常停止。
- low 改为 0.285 m，side 在 low 上换斜侧视角，两者共用相同物理条件。轨迹 JSON 仅用于评估球心三维 RMSE（cm）和 reference_pose 渲染对照。mse 为 [0,1] 全帧 RGB 均方差，motion 为扣除首帧残差后的均方差。compare 视频从左到右为 Blender、默认、校准后，三倍慢放。

## 04C-4 扩展 · Blender 斜板跨引擎测试 v1

使用下节 CPU 环境和本机 Blender 5.2.2。Sentry 渲染器版本为 wm4c-ramp-render-v1，默认保留原始损失。每种配置写入独立目录，避免覆盖前次结果。Blender 后台会写入场景、帧、视频和评估轨迹。

```sh
cd experiments/calibration
out=/Users/m1zu/Documents/tmp/wm4c/ramp
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -t 4 --python-exit-code 1 -P ramp_blender.py -- "$out"
python -Bu ramp_fit.py --out "$out" --sentry
g=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["log"][0]["params"][2])' "$out/results.json")
for mode in motion hybrid frozen; do
  mkdir -p "$out/$mode"
  for f in train reverse steep lower; do cp "$out/$f.mp4" "$out/$f.json" "$out/$mode/"; done
done
python -Bu ramp_fit.py --out "$out/motion" --sentry --motion
python -Bu ramp_fit.py --out "$out/hybrid" --sentry --hybrid
python -Bu ramp_fit.py --out "$out/frozen" --sentry --motion --gravity "$g"
```

Blender 刚体世界以 30 fps、每帧 8 个子步运行。0.8 kg 球半径 0.08 m，初速为零。固定斜板中心 (0.75,0,0.15) m，大小 0.4 × 0.3 × 0.1 m，绕 y 轴旋转。设定 g=3.71 m/s²，球和板的恢复系数分别为 0.72 和 1，零摩擦、零空气阻尼。Cycles 使用自发光顶点色和固定正交相机。MJX 端 960 Hz，刚度 40000，优化重力与等效法向阻尼，初始 9.81 和 110。

只拟合 train.mp4（15°，球心初始 z=1.25 m），用 0–15 帧估重力，0–25 再 0–45 帧估阻尼。motion 比较相对首帧变化的 RGB 沿横纵方向的累计分布，hybrid 只在阻尼阶段切换该损失，frozen 复用默认拟合的重力。冻结参数后再读轨迹，对比 46 帧球心三维距离 RMSE（cm）。开发测试 reverse 为 −15°，lower 为 0.90 m，steep 同时改为 25° 和 1.50 m。无盲测，未训练跨场景网络。对照视频左至右为 Blender、初始 MJX、校准后 MJX，二倍慢放。

## 04C-4 · 月面双刚体 v2 · Mesh 视频监督

在 04C-1+ CPU 环境运行，另需 ffmpeg（含 libx264rgb、libx264）。本机 CUDA 环境可安装 04C-3 渲染依赖和 trimesh 后去掉 --sentry。使用 --sentry 时，GPU 子进程在已有 4c-env 和 4c-code 下运行本地标签 wm4c-lunar-render-v1 的 lunar_render.py，交互学习结束即退出。其余程序在本机运行。

```sh
out=/Users/m1zu/Documents/tmp/wm4c/moon
cd experiments/calibration
python -Bu lunar_video.py --out "$out" --sentry
python -Bu lunar_video.py --out "$out" --sentry --joint
python -Bu lunar_video.py --out "$out" --sentry --cold
python -Bu lunar_check.py --out "$out" --sentry
python -Bu lunar_lab.py --out "$out" --sentry
```

第一条会生成并覆盖四个同名视频。加 --reuse 可仅从现有文件读取，要求匹配下述几何、初态、相机、干预与帧率。--joint 从分阶段结果继续全片拟合，--cold 从默认值直接联合拟合。网页读取 joint.json。lunar_check.py 测碰撞前无梯度、三个开发动作的质心误差及偏碰 RGB MSE，并输出 comparison.mp4（从左到右为参考、加入碰撞前、加入碰撞后，三倍慢放）。

- 双自由刚体，箱和球初态、接触、坐标与 v1 一致。估计 (质量 kg，箱地摩擦，重力大小 m/s²，球箱直接格式阻尼 b)，起点 (2,0.25,9.81,110)，参考 (1.33,0.196,1.62,65)。球箱 solref=(−40000,−b)，固定球地阻尼 40。没有新增其他全局参数。
- MJX 在 240 Hz 第 0–360 步每 8 步渲染一次。nvdiffrast 同一深度缓冲绘制两套顶点色网格，正交相机、黑背景、抗锯齿，384×192，30 fps，每段 46 帧。8 位 RGB 无损 H.264 编码并逐字节检查解码结果。预测端保持浮点。目标只来自解码帧，按 1、4、12、24 像素平均池化 RGB 差后累加 MSE ×1000。PyTorch 位姿梯度乘 MJX 前向雅可比，L-BFGS-B 有界更新。按训练损失选步，保留线搜索异常记录。每次方向检查步长为缩放后 1e-4。
- drop.mp4 为 1.5 m 静止落球；slide.mp4 和 push.mp4 为箱子初速 3 m/s，分别施加 0 和 3 N 水平力 120 步，球静置。三段依次取帧 0–15 校准重力、摩擦、质量。impact.mp4 为 2.5 m/s、零高度零偏移正碰，帧 0–22 预热、0–45 更新阻尼。联合优化用四段全部 184 帧。所有帧号从零开始。只锁定地球重力的对照不加入落球与碰撞。
- 开发评估沿用下节偏碰、正碰、临界碰撞三个动作，原生 MuJoCo 全帧质心 RMSE 与 MJX 渲染视频误差分开报告。验收动作不参与批量拟合。用户将某个动作加入学习后，该动作的页面误差变为重建误差。接触和穿透仅用作仿真诊断。
- 打开 http://127.0.0.1:8768/ 。上方为原生 MuJoCo 交互预览，下方为实际解码帧。录制按钮从相同初态和动作重新用 MJX 生成参考视频，按当前选项更新，先用前缀再用完整视频，保留含起点在内全片损失最低的参数。选择“我的视频”可查看三路对照。服务器只保留最新一次交互拟合，后续可在该估计上继续学习；批量基线保留。运行该按钮需要 Sentry 可用。

## 04C-4 · 月面双刚体 v1

使用下节 4C-1+ 的 CPU 环境，在仓库根目录执行以下命令。去掉 --serve 只打印拟合和四组开发测试，不启动网页。

```sh
JAX_PLATFORMS=cpu python -Bu experiments/calibration/gravity.py --serve
```

打开 http://127.0.0.1:8766/ 。启动时独立拟合不同证据组合，网页切换结果。重发、拖动时间和推动箱子不学习。单次推力沿世界 x 轴作用于箱子质心，±10 N 持续 24 步，末尾截断，新操作替换上次推力。末帧操作从第 0 步开始。

- 参考 (箱体质量 kg，箱地摩擦，重力大小 m/s²)=(1.33,0.196,1.62)，默认 (2,0.25,9.81)。世界 z 向上。合成水平观测为 4C-1+ 的两次动作，偏心均为 0。落球观测为静止释放、碰地前竖直位移，采用半隐式欧拉闭式解。时间及空间尺度已知。三段各用 240 Hz 第 30、60、90、120 帧。
- 监督为沿运动轴投影的 96×16 浮点 RGB 高斯亮斑，40 px/m，轴向和横向标准差 0.13、0.08 m，固定外观，无外部掩码。JAX 轨迹导数与解析投影导数连接，有界最小二乘。锁重力组只拟合质量和摩擦。完整组先从落球估计共享重力，再固定重力拟合两条滑动。未做在线增量学习或碰撞反传，也未使用 4C-3 的 Mesh 图像。
- 交互使用原生 MuJoCo 重建带球和箱的世界。半径 0.08 m、质量 0.8 kg 的球从 x=−1.1 m 沿 +x 发射。箱体初态同 4C-1+。开发动作三元组 (速度 m/s，球底高度 m，横向偏移 m) 为 (2,0.22,0)、(2,0.15,0)、(2.6,0,0.1)、(0,1,0)。首项特意选在对高度敏感的区域，非盲测。逐物体 0–360 帧三维质心距离 RMSE，单位 cm。首次球箱接触和最大穿透来自引擎 contact，未参与拟合。窗口是简化斜投影回放。

## 04C-1+ / 2 / 3 · 自由刚体与三角网格 v1

在仓库根目录运行。前一条只需 CPU，后一条在 Linux、CUDA 12、RTX 4090 上运行，需先在独立环境中安装依赖。

```sh
uv venv --python 3.11 .venv-4c
source .venv-4c/bin/activate
uv pip install mujoco-mjx==4.1.0 jax==0.10.2 scipy==1.17.1 numpy==2.4.6
JAX_PLATFORMS=cpu python -Bu experiments/calibration/free_box.py
uv pip install torch==2.6.0 ninja setuptools wheel
MAX_JOBS=3 TORCH_CUDA_ARCH_LIST=8.9 uv pip install --no-build-isolation https://github.com/NVlabs/nvdiffrast/archive/refs/tags/v0.4.0.zip
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=0 python -Bu experiments/calibration/mesh_rgb.py
```

- 合成同模型，240 Hz 第 0–120 帧，仅用 30、60、90、120 帧更新。沿用 04A 滑块尺寸、起点与真值，初态 (0,0,0.05) m、无旋转。动作 (世界 +x 力 N，持续步数，初速 m/s，局部 y 偏心距 m)，从第 0 步开始施力，力臂随刚体转动。训练 (0,0,3,0)、(3,120,3,0.09)，开发评估 (1.75,78,2.5,−0.11)、(4.25,96,3.5,0.06)、(0,0,2.25,0)。冻结参数后逐动作全帧质心距离与旋转测地角 RMSE 再等权平均，另测所有帧最低顶点穿透。
- 1+ 和 3 采用 freejoint、棱锥接触、直接 solref=(−5000,−6)，8 次迭代上限。1+ 以位置和 0.4 倍 wxyz 残差做有界最小二乘，中心差分仅核验起点。2 用连续正向滑动解析式，忽略力臂，固定姿态，无旋转预测能力。
- 2/3 固定正交相机、黑背景、带顶点色的同一网格、192×96 浮点 RGB。仅 RGB 差值分别经 1、4、12 像素平均池化后取 MSE，三项和乘 100。JAX 前向雅可比与 PyTorch 位姿梯度相乘，L-BFGS-B 最多 45 步。directional 为沿归一化梯度的负向、原点、正向损失，步长 0.001。图像可见性梯度为抗锯齿近似，保留失败起点与停止原因。无掩码或参考位姿监督，无跨求解器结论。

## 04C-1 · 刚体参数梯度选型 v1

在仓库根目录运行，两个环境隔离，CPU，合成状态监督。无需 PyBullet、Warp 或渲染器。

```sh
uv run --no-project --python 3.11 --with mujoco-mjx==4.1.0 --with jax==0.10.2 --with numpy==2.4.6 --with scipy==1.17.1 python -B experiments/calibration/mjx_probe.py --ball-substeps 8
uv run --no-project --python 3.11 --with mujoco-mjx==4.1.0 --with jax==0.10.2 --with numpy==2.4.6 --with scipy==1.17.1 python -B experiments/calibration/mjx_probe.py --baseline --scenes slide ball
uv run --no-project --python 3.12 --with genesis-world==1.5.1 --with torch==2.15.0 --with quadrants==1.5.0 python -B experiments/calibration/genesis_probe.py
```

- MJX-JAX float64，同模型独立重置，重力 −9.81 m/s²，仅 x、z 平移。沿用 04A 滑块尺寸、动作、起点、真值与采样。free 移去地面，仅估质量；friction 固定质量、仅用 A 估接触摩擦，留出无力初速度 1.5、2.25、4 m/s；slide 联合 A+B 估二者。显式接触对，椭圆摩擦锥，法向 solref=(0.01,1)，切向 solreffriction=(0.5,1)。基线为棱锥摩擦锥且无独立切向设置。
- ball 从 2 m 释放半径 0.1 m 的 1 kg 球，取球底高度第 156–216 帧，每 6 帧一次；基线取 24–720 每 24 帧。直接格式 solref=(−10000s²,−bs)，s 为每帧子步数，b 为归一化阻尼，目标 20，初始 8、35、60。留出 0.8、1.5、3 m。用 --scenes ball 单跑默认 s=1 可分离观测窗与子步/刚度设置的影响。
- 240 Hz，滑块第 0–240 帧、球第 0–720 帧逐动作轴向 RMSE（cm），再等权平均。最大穿透包含子步。JAX jacfwd 提供轨迹雅可比，SciPy 有界最小二乘拟合，最多 40 次目标函数评估。中心差分仅作初始点逐列相对误差诊断，依次为 1e-4、1e-6。冻结参数后评分，动作已用于开发诊断，非盲测。
- Genesis 只测接口连通性。自由刚体滑块初速 3 m/s，沿 x 施力 3 N，240 Hz 第 8 帧测 x。分别扰动质量 2 kg 和摩擦倍率 1（基础摩擦 0.25）±0.1。若参数接口拒绝梯度，保留其前向值，继续测其余输入和初速度正对照。

## 04A / 04B · 可微动力学和软投影 v1

打开 http://127.0.0.1:8765/gradients 。上方滑杆选择 Adam 步，右图为该步参数的留出轨迹。下方滑杆独立控制留出动作回放（参考、初始、校准损失最低步）。切换参考动力学、损失或起点即可复算。批量命令每行输出一组 JSON：

```sh
CFLAGS="-include stdio.h" uv run --no-project --python 3.11 --with pybullet==3.2.7 --with numpy==1.26.4 --with torch==2.7.0 python -B experiments/calibration/gradients.py
```

- 两个参考源 × 两个场景 × 三种损失 × 三个起点。解析参考与估计端使用同一分段解析模型；跨求解器时仅参考轨迹由下方 PyBullet 配置生成。初态、动作、相机和投影固定，无噪声、遮挡或外部数据。PyBullet 不在反向路径上。
- 弹球从静止释放，重力 9.81 m/s²，以几何级数求每次碰撞的时间，按当前飞行段计算高度，反弹耗尽后停在地面。恢复系数 0.7634，起点 0.2 / 0.55 / 0.93。2 m 演示取第 24、48、…、720 帧。滑块采用正向恒加速、撤力减速、停稳分段解，不处理翻转与反向运动。(质量 kg, 摩擦) 真值 (1.33, 0.196)，起点 (2, 0.25)、(1.1, 0.11)、(2.8, 0.39)。联合拟合 A 和 B 各第 120、240 帧，不是增量后验更新。真值刻意不落在粗网格上。
- 4A 比较运动轴位置 MSE。4B 只输入浮点 RGB 帧：固定正交投影 64 × 40，10 px/m，黑底，球用 σ=1.2 px 高斯，滑块用 sigmoid 软矩形。比较直接 RGB MSE 与由亮度边缘分布计算的质心距离平方（换算成 m²）。两端共用同一投影，不是 03 的 TinyRenderer 视频；不能横比两代误差。8 位量化仅用于网页显示。
- CPU float64，直接优化有界物性。Adam 初始学习率 0.035，余弦衰减，160 次更新，每步投影回区间；按校准损失选步。粗网格弹球 0.02–0.98 步长 0.01，滑块沿用 441 组候选，均取最小损失，不是等算力对照。留出动作和轴向 RMSE 定义沿用 01/02，评分使用 240 Hz 全帧，显示抽为 20 Hz。真值行是把真实参数代入估计端，并非拟合上界。
- 每组初始点以中心差分（步长 1e-6）独立检查自动微分，并断开位置张量，验证物性梯度消失；再把损失对位置的导数传回动力学，复核与直接反传一致。36/36 通过，最大绝对差约 4.32e-10。只检验这些初始点，不保证碰撞次数切换、停滑边界或任意场景均可微。

默认起点，三项留出动作平均 RMSE（cm）：

| 参考 / 场景 | 初始 | 4A 位置 | 4B RGB | 4B 亮度质心 | RGB 粗网格 | 真值代入 |
|---|---:|---:|---:|---:|---:|---:|
| 解析 / 弹球 | 48.833 | 0.00466 | 0.00014 | 0.00210 | 1.401 | 0 |
| 解析 / 滑块 | 22.966 | 0.00658 | 0.00122 | 0.00217 | 1.225 | 0 |
| PyBullet / 弹球 | 61.858 | 14.404 | 14.405 | 14.401 | 13.330 | 20.583 |
| PyBullet / 滑块 | 22.983 | 0.0643 | 0.0679 | 0.0658 | 1.363 | 0.1573 |

跨求解器弹球 RGB 拟合 e≈0.78661，偏离设定值 0.7634。梯度核验通过不代表参考与估计模型一致，也不保证校准损失最小的参数在留出动作上最好。

## 03B / 03C · 纯 RGB 与成像偏差 v1

在 /vision 选择纯 RGB，弹球纳入 D 或滑块依次纳入 A、B。切换模式会按相同历史重新拟合，不会把掩码拟合结果作为 RGB 初值。第三幅逐通道绝对差图放大 3 倍并截断，仅用于显示。右上的 MAE 是当前帧原始误差，不是以 cm 为单位的留出误差。

```sh
for mode in rgb dim shift mask; do
  CFLAGS="-include stdio.h" uv run --no-project --python 3.11 --with pybullet==3.2.7 --with numpy==1.26.4 python -B experiments/calibration/bounce.py --visual-evaluate --mode "$mode"
done
```

使用 03A 相同的合成世界、采样帧、相机和划分。RGB 模式关闭分割输出，直接比较所有采样帧、全部像素与三个颜色通道，取绝对差均值再除以 255。不使用目标裁剪、分割、光流或深度。三维状态仍用于独立基线和留出评分。弹球用原两级网格最小化 MAE；滑块每次将 −MAE/0.0001 加到候选对数权重。温度为固定启发值，不是已校准的噪声模型。

03C 两个单因素干预只改变参考 RGB：dim 将像素乘 0.7 后取整；shift 整幅图右移 4 px，左边缘复制填充。后者模拟配准误差，不是改变相机视点。估计世界始终按原相机和亮度渲染。

| 平均留出轴向 RMSE（cm） | 03A 掩码 | 03B RGB | 03C 变暗 | 03C 右移 |
|---|---:|---:|---:|---:|
| 弹球 D | 0 | 0 | 0 | 0 |
| 滑块 A → B | 0.012 | 0.004 | 0.089 | 4.421 |
| 滑块 B → B | 2.861 | 2.564 | 6.346 | 9.263 |

滑块 A → B 的 RGB 摩擦估计从 0.1900 变为右移后的 0.1698，说明配准偏差可能被误解释为物性。弹球的 0 仅表示恢复系数命中网格、物理轨迹相同，不表示受扰图像完全相同。单场景且权重尺度不同，不据此判断 RGB 普遍优于掩码。未验证遮挡、真实光照、视角变化或实拍视频。

## 03A · 固定相机掩码校准 v1

在上面定义的 shell 函数下运行 `bounce --visual-evaluate`，或在仓库根目录直接执行：

```sh
CFLAGS="-include stdio.h" uv run --no-project --python 3.11 --with pybullet==3.2.7 --with numpy==1.26.4 python -B experiments/calibration/bounce.py --visual-evaluate
```

进入 /vision，弹球纳入 D（2 m），滑块依次纳入 A、B。点击测试 1–3 只切换回放。滑块清空后可试 B → B，最多纳入六段；切换场景各自保存本页历史，刷新清空。首次搜索需数秒，服务按演示缓存证据。两路 RGB 仅供观看，第三幅用蓝色表示参考独有像素，绿色表示估计独有，浅色表示交集。逐帧 IoU 不是留出轨迹误差。

- 沿用下方 E1、滑块的几何、物理版本、动作和开发留出顺序。每个实例由 PyBullet TinyRenderer 直接生成二值掩码。固定透视相机 192 × 144，垂直视场 48°，近远面 0.1–25 m，z 向上。弹球从 (2,−4,2.6) 看 (0,0,1.55)，滑块从 (3.3,−3.4,2.4) 看 (2,0,0)，单位 m。
- 物理 240 Hz，第 0 帧为初态，回放每 12 步取帧。弹球只采第 168、240、312、384、456、528、600、672 帧；滑块只采 120、240 帧。视觉拟合仅接收场景类型、已知动作和这些时刻的前景掩码，不使用 RGB、深度、参考位姿或速度。
- 损失为采样帧平均 1−IoU。弹球沿用两级网格搜索；滑块每次把 −损失/0.04 累加至候选对数权重，再用加权均值推演。这是启发式权重，并非经过标定的噪声模型。独立状态对照仅用相同时刻的高度或 x，弹球与 01 的全帧对照不同。
- 下表为三个固定留出动作的平均轴向位置 RMSE（cm，按完整物理帧评分）。滑块两列的权重尺度和损失不同；不能用单一序列判断哪种监督普遍更好。

| 场景 / 历史 | 默认 | 掩码 | 同帧状态 |
|---|---:|---:|---:|
| 弹球 D | 59.556 | 0 | 0 |
| 滑块 A | 25.166 | 11.930 | 11.927 |
| 滑块 A → B | 25.166 | 0.012 | 0.007 |
| 滑块 B → B | 25.166 | 2.861 | 8.781 |

单世界、同引擎、精确分割、真值在网格上。零误差仅表示参考轨迹可复现。还未验证真实视频、遮挡、未知相机或求解器失配。

## 02 · 滑块物性辨识 v1

先将 A、B 依次纳入观测，再清空记忆，连续两次纳入 B。只有“纳入观测”更新分布，试播、切换留出动作、重置运动不会学习。每轮最多 12 条观测，刷新或离开页面会丢失本轮入口，服务最多缓存 48 份历史快照。

在仓库根目录复现空序列、A、B、AB、BB、BA、ABC，逐行输出参数后验均值和五种方法的误差：

```sh
CFLAGS="-include stdio.h" uv run --no-project --python 3.11 --with pybullet==3.2.7 --with numpy==1.26.4 python -B experiments/calibration/sliding.py
```

- 两个独立 PyBullet DIRECT 世界，重力 −9.81 m/s²，60 次求解迭代，地面摩擦 1。每次重置 0.4 × 0.3 × 0.1 m 滑块，质心 (0,0,0.05) m、无旋转、零阻尼。隐藏质量 1.3 kg、摩擦 0.19。动作三元组为沿世界 +x 轴施于质心的力 N、从第 0 步起的时长 s（四舍五入到步）、同向初速度 m/s。
- 预设 A=(0,1,3)，B=(3,1,3)，C=(5,0.4,2)。固定开发留出 (1.75,0.65,2.5)、(4.25,1,3.5)、(0,1,2.25) 不参与更新。每条轨迹计算 240 Hz 第 0–240 帧质心 x 的 RMSE（cm），再对三个动作等权平均。不使用接触事件标签。
- 每次只用第 120、240 帧 x 观测。质量 1–3 kg（步长 0.1）与摩擦 0.05–0.45（步长 0.02）组成 441 个等先验候选。将两个位置残差按独立高斯模型（σ=0.025 m）计入对数权重。显示后验均值与边缘 90% 等尾区间；均值参数用于推演，不是轨迹平均。参考观测未加噪，重复 B 也重复计权，区间不表示已验证的频率覆盖率。
- 固定基线为 (2 kg, 0.25)，仅最新从均匀先验重算，增量仅累加新证据，全历史重新求和，真值用参考参数。应用为对照另存历史与候选轨迹摘要。增量与全历史在相同似然下数学等价，不代表学得的记忆优于传统辨识。

| 观测顺序 | 固定 | 仅最新 | 增量 | 全历史 | 真值 |
|---|---:|---:|---:|---:|---:|
| A | 25.166 | 11.927 | 11.927 | 11.927 | 0 |
| A → B | 25.166 | 9.485 | 0.007 | 0.007 | 0 |
| B → B | 25.166 | 9.485 | 8.781 | 8.781 | 0 |

单世界、同求解器、真值落在网格上，仅验证互补信息能改善此例的留出预测，不证明跨世界泛化或物理稳定性。

## 01 · 弹球

先播放默认轨迹，校准后切换高度。重置运动只回到第 0 帧，清空校准恢复默认系数。服务缓存固定演示的拟合结果；页面刷新回到默认状态。

### 协议

- E1 v1 无外部数据、无随机采样。两个独立 PyBullet DIRECT 客户端，固定水平面恢复系数 1，单球质量 1 kg、半径 0.1 m，零初速、零阻尼，重力沿 z 轴 −9.81 m/s²。60 次求解迭代，恢复速度阈值 0.1 m/s。每次重建球。
- 高度是球底距地面的有符号距离。只用 2.00 m 演示的三维状态中的 z 分量校准。默认系数 0.2；在 [0,1] 按 0.01 网格搜索，再在粗解 ±0.01 内按 0.001 细搜。估计器只收到参考轨迹，不读取真值。恢复系数指引擎输入，不从反弹高度直接换算。
- 在 0.8、1.5、3.0 m 留出干预上冻结参数。取 240 Hz 第 0–720 帧（含初态，共 3 s）球底高度 RMSE，单位 cm；另报估计世界最大地面穿透。无碰撞事件标签。校准、评估使用同一求解器，不代表真实视频或跨引擎效果。

### 本地复现

| 释放高度 (m) | 默认误差 | 粗搜误差 | 细搜误差 | 细搜最大穿透 | 网格外细搜误差 |
|---:|---:|---:|---:|---:|---:|
| 0.8 | 21.94 | 7.81 | 0.00 | 0.95 | 1.42 |
| 1.5 | 44.35 | 10.75 | 0.00 | 1.77 | 17.55 |
| 3.0 | 112.38 | 8.67 | 0.00 | 2.58 | 2.07 |

前四个指标使用参考系数 0.763，粗搜得到 0.77，细搜精确命中。最后一列单独使用 0.7634，细搜仍为 0.763，校准误差 1.64 cm。零轨迹差不等于无穿透，单次拟合不验证增量记忆。留出高度已用于开发诊断，正式比较需另留盲测干预。

### 5F · 以同一个世界包驱动校准、评估和交互

本机生成输入。使用 Blender 5.2.2、ffmpeg、Python 3.11、OpenEXR、NumPy 和 interactive-gs 4b8a467。每次新采集使用空目录。对接已有重建时可直接提供 outputs/joint.pt 跳过 160 视角训练。

```sh
C="$PWD/experiments/calibration"
I="$HOME/ws/interactive-gs"
F="$HOME/Documents/tmp/wm4c/full"
B=/Applications/Blender.app/Contents/MacOS/Blender
mkdir -p "$F/data/joint"
"$B" -b --python-exit-code 1 -P "$C/full/capture.py" -- "$I" "$F/data/joint"
python "$C/full/pack.py" "$F/data/joint"
"$B" -b --python-exit-code 1 -P "$C/support_capture.py" -- "$I" "$F/support"
"$B" -b --python-exit-code 1 -P "$C/room_capture.py" -- --spin --revealed "$I" "$F/aligned"
```

A800 作业目录相对项目工作区为 runs/wm-5f。code 与 asset 分别是本机发布的 neural-wm 和 interactive-gs 版本。输入为 data/joint/0000 至 0159 的 PNG 和 NPZ、support 内的 rgb0 至 rgb3 与 z0 至 z3、aligned 内的 MP4 和 JSON 直接放在作业目录根部。保留的 spin/ 为旧场景，不读取。依赖为 envs/pwm-first-round 的 Torch 2.5.1+cu121、gsplat 1.5.3、NumPy 1.26.4、SciPy、OpenCV，另在 deps/5f-jax、deps/5f-extra 依序加载 ml_dtypes 0.5.1、JAX 和 CUDA 12 插件 0.5.3、MuJoCo 和 MJX 3.3.7。启动前确认物理卡 6 可用。

```sh
cd runs/wm-5f
bash code/experiments/calibration/full/run.sh all
bash code/experiments/calibration/full/run.sh serve 19875
```

- 坐标为 Z 向上，单位 m、kg、s。世界包 world/manifest.json 定义分组、原点、接触、输入及资产校验值。joint.pt 依次存组内 xyz、wxyz 四元数、正尺度、透明度、RGB、组号。ball.pt 为组 3 的 RGBA logits，顺序与 joint.pt 过滤后相同。geometry.json 的每版 boxes 和 props 均为中心与半长，surface 文件为世界坐标、RGB 和面内尺度。尚依赖本场景的组号、桌面范围、固定道具位置先验及指定相机。
- 俯视 RGB-D 分辨率为 380×220，每像素 5 mm。依次移走球、杯、木块，四版均在移走临时遮挡物之后检验已知支撑，未知区暂不承重。四点落球顺序为木块、球、杯、对照。双球接触取模拟器直接报告的首次接触步，计数从 0 开始。两种探球使用固定物性。
- 训练只读 train.mp4 的 RGB 和已知释放条件，384×216，30 Hz，帧 0–30。球半径 0.0865 m、质量 0.18 kg。阻尼与滑动摩擦联合拟合 46 步，再冻结动力学更新球的颜色和透明度 46 步。逐帧 gsplat 损失含首帧差分和绝对残差。对位姿反传后与 MJX 前向雅可比相乘。每个物理步为 1/960 s。已知水平支撑面内发球时只对所在矩形求导，逐步检查其余几何间隙，接近 0.1 mm 则终止。交互与评估用完整碰撞集。
- train 为 0.44 m、0.67 m/s。slow 与 side 共用 0.285 m、0.48 m/s，仅视角不同。roll 为 0 m、0.56 m/s。后三段冻结评估，沿用开发动作，未做独立盲测。只有 evaluate 读取 Blender 轨迹及参考投影。位置为 31 帧球心三维 RMSE，球区为参考中心投影圆内 RGB MAE，范围 0–255。Blender 参考球沿桌面右侧运动，参考桌子的物理代理仍是整盒，左侧通洞另由深度与落球探测验证。

### 5G · 扩展参数和降低几何先验

5F 用本机标签 wm-full-v4 复现。5G 沿用以上采集、输入和运行步骤，默认复用 outputs/joint.pt，保存到 world-g，服务端口改为 19876。两版各自保存世界包。输入动作不变，参考为同一段高抛。不要把 5F 和 5G 的指标差异解释成单一因素的因果效应。

- 分组仍来自采集像素的直接实例标注。0 为背景，3 为作用对象，1 和 4 由已知移走操作排除。其余组保留。关节或柔性运动不在本版之内。旧的 joint.pt 是组内坐标，组原点由资产适配器读取。新输入可用 outputs/origins.npy 给出按组号索引的平移，形状为 G×3，轴方向与世界一致。对已在世界系的固定组可提供零平移，球保持以质心为原点的坐标。回放只读世界包内的 layout.npz。
- 相机标定和动作仍为输入。上方正交深度图固定 380×220，像素间距 5 mm，光心高度 2.4 m，假设主支撑面水平。初始支撑投影填洞后向外扩 3 个像素，仅用于替换旧视觉层和筛选道具，绝不据此填补碰撞面。对高于平面 15 mm 的连通区域生成轴对齐代理，排除移走组和球对应的区域。相邻物件可能被合并。场景检验点、发球、相机和拖动边界仍针对客厅设定。
- 第一步用 RGB-D 更新支撑和表面高斯，第二步用 MJX 的位姿雅可比和 gsplat 的 RGB 梯度同时更新阻尼、滑动摩擦、重力、刚度与球质量。第三步固定物理，开放当下参与渲染的所有高斯。visual.pt 依次存 RGBA logits、位置、对数尺度、四元数，行顺序为保留的静态点、最终支撑点、球。updates.json 按组统计有数值变化的行。视觉位移不反向改写碰撞盒。运动监督并非物性真值，设置初速度对质量的约束可能为零。
- 5G 沿用 5F 的单块接触求导及逐步排除检查，仅覆盖这段演示。地图回放选择较早观测时，视觉开关可叠加末版外观在已有点上的更新，这是反事实对照。冻结评估的 initial 保持初始外观。

```sh
cd experiments/calibration/full
python -B -m unittest test_surfaces
# 第三个参数为保存了 prepare 输出的 map0–3.npz 及原 RGB-D 的目录
python verify.py "$F/world-g" "$F/aligned" "$F/support"
python compare.py "$F/world-g"
```

## 6A / 6B · 直接优化世界参数

[direct](direct/README.md) 在本机用 MJX 和 CPU 可微高斯渲染验证已知归属下的跨动作校准，再单独测量匿名高斯运动优化中的背景误动与换视角误差。保留 [one_ball](one_ball/README.md) 作为参考环境，[motion_b](motion_b/README.md) 和 [motion_learn](motion_learn/README.md) 作为运动证据与归属对照。6B 的自由运动尚未转换为可执行实体。

## 6C · 运动关系与实体候选

[relations](relations/README.md) 比较全局运动槽、空间连通性与可重算的近邻运动关系。冻结分组后用相同的刚体运动模型检验，另测首帧外观校准、分辨率和贴地滑动。运动组仍是物理实体候选。

## 6D · 分阶段校准与跨动作检验

[stages](stages/README.md) 冻结 5D 的分阶段和联合校准结果，使用 24 个新动作检验物理推演。另提供简单房间的多视角 gsplat 重建和分组更新实验入口。

## 6E · 视频残差与参数更新的归属

[credit](credit/README.md) 拆分 5D 的物理参数更新，检验 40 个新动作。另在 M6 合成世界中比较用拟合帧、后续帧和第二次演示选择更新的效果。

## 6F · 分组步长与停止时机

[stages](stages/README.md) 在 6D 重建上比较联合更新、按 RGB 重放误差早停和三组连续步长。另测固定视觉参数打分、背景覆盖和两批配对干预。

## 6G · 物理梯度与接触时刻

[stages](stages/README.md) 用 6D 的重建直接拆分低覆盖区域的物理梯度，检验改变背景处理对 48 个留出动作的影响。另测首次接触跨越积分步时的预测跳变和局部导数偏差。

## 6H · 完整碰撞视频

[stages](stages/README.md) 在同一个 MJX 前向模型上比较原始梯度、首触时间修正、两种频率的导数均值和逐步重放。另检验误差分配对相机配准的敏感性。

## 6I · 匿名重建与可执行实体

[stages](stages/README.md) 将 6C 的运动关系迁移至优化过的 3DGS，以额外帧检查候选。单球用自动分组接入 6H 的全片校准，另测从运动组估计中心和碰撞尺寸。多物体只评估运动归属。
