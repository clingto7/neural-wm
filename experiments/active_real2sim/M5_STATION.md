# M5-P0 工位协议与验收

供工位维护者复现 #47。正式盲测只交付本体资产、公开协议和管道，不能向方法提供评测进程参数、测试种子、私有资产、审计或分数。本地验收中列出的种子和物体已公开，不得重复用作论文盲测。

## 公开接口

在本实验目录启动 m5_station.py，明确传入 --version m5.1、--panda 和全新 --audit 路径。--version m4.1 调用历史实时工位，原有 M4 命令保持有效。标准输入输出采用一问一答的 JSONL。只有评测端持有启动命令。

- capabilities 返回机器人、通道、关节顺序、限位、速度、时间基准与工作空间。sense 返回当前 frame 和传感器最近样本。顶视与腕部 RGB-D 为 10 Hz，编码器在运动中按 100 Hz 取样，读取时另取当前快照。使用各通道 time_s。默认 B 档含标定和测量误差。
- trajectory 使用绝对终点帧。帧号从每次复位的 0 开始，每帧 1 ms。每包 1 至 32 个严格递增的未来点，最远 2000 帧，不得超过剩余预算。L0 为七关节目标角度（rad），L1 为世界坐标 TCP 位置（m）和单位四元数 wxyz。按端点求 IK，在关节空间插值，参考速度上限 1 rad/s。轨迹中间不保证笛卡尔直线。
- 例如初始姿态附近发出 {"op":"trajectory","level":"L1","points":[{"frame":500,"target":[0,-0.16,0.19,0,1,0,0]}]}。接受即回执，through 表示计划末帧，replaced 表示丢弃的旧帧数。拒绝整包时原计划保持。最晚端点后闭环保持。预算耗尽、断连、严重越界中止，安全检查可使用工位私有信息。正常调度不等物体静止。
- 探索仅在有排队运动时推进。需要观察自由运动时显式提交保持指令。部署在无指令、推理与输出背压期间继续按单调时钟推进。耗时请求处理及渲染可带来延迟，记录 peak_lag_s。实际为软实时。
- end_exploration 提交 snapshot_sha256 后揭示任务、规则和样例。外部可信加载器核验包，调用 deploy 绑定版本。首次部署全部实例后才可 retry。每次部署的 sense 额外给出 goal。完成时 end_attempt，私有评分在会话结束后计算。
- numeric 的 center_m 是世界平面期望投影质心或方形区域中心。Pose 的 delta_yaw_rad 相对本次复位朝向绕 +z 定义，Region 的 half_width_m 与物体尺寸独立采样。image 提供同顶视相机下不含机器人的参考 RGB，Pose 显示目标物体，Region 显示着色区域。图像可透露几何，比较时按表达分别报告。
- 自建 MuJoCo World 使用 world.system0.submit(request) 和 world.system0.tick(record)，由调用者按帧推进。reset 清空队列，不能在同一回合混用旧同步 execute。MJX 辨识仍沿用原路线。工位不提供推法。旧脚本和跨引擎校验运动不属于 M5 的策略输入。

## 工位与资产

单刚体、水平桌面、固定安装 Panda 与胶囊工具。桌面位置、尺寸、高度、物体颜色、质量与摩擦由工位采样。采样检查桌面边界、工作空间包络及复位穿透，不保证任意任务均存在可行解。未见生成物使用独立种子空间。网格按内容摘要隔离，验收器拒绝同一资产跨划分。

程序生成器 notched-1 使用非重叠条带。真实网格示例取本地 LIBERO f78abd6 的 stable_scanned_objects/akita_black_bowl/akita_black_bowl.obj，SHA-256 为 026d7a302a831a595cf011580ff8fbe6f4c0234c478af96d6f42344822bc18a5，沿用 0.7 倍尺度。仅从已有授权副本本地加载，未随代码分发，向外发布数据前需另核资产许可。假设输入为 z 向上的单个三角网格。显示与评分使用网格，碰撞和惯量以 12 条等高长方体近似，拒绝投影 IoU 低于 0.8 的近似。该近似不能复现碗内壁或悬挑。评分使用当前三维姿态下投影的并集，Pose 用 IoU，Region 用覆盖率。

## 复现

使用已有 Mac 环境。P 为 Python 3.12，MuJoCo/MJX 4.1.0、NumPy 2.4.6、trimesh 5.2.6。B 为独立 Python 3.11，MuJoCo 4.1.0、PyBullet 3.2.7。两个额外目录分别含 Shapely 2.1.2，以及 Shapely 2.1.2 加 trimesh 4.11.1。仅在缺少这些目录时用 uv pip install --python 对应解释器 --target 新目录 --no-deps 加上述固定版本。勿混用两种 Python 的二进制扩展。

~~~sh
export D="$HOME/Documents/tmp/neural-wm-active-real2sim"
export P="$D/m4-env/bin/python" B="$D/cross44env/bin/python"
export M4_PANDA="$HOME/ws/asid/env/robot/inverse_kinematics/franka/panda.xml"
export M5_MESH="$HOME/ws/openpi/third_party/libero/libero/libero/assets/stable_scanned_objects/akita_black_bowl/akita_black_bowl.obj"
export PYTHONPATH="$D/m5-geometry"
export M4_SPLAT_WORLD="$D/vision33-world"
"$P" -B -m unittest test_m5_geometry test_m5_station test_m4_tasks test_m4_world test_m4_clock test_m4_package test_m4_suite test_m23_trajectory test_m22_sensors test_m24_life test_m24_audit test_incident test_station test_target_client test_m4_results test_m4_batch test_m4_lock test_m4_rich test_m4_cousins test_m4_mpc test_m4_side test_m4_rgb test_m4_teacher test_m4_distill test_m4_reward test_m4_workspace
PYTHONPATH="$D/m5-cross" "$B" -B -m unittest test_m4_bullet
mkdir -p "$D/m5-runs"
set -e
R=$(mktemp -d "$D/m5-runs/verify.XXXXXX")
echo "$R"
for task in pose region; do
  for mode in image numeric; do
    $P -B m5_accept.py --panda "$M4_PANDA" --split unseen --seed 91 --task $task --mode $mode --out "$R/shape-$task-$mode"
    $P -B m5_accept.py --panda "$M4_PANDA" --mesh "$M5_MESH" --scale .7 --task $task --mode $mode --out "$R/scan-$task-$mode"
  done
done
export PYTHONPATH=$D/m5-cross
$B -B m5_accept.py --panda "$M4_PANDA" --bullet --task pose --mode numeric --out "$R/bullet"
$B -B m5_cross.py --panda "$M4_PANDA" --out "$R/cross.json"
$B -B m5_cross.py --panda "$M4_PANDA" --mesh "$M5_MESH" --scale .7 --out "$R/cross-mesh.json"
"$P" -B m5_verify.py "$R"
~~~

验收器以 macOS 沙箱运行探索动作和冻结包。每组探索到第 180 帧，部署两次首次和一次重试。小幅移动关节仅验证接口，不代表任务效果。每组保留私有 audit、snapshot.json、动作、包与 summary.json。目标世界与独立估计世界无接触回放 450 帧，80 帧替换一次，使用相同机器人参数和双精度求解器，逐帧最大关节误差实测 0 rad，容差 1e-7 rad 用于浮点舍入，不是接触场景容差。

跨引擎诊断单独使用开发种子 24、中心初态和固定校验动作，运行 3800 帧，记录 100 Hz 位姿。Bullet 只替换物体接触，仍共用 MuJoCo 机械臂和传感器。比较接触帧数、位置误差及两类任务分数，不能把求解器差异直接解释成真机误差。完整矩阵的预期输出是 8 个会话和 24 次部署，不设成功率门槛。

### 本地校验基线（2026-12-25）

上面两组测试分别通过 83 和 1 项。8 个主会话共 24 次部署，另有一次 Bullet 工位协议检查。主矩阵观测到的最大时钟滞后为 47.53 ms，不能假设 1 ms 物理步对应 1 ms 推理响应。Mac 报告 ARB_clip_control 不可用，深度精度有限，尚未做真机标定。可选 Warp 后端未安装，此处未验证 GPU 加速。

| 开发对象 | 碰撞代理俯视 IoU | MuJoCo / Bullet 接触帧数 | 位置 RMS | 最终位置差 |
|---|---:|---:|---:|---:|
| notched-1 | 1.000 | 1192 / 1534 | 3.02 mm | 9.09 mm |
| Akita 扫描碗 | 0.926 | 1192 / 1526 | 0.70 mm | 3.13 mm |

接触由各引擎的接触记录直接判定。数值为单个配对校验案例，不能据此推断跨引擎策略泛化。
