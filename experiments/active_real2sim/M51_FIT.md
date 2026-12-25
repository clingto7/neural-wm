# M5.1 单次桌面摩擦更新（#72）

依据 GLOSSARY、ADR 0008 与 M5_STATION。只做执行后编码器轨迹重放。公开 RGB-D、关节和估计世界进入方法。禁用私有 audit、物性真值、留出与任务分数。开发对象为程序生成 notched-1，B 档 dev 种子 24，同一世界复位，帧号从 0 开始，每步 1 ms，关节 rad，世界位置 m，位姿 xyz + wxyz。采集有调度差异。离线方法无随机抽样。

## 数据与运行

在 experiments/active_real2sim 下沿用 M5_STATION 的 P、D、M4_PANDA、PYTHONPATH。Radar EGL 采集版本 b147031，使用 #71 的 capture(..., keep_video=True)。拟合记录 public.json 与 top.json 的 SHA-256 分别为
`2e45a8030c3ab0f5480a250c0bf898253a4b14032463c3aeb87eeb4d29be271d` 和
`79b72f9b0cbf8e46fa53e393d0954dd8d36c3e2e16221d639368e5681f46004b`。
Mac CPU 使用 NumPy 2.4.6、MuJoCo/MJX 4.1.0、JAX 0.10.2 和 Torch 2.16.0。无需 Warp。CLI 在 macOS 限峰值 RSS 2 GiB。

~~~sh
R=$(mktemp -d "$D/p1-72/fit.XXXXXX")
export TMPDIR="$R" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false --xla_cpu_parallel_codegen_split_count=1"
export FIT_DATA="$D/p1-72/radar.u5G1Kz" FIT_FROZEN="$R/frozen.json"
export FIT_DEV="$D/p1-72/short.bFRSWR" REPLAY_DATA="$FIT_DATA/public.json"
"$P" -B m51_fit.py "$FIT_DATA" "$FIT_FROZEN" >"$R/fit.log" 2>&1
"$P" -B -m unittest test_m51_fit test_m51_replay test_m51_visual test_m51_params >"$R/test.log" 2>&1
~~~

以下两种采集只在有图形环境的工位按需执行。X 指工位 Python。第一条用于重采拟合记录。独立复核用第二条，入口固定于 e1fbed6。保留各自的 public.json 和 top.json，私有文件留在评测端。不得复用目录。缺口超过 200 ms 整条拒绝，另建目录重采。本地一次失败达到 1075 ms。

~~~sh
REPLAY_CAPTURE="$R/train" "$X" -B -m unittest test_m51_replay -k public >"$R/train.log" 2>&1
"$X" -B m51_fit_capture.py "$R/dev" >"$R/capture.log" 2>&1
~~~

~~~sh
"$P" -B m51_fit.py "$FIT_DEV" "$R/dev.json" --evaluate "$FIT_FROZEN" >"$R/dev.log" 2>&1
~~~

## 接口与判据

- #73、#75 可用 `frozen = m51_fit.fit(directory)`，取 `frozen["saved"]` 作为 M32 快照。输入目录遵循 #71 的双文件格式。仅开放一次 table_friction 更新（无量纲）。保留原始参数、试步、损失、接触切换与几何检查。调用者保存整个 JSON 后再复核。
- `m51_fit.evaluate(frozen, dev_directory)` 只接受 m51-dev24-shorter-v1 记录并核对动作。两次 L1 轨迹端点均为 1800、3600、5400 帧，独立干预只将最后 y 目标减 0.025 m。固定拟合时的初态、几何和其他参数，用完整原生估计世界比较两种摩擦。4200 至 5400 每 200 帧报告可见轮廓 IoU（越大越好）和 RGB-D 残差（越小越好）。它们是观测空间的行为预测指标。投影阈值为 alpha 和观测相对高度各 0.5。末位置是模型预测。没有指令预演、真实位姿标签或任务成绩。
- 以顶视曝光时钟对齐。按初始估计顶面 ±12 mm 和 RGB 字节欧氏距离 <65 取前景，忽略更近遮挡和无效深度。每 4×4 块至少八个有效像素，平均得到 40×40 图像。Torch CPU 逐帧渲染 12 mm 间距高斯，比较预乘 RGB 和 alpha 加权桌面相对高度（除以估计物高），四通道等权 MSE。颜色、遮挡和单层顶面近似会引入偏差。
- 从复位连续重放。取 MJX 单盒首次直接工具接触后 100 ms 内首个曝光作为短段终点，末曝光只诊断。接触切换来自估计引擎，编码器间隙内的运动经插值。Torch 位姿梯度点乘 MJX 单位 JVP，与 ±1e-5 全链中心差分同号、差分绝对值大于 1e-10、相对差 ≤10% 才可信。只从短段沿负梯度方向依次尝试 0.05、0.01、0.001、0.0001、1e-5，接受首个严格下降且合法的候选，否则保留初值。长段失稳回退到短段，不用开发复核或留出挑选。

## 固定记录的结果

最大缺口 17 ms。初值 0.5，单盒在 4051 步首次接触，共 63 次切换。4100 帧梯度 0.0001798861，差分 0.0001822858，相对差 1.32%。初始损失 0.0094487122，0.45 时升至 0.0095985147，拒绝。0.49 时降至 0.0094372847，接受并冻结。5400 帧梯度 0.00149476，差分 −14.28482，反向且尺度失配，拒绝。峰值 RSS 745930752 字节。

31 盒完整原生与单盒原生接触 380 和 469 步，位置 RMS 6.96 mm，最大 19.59 mm，最大角差 0.03331 rad。几何差异足以影响摩擦拟合。物性恢复未经验证，短段损失下降不能证明跨干预改善。

### 独立开发复核（冻结后）

Radar 在 2ba927f 运行固定入口，最大缺口 17 ms。上述命令使用已提供的 FIT_DEV，重采时将其改为新采集目录。独立 public.json 和 top.json 的 SHA-256 分别为
`e7252d73d4fd52f4fed5491719cdfbb05fb793ed048b0d849f0f1e98d6f6d853` 和
`cca971dde2d30d9e62b53518f20b6229bace403f83f2b3a1b149e9684e978ac3`。
复核器拒绝与训练完全相同的 RGB-D 序列。这个检查不能认证记录来源。

| 完整估计世界 | 平均 RGB-D MSE | 平均可见 IoU | 工具接触步 |
|---|---:|---:|---:|
| 初值 0.50 | 0.00746491 | 0.312956 | 329 |
| 冻结 0.49 | 0.00761422 | 0.304532 | 366 |

开发干预两项指标均变差。冻结参数下，完整与单盒位置最大差 14.32 mm。短段只约束初次接触附近的可见表面，可能吸收代理几何、遮挡或插值误差，切换后的轨迹对微扰敏感。单个案例无法分离这些因素，也不能判定真实物性更近或更远。保留冻结值 0.49，未按复核结果重新选模。
