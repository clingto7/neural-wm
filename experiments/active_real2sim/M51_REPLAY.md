# M5.1 编码器重放（#71）

依 ADR 0008，仅做仿真执行后诊断。公开工位 m5.1、B 档、dev notched-1 种子 24，使用 #67 在 0 帧重建的 m32-1 快照和 probe 的三个连续 L1 包（1800、3600、5400 帧）。接收端只用公开 sense，方法不读审计、物体真值、种子或目标。#64 的 align 用于相机曝光索引，不把编码器降至视频帧率。

## #72 / #74 接口

在 experiments/active_real2sim 下使用 M5_STATION.md 的 P、M4_PANDA、D、PYTHONPATH。Python 3.12，MuJoCo 和 MJX 4.1.0，JAX 0.10.2，CPU 双精度。

```python
import jax, os
import m51_replay as r

path = r.motion(rows, os.environ["M4_PANDA"])
reference, contact = r.native(r.model(saved, full=True), path)
proxy = r.model(saved)
baseline, _ = r.native(proxy, path)
run = r.mjx_replay(proxy, path)
mu = saved["belief"]["values"]["table_friction"]
(poses, hit), (dposes, _) = jax.jvp(run, (mu,), (1.,))
```

rows 从复位开始，每项含轮询 frame 和 encoder 的 time_s、joint_rad（七维 rad）。同时间戳去重，缺读数不外推，末帧取最后有效编码器。减首样本时钟偏置后转 1 ms tick。公开 Panda FK 得到世界系 TCP，位置线性插值，姿态沿最短弧匀速插值。path.pose 与输出物体位姿均为 0..N 帧 xyz（m）和单位 wxyz。path.velocity 是出发帧 0..N−1 的世界线速度（m/s）和局部角速度（rad/s）。从估计初态连续积分，包间不复位。hit[t] 是估计引擎第 t 步直接报告的工具接触（距离 ≤0），不表示目标世界标签。

完整原生路径保留所有估计盒和 #67 有限桌面。m32 默认平面 z 取 origin_m[2]，强制核对 top_m。两条代理路径用单个轴对齐局部包围盒、原估计惯量和无限水平面。每帧要求物体包围球的平面投影完全位于 support_m 内，近边也可能被保守拒绝。普通调用抛 ValueError，JAX 变换中越界整条位姿置 NaN，调用者须检查原值有限再用导数。禁止向 MJX 传多盒。三者均以每步覆盖位姿与速度的 10 kg 自由胶囊代替机械臂，无反馈控制。仅验证桌面摩擦的前向 JVP，接触切换处无平滑保证，不承诺反向模式或可辨识性。

## 本地复现

```sh
R=$(mktemp -d "$D/p1-71/run.XXXXXX")
export TMPDIR="$R" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false --xla_cpu_parallel_codegen_split_count=1"
REPLAY_CAPTURE="$R/live" "$P" -B -m unittest test_m51_replay -k public >"$R/capture.log" 2>&1
REPLAY_DATA="$R/live/public.json" "$P" -B -m unittest test_m51_replay >"$R/check.log" 2>&1
```

图形采集入口 m51_replay_check.capture(directory, keep_video=True) 在全新目录另存 top.json，按曝光时间去重，保留轮询 frame、top.time_s、标定和公开 RGB-D，可用 target_client.decode_camera。默认关闭。public.json 包含 saved、rows、aligned、actions、longest_ms 和 FK 校验，private.audit 仅属评测端。重放按实测时间执行，采集时只在测量点核对 FK。超过 10 ms 的区间见 path.gaps，超过 200 ms 默认拒绝，长缺口保留作失败案例。若遇拒绝，另建目录重新采集，不能据插值验证缺失段的接触。CPU 设置限制数值库线程与编译并行度，无硬绑核。macOS 验收进程每 100 ms 检查峰值 RSS，超过 2 GiB 退出 137。

## 本机样本

360 次读数，最长间隔 56 ms，FK 与工位公开矩阵最大元素差 4.44e-16。31 盒完整路径、原生代理、MJX 代理各重置重复两次，位姿和接触逐项相同。接触步分别为 423、473、473，首次接触步 4185、4058、4058。完整路径 49 次切换中 47 次在超过 10 ms 的间隔内部。单盒与完整路径位置 RMS 6.32 mm、最大 17.73 mm、最大角差 0.03435 rad。同代理跨引擎 RMS 1.92e-8 m、最大 5.18e-8 m、最大角差 3.09e-7 rad 以内。原生完整两次 1.83/2.84 s，原生代理 0.17/0.20 s，MJX 含编译/热跑 6.97/0.41 s，JVP 8.18 s，峰值约 448 MiB。末位置对桌面摩擦系数的局部导数约 [0.00483, 0.00179, 0.00228] m。合成单盒另用中心差分检查导数。

另一次视频采集有 47 个顶视时间戳，189 次读数。69–428、3628–3841、4434–4956 帧缺口超限，最长 522 ms，覆盖潜在推动阶段，拒绝重放。轮询、渲染和调度使不同采集的时间线不同。Mac 报 ARB_clip_control 不可用，深度精度有限。重复性仅指同一记录，跨引擎偏差不能解释为物体真值误差。
