# M4.10 完整 Panda 接触窗口后端对照

沿用 M4_WORLD 的导出目录与同一 L1 推送。取完整估计世界第 2600 个物理步为初始状态，回放随后 96 ms 的实际控制量和重力补偿力，覆盖接触前后。每个副本沿 x 偏移编号模 8 的毫米数。两后端共用完整碰撞网格、控制序列和初始状态。仅测开环状态推演，未包括渲染、反馈策略、重置或训练。串行原生运行是配对参考。轨迹记录为每 tick 末的时间、14 维 qpos 和 13 维 qvel，SI，四元数 wxyz。

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XLA_FLAGS='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
python -B -m unittest test_m4_batch
for impl in native jax warp; do
  python -B m4_bench.py "$D/world" "$D/b-$impl" --backend "$impl"
done
python -B m4_bench.py "$D/world" "$D/b-native8" --batch 8
~~~

Mac arm64、MuJoCo 4.1.0、JAX 0.10.2 CPU x64、Python 3.12.14。2026-12-24，预热一次后取三次中位数，吞吐为所有副本合计物理步每秒，内存为单进程峰值 RSS。导出世界清单 SHA-256 为 082145a1f55255278591fe585ac457dadc0af2cb1dd80b2b184eead695822b4e。

| 后端 | 批量 | 首次耗时 s | 吞吐 | RSS MiB | 平面位置 RMSE mm |
|---|---:|---:|---:|---:|---:|
| 原生两线程 | 2 | 0.00224 | 150303 | 196 | 0 |
| 原生两线程 | 8 | 0.00811 | 127936 | 206 | 0 |
| MJX JAX CPU | 2 | 46.24 | 8.08 | 1438 | 0.00852 |

同配置重复输出一致。原生串行与控制源轨迹最大绝对分量差约 8.4e-15。MJX 对机械臂网格大共面多边形给出警告。Mac 没有 Warp、MuJoCo Warp 或可用 CUDA，显存和 GPU 性能未知。上述窗口不外推 GPU 结果。首版数字近亲及非求导状态训练选原生 CPU 批量 rollout，MJX 保留用于可微辨识。GPU 主机可用同一命令复测，比较前检查实际设备、依赖、队列和可用显存。没有 Warp 时对应入口明确输出 unavailable。

## M4.11 数字近亲

Cousins(path, count, mode, hypotheses, seed, task, horizon, workers) 从 M4_WORLD 目录生成独立副本。默认使用同一个已导出世界。multiple 额外接收同一几何及物体坐标系下的 M32 belief 列表，逐回合均匀采样基准或附加假设。perturbed 分别对桌面和推杆摩擦乘 [0.8,1.2] 内的均匀因子并截断到给定范围。combined 先采样假设再扰动。沿用 M32 的正质量、惯量可实现性和数值边界检查，质心、主惯量、转轴和接触对写入独立模型。采样频率不能解释成后验概率。

每个副本的随机键为 seed、副本号和该副本的回合号。先生成 pose 或 region 的目标 x、y、yaw，再生成初态平移，便于跨模式配对。metadata 保留来源、物性和随机键。reset(indices) 可只重置部分副本。step 接收形状 N×步数×20 的开环序列，前七维为速度伺服输入，后 13 维为外加广义力，含调用方定义的补偿。act(target_joints,ticks=20) 提供串行反馈入口，逐步算关节目标的比例控制和偏置补偿。均返回 N×28 完整估计状态和 N 维 done，支持到时和掉桌终止，已终止副本状态保持至显式重置。传感器、奖励、策略和目标世界安全控制不在训练状态批处理内。使用结束后调用 close()。

~~~sh
python -B -m unittest test_m4_batch test_m4_cousins
python -B m4_cousins.py "$D/world" "$D/cousins.jsonl" --seed 53 --count 4 --episodes 2
~~~

2026-12-24，沿用上节 Mac 与导出世界，副本共享同一条 6400 步控制输入，终止于 6.4 s。四种模式共 32 条轨迹均按时终止。首回合 multiple 的四个副本恰好都采到基准，第二回合第一个副本采到附加假设。演示用手设假设，局部水平质心为 (−20,25) mm，桌面和推杆摩擦分别 0.25 和 0.6。该演示只验证采样、物理运行和终止，不用于判断训练收益。

## 4090 补测

2026-12-24，radar，x86_64，RTX 4090，Python 3.12，MuJoCo 与 MJX 4.1.0，JAX CUDA 12 0.10.2，mujoco-warp 4.2.0，warp-lang 1.20.1。输入为 m4probe.OqsR9A/out/one/estimate0，清单 351c0a28ad92。沿用上述 96 步和三次重复，改用 --batch 8，原生和 Warp 加测 --batch 128。限制 CPU 0–5、单线程 BLAS、关闭 JAX 显存预占，GPU 有约 24% 背景使用。Warp 按运行时要求从原生模型分配 data 并使用 float32，其余 float64。第一次误传 MJX 模型时初始化失败，修复见 094fc7a。

| 后端 | 批量 | 首次 s | 步/s | JAX 峰值 MiB | 平面 RMSE mm |
|---|---:|---:|---:|---:|---:|
| 原生两线程 | 8 | .00448 | 226914 | 无 | 0 |
| MJX JAX | 8 | 30.65 | 334 | 2127 | .00427 |
| MJX Warp | 8 | 40.02 | 25917 | 32.3 | 2.525 |
| 原生两线程 | 128 | .05569 | 227707 | 无 | 0 |
| MJX Warp | 128 | 4.34 | 251277 | 35.7 | 2.583 |

大批量复用编译缓存。显存列为 JAX memory_stats 的 peak_bytes_in_use，未包含 Warp 直接分配和驱动开销。Warp 128 重跑与预热轨迹全状态最大分量差 4.7974，混合单位，仅表示未严格复现。其余为 0。大批量吞吐交叉点尚未精测。当前小批量训练选择原生，保留重复性与短窗口一致性，辨识仍用 MJX。缺少大批量 JAX、长时反馈和渲染吞吐对照，不外推到密集大规模训练。
