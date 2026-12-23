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
