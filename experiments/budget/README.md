# MOVi-A 训练预算与网络宽度

比较同一个局部接触 GNN 在两个训练预算和两个网络宽度下的泛化。宽度 48 和 96 分别有 37,347 和 143,811 个可训练参数。两种宽度使用相同初始随机种子、打乱顺序、批大小、学习率计划、损失、积分器、数据和选模规则。训练从头开始，短预算权重来自同一条优化轨迹。扩大宽度也会增加每一步的计算量。

## 实验口径

一次优化更新消耗一个全局 batch。一张图是从一个观测状态预测下一步的一次监督。一次曝光是同一张训练图被送入训练一次。

| 实验 | 优化更新 | 每次更新的样本数 | 总样本曝光 |
|---|---:|---:|---:|
| 首次 960 场景训练 | 73,000 | 8，轮末尾有短批次 | 583,976 |
| 本实验短预算对照 | 4,562 | 128 | 583,936 |
| 本实验每个宽度的完整预算 | 143,400 | 128 | 18,355,200 |
| HOPNet MOVi-A | 38,400 | 478 个轨迹步 | 18,355,200 |
| FIGNet | 1,000,000 | 128 | 128,000,000 |

本实验沿用[上轮的冻结划分与采样](../scale/README.md)，从 960 个训练场景获得 86,108 张含候选边的单步训练图。长预算约相当于 213 次遍历。HOPNet 在轨迹内累积梯度，每轮覆盖每条轨迹的 478 个时间步。本实验打乱已有单步图，多次复用相同的候选边和监督。两者的架构、单样本开销和数据多样性不同。[HOPNet 补充材料 §2.3、§3.5](https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-025-62250-7/MediaObjects/41467_2025_62250_MOESM1_ESM.pdf) · [FIGNet 附录 B、C](https://arxiv.org/pdf/2212.03574)

保留短预算、末次和固定两场景验证损失最低的权重。比较末次权重时，两个网络看过完全相同的训练图序列；对应的最优权重可来自不同训练进度。另用十个验证场景观察训练趋势。选定权重后在另外 108 个验证场景上评估，测试集沿用冻结的扩展面板，MOVi-4 单独诊断。扩展面板在上轮已报告，用于跨轮比较；本轮没有新的独立测试分割。

## 复现

运行时环境使用已有的 NumPy、SciPy、PyTorch 和 CUDA，作图另需 Matplotlib。数据目录应为已核验的完整官方划分。缓存构建复用原始图和监督，对缓存分拆的 86,108 张训练图、181 张选模图和 922 张诊断图进行计数校验。下列环境变量指定仓库之外的运行数据。训练中断后，重新执行相同的 fit 命令即可从最近的恢复点继续。

```sh
export DATA=/tmp/movi-scale-full CACHE=/tmp/movi-budget-cache OUT=/tmp/movi-budget-weights
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m experiments.budget.train prepare --data "$DATA" --cache "$CACHE"
for width in 48 96; do
  python -m experiments.budget.train fit --width "$width" --cache "$CACHE" --output "$OUT" --device cuda --precision tf32
done
python -m experiments.budget.evaluate "$DATA" "$OUT"
python -m experiments.budget.figures "$OUT"
```

两种宽度在前 4,562 次更新使用学习率 0.001，之后按余弦曲线降至 0.0001。AdamW、梯度裁剪和角速度项权重见[配置](config.json)。短预算到长预算的变化同时包括额外更新和预定的学习率衰减。误差采用[原始坐标系和损失定义](../dynamics/TRAINING.md)。选模不使用测试误差。这个容量对照固定图的构造方式、消息传递轮数和冲量输出约束，因而增宽不能消除不满足几何约束的目标带来的误差。
