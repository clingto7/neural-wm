# MOVi-A 接触冲量模型的训练规模实验

本实验保持首轮 GNN、损失、积分器、步长、采样密度、优化器和随机种子固定，改变训练场景数和更新预算。首轮发布权重仍可复现旧基线。[模型、数据坐标与首轮实验](../dynamics/TRAINING.md)

## 复现

在仓库根目录执行下列命令。数据准备使用 NumPy、curl 和 PyArrow，也可向 `data.py` 传入 `--duckdb <CLI路径>`。训练和数值评估使用首轮 Python、NumPy、SciPy、PyTorch 环境，图表另用 Matplotlib，MP4 另用 Pillow 和 FFmpeg。两个运行时数据目录应与仓库分开。下载数据按固定 revision 和分片 SHA-256 校验；轨迹读取格式与首轮一致。[数据版本和划分](manifest.json)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python3 -m experiments.scale.data /tmp/movi-scale-64
python3 -m experiments.scale.data --full /tmp/movi-scale-full
python3 -m experiments.scale.fit six
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m experiments.scale.seed_control
python3 -m experiments.scale.fit expanded --manifest /tmp/movi-scale-64/manifest.json
python3 -m experiments.scale.fit_full /tmp/movi-scale-full
python3 -m experiments.scale.fit score --manifest /tmp/movi-scale-64/manifest.json
python3 -m experiments.scale.fit score-full --manifest /tmp/movi-scale-64/manifest.json
python3 -m experiments.scale.validate_heldout /tmp/movi-scale-full
python3 -m experiments.scale.evaluate /tmp/movi-scale-64 --include-full
python3 -m experiments.scale.evaluate --extension /tmp/movi-scale-full
python3 -m experiments.scale.figures curves
python3 -m experiments.scale.figures impulses
python3 -m experiments.scale.figures replay --run full
python3 -m experiments.scale.coverage /tmp/movi-scale-full/manifest.json
python3 -m experiments.scale.impulse_bound
```

训练集使用上游 MOVi-A 的 6、64 和全部 960 个不同训练场景，按场景隔离训练、验证、测试。各场景包含 480 个 240 Hz 观测。每个数据版本均沿用首轮的固定步幅和强冲量附近窗口，同一实例每体 128 个基元。一个训练样本是一张带有效候选边的整场景单步图。每批 8 张图，网络有两轮消息传递，隐藏维度 48，AdamW 学习率 0.001。训练的单步损失按候选边涉及的活动刚体归一，几何图只读当前状态。[训练配置](config.json)

## 曲线与选模

训练曲线为在线小批次损失按参与监督的刚体数加权，验证损失在固定权重下计算。三个实验都使用 movi_15 和 movi_27 的固定验证窗口选择 checkpoint，另用 10 个验证场景检查选择的泛化。前两个实验逐轮计算验证损失。全量实验每 1,000 次更新检查一次，横轴的等效轮数是累计样本曝光数除以该训练集不同图数。[损失曲线](results/loss.png) · [验证集逐场景数值](results/validation.csv)

6 场景对照固定跑 72 轮。64 场景从 72 轮起允许早停，上限 160 轮，当验证损失连续 16 轮未达到 1% 的相对改善时停止。全量实验把检查间隔换成更新次数，至少训练 51,624 次，以覆盖 64 场景的相同预算，设定 16,000 次更新的耐心和 100,000 次更新上限。各自保存已观测验证损失最低的权重，另保存固定预算的对照权重。主对照使用同一初始化种子。另在 6 场景上更换两个种子，重做初始化和批次打乱。64 与 960 场景各训练一个种子。权重固定后，用剩余的 108 个官方验证场景复核单步损失。

## 测试口径

先固定数据行和评分脚本，再比较权重。主测试面板覆盖官方 test 前 16 个场景，含先前检查过的 movi_4、movi_72。所有符合阈值的空中偏心撞击步都计入，包括没有候选边的步。每个推断撞击初始化一个 48 步自主窗口；另评估每个场景开始的 48 步以及符合条件的支撑和落稳窗口。扩展面板覆盖官方 test 其余 104 个场景。逐步冲量评分包含全部合格事件，48 步推演只取各场景第一起合格事件，避免在事件密集场景反复采样同一段运动。所有试验按场景取等权均值。成对 bootstrap 以场景为重采样单位，重采样 10,000 次，区间仅描述场景间差异。[主测试窗口](results/evaluation/windows.json) · [扩展测试窗口](results/extension/windows.json)

冲量参照由相邻记录帧的速度差扣除重力，再乘质量。筛选施加反向动量、离地、几何邻近和角速度变化条件，属于轨迹推断。逐步误差从观测状态出发，记录指定物体对的边冲量和各体净冲量。推演位置误差则从窗口起点独立推演全部物体，对撞击对和 48 个预测帧取均值。论文的末步 RMSE 与这里的窗口平均欧氏误差口径不同。

## 结果

960 场景提供 86,108 张不同的单步训练图；全程呈现 583,976 张图，更新 73,000 次，约 6.78 次遍历。固定两场景的验证损失在第 57,000 次更新最低（0.15347），之后 16,000 次更新没有达到预定的相对改善条件。末次训练和选模验证损失分别为 0.19358 和 0.15919。全量运行在 Mac CPU 上用时 640 秒，含 118 秒构建缓存。[选中权重](results/full/best.pt) · [逐千步曲线](results/full/curve.csv) · [运行记录与哈希](results/full/run.json)

| 训练版本 | 不同训练图 | 实际更新 | 评估权重更新 | 独立 108 个验证场景的单步损失 |
|---|---:|---:|---:|---:|
| 原始 6 场景 / 第 18 轮 | 519 | 1,170 | 1,170 | 0.28342 |
| 6 场景 / 继续训练 | 519 | 4,680 | 2,730 | 0.30112 |
| 64 场景 | 5,736 | 51,624 | 29,397 | 0.21317 |
| 960 场景 | 86,108 | 73,000 | 57,000 | 0.20366 |

108 个场景含 9,683 张验证图和 45,360 个活动刚体标签。960 场景模型在与 64 场景最佳权重相同的第 29,397 次更新时，独立验证损失为 0.21082。对原 6 场景，三个种子的最低固定验证损失出现在第 42、50、32 轮。三个种子在第 72 轮的训练损失均低于各自第 18 轮，固定验证损失均高于第 18 轮。[独立验证数值](results/validation-heldout.csv) · [随机种子对照](results/seed-control/summary.csv)

| 独立测试扩展面板 | 48 步平均位置误差（cm） | 单步冲量向量误差（N·s） |
|---|---:|---:|
| 零接触冲量 | 18.60 | 4.495 |
| 解析响应 | 7.22 | 2.503 |
| 原始 6 场景 / 第 18 轮 | 9.30 | 3.874 |
| 64 场景最佳权重 | 7.42 | 3.689 |
| 960 场景 / 同预算 29,397 次更新 | 6.44 | 3.782 |
| 960 场景最佳权重 | 6.25 | 3.577 |

扩展面板的 104 个场景有 78 个符合撞击筛选。全部 375 次推断撞击中有 324 次在观测初态包含目标物体对的候选边。960 最佳权重相对于原始权重，位置误差减少 3.05 cm（按场景配对的 95% 区间为 2.17–3.93 cm），单步冲量向量误差减少 0.296 N·s（0.170–0.425）。相对于解析响应，位置误差差值为 −0.969 cm（−1.933 至 +0.007），冲量向量误差差值为 +1.074 N·s（+0.772 至 +1.424）。[逐场景及配对结果](results/extension/paired.csv) · [逐事件幅值散点](results/impact-magnitudes.png)

在 movi_4 的第 31→32 帧，用观测状态初始化，物体 0 和 2 仅有一条候选边。轨迹推断的冲量幅值为 11.635 N·s，原始、64 和 960 场景权重分别给出 0.038、0.305 和 7.706 N·s。960 场景权重的向量误差为 5.623 N·s。此目标在边法向和滑动切向的分量分别为 4.321 和 −10.794 N·s；解码器约束每个切向分量的绝对值不超过法向分量，对这条边得到 4.577 N·s 的向量误差下界。从第 23 帧自主推演时，960 场景权重在第 30→31 帧提前施加了 6.886 N·s，随后第 31→32 帧目标物体对没有边；整段 48 步的位置误差为 8.00 cm，解析响应为 4.49 cm。[回放](results/movi_4-full.mp4) · [逐帧冲量](results/movi_4-impulses.csv)
