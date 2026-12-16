# Neural WM

研究问题：对同一个可交互的三维世界，依次提供几段已知干预下的观测，能否让模型更准确地预测**没演示过的交互**？目标是不需要 Coding Agent 为每个场景编程。当前研究同一世界内的跨干预泛化，不要求一次前向重建陌生场景。

## 当前主线：增量校准与可微物性辨识

- [5H 单球环境与复现](experiments/calibration/one_ball/README.md) · [匿名输入与世界更新决策](docs/adr/0004-anonymous-scene-and-world-updates.md)
- [5G 客厅基线](experiments/calibration/README.md#5g--扩展参数和降低几何先验) · [训练、冻结评估和回放](experiments/calibration/full/pipeline.py)
- 独立研究代码包含[实体修订 A4](experiments/entity_a4/revise.py)、[碰撞支撑 A5](experiments/entity_a5/experiment.py) 与[误差归属 M8](experiments/motion/m8/experiment8.py)。尚未接入 5G。

[启动校准实验台](experiments/calibration/README.md)：弹球演示单物性反演，滑块比较互补观测与重复观测。视觉实验可切换引擎掩码、全帧 RGB、亮度和像素错位。梯度实验用 PyTorch 分别验证轨迹与软投影监督，对照相同动力学和 PyBullet 参考轨迹。尚未使用实拍视频。

显式求解器推进刚体状态。校准器根据预测与观测的差异更新物性估计。每次演示可以重置位姿与速度，但保留对同一世界的认识。先从两个隔离的 PyBullet 世界开始：用一个高度的落球观测校准球与地面的反弹响应，换高度测试。再逐步引入滑动、推动和多体碰撞。

先用三维轨迹检查辨识能力，再只给投影观测。校准可以离线，校准后的世界要能实时操作。高斯渲染和视频细化不是首个实验的前提。

- [术语](GLOSSARY.md)
- [当前决策、实验边界与验收标准](docs/adr/0003-incremental-world-calibration.md)
- [协作与任务跟踪](AGENTS.md)

## 历史实验：直接学习接触冲量

[刚体接触响应设计](docs/adr/0001-rigid-dynamics.md) · [编号置换等价性](docs/adr/0002-contact-edge-order.md) · [第一次公开轨迹核验与复现](experiments/contact-audit/README.md)

首轮动力学实验已完成。可直接观看[未见场景的同步三路回放](experiments/dynamics/results/replay.mp4)，或按[推演命令与评估结果](experiments/dynamics/README.md)从相同初态重跑。仓库随附[公开数据子集](experiments/data/README.md)、[训练权重与验证记录](experiments/dynamics/TRAINING.md)和[解析受控用例](experiments/dynamics/CONTROLS.md)。

[扩大 MOVi-A 训练与测试](experiments/scale/README.md)比较了 6、64 和 960 个训练场景，并提供损失曲线和同一撞击的回放。

[训练预算与 GNN 宽度对照](experiments/budget/README.md)把两种宽度各训练至 1,835.52 万次图曝光，并在同一批留出场景上比较冲量与 48 步轨迹。
