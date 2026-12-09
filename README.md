# Neural WM

研究目标是从场景观测初始化显式三维状态，在无 coding agent 的条件下预测交互后的运动。近期问题是给定几何、初态和物性，局部图网络能否在未见场景中预测刚体碰撞后的平移与转动。

第一阶段使用公开仿真轨迹监督刚体状态，保留确定性几何查询、动量更新和辛欧拉积分。后续设想包括多视角或单图初始化，以可微投影产生深度、实例掩码与光流，再用真实视频误差校准场景物性；EdenLive 可作为下游视频细化候选。当前验证聚焦于动力学输入和接触图。

- [术语](GLOSSARY.md)
- [刚体接触响应设计](docs/adr/0001-rigid-dynamics.md)
- [第一次公开轨迹核验与复现](experiments/contact-audit/README.md)
- [协作与任务跟踪](AGENTS.md)

首轮动力学实验已完成。可直接观看[未见场景的同步三路回放](experiments/dynamics/results/replay.mp4)，或按[推演命令与评估结果](experiments/dynamics/README.md)从相同初态重跑。仓库随附[公开数据子集](experiments/data/README.md)、[训练权重与验证记录](experiments/dynamics/TRAINING.md)和[解析受控用例](experiments/dynamics/CONTROLS.md)。

[扩大 MOVi-A 训练与测试](experiments/scale/README.md)比较了 6、64 和 960 个训练场景，并提供损失曲线和同一撞击的回放。

[训练预算与 GNN 宽度对照](experiments/budget/README.md)把两种宽度各训练至 1,835.52 万次图曝光，并在同一批留出场景上比较冲量与 48 步轨迹。
