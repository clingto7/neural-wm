# M4.12 · 双视角训练观测（#33）

在完整估计世界的同一帧状态上调用 `Vision(world, seed=0, randomize=False)`。通过上下文管理器或 close 释放渲染资源。capture(goal, mode, task) 返回与公开传感器相同字段的 top、wrist、encoder。单次调用按当前 qpos 和 time 采集，不推进时钟或缓存，训练循环负责采样频率。可选 goal 为估计世界物体原点的 x、y（m）和 yaw（rad）。pose 绘制碰撞盒投影，region 绘制边长 240 mm 的区域，均不参与碰撞。无目标时不绘制。

- native 为 MuJoCo 原生 RGB-D。mixed 基于同一几何和相机，在渲染副本中移走物体代理，再将自建的局部 XYZ/RGB 高斯按当前完整刚体位姿投影。要求 world 包含 splats。按像素深度剔除背景以后的贡献，再从近至远合成。各向同性 2.6 mm 标准差，峰值不透明度 0.85，3σ 截断，近裁剪 40 mm。深度取累积不透明度过半的位置，否则保留原始场景深度。使用简化焦距缩放和 CPU 合成，非可微训练观测，不等价于 gsplat 优化器，不补全未见表面。
- randomize=True 时以指定种子采样整回合共享的 RGB 各通道增益 [0.85, 1.15]。reset(seed) 重采样外观，物理世界另行 reset。默认无传感噪声。未访问目标世界私有数据。

## 本机配对复核

在本实验目录执行，D 为已有实验临时根，P 为已知 Panda XML。用全新目录名复现。2026-12-24 输入为 m4fit.gKahOb/frozen.json，世界清单 SHA-256 为 ec1af0f32826cf276ca72f98a3042025e16b90eb43f490fb183a9ec83abbf53a。

~~~sh
S=$PWD
D="$HOME/Documents/tmp/neural-wm-active-real2sim"
P="$HOME/ws/asid/env/robot/inverse_kinematics/franka/panda.xml"
X="$D/m4-env/bin/python"
cd "$D"
export PYTHONPATH="$S" M4_SPLAT_WORLD="$D/vision33-world"
"$X" -B -m m4_world m4fit.gKahOb/frozen.json "$P" "$M4_SPLAT_WORLD"
"$X" -B -m unittest test_m4_vision
"$X" -B -m m4_vision_check "$M4_SPLAT_WORLD" vision33-c
~~~

MuJoCo 4.1.0，M4 工位推动 6.4 s，10 Hz 帧 0–64，160×160 双相机，目标 [0, 0.14, 0.15]。paired.npz 保存状态、时间、内外参、双路 RGB-D。两条路径时间与标定逐项相等。单次本机采集每对图像原生平均 17.81 ms，混合 85.72 ms，未计磁盘写入。仅作开销参考。Mac 驱动提示缺少 ARB_clip_control，深度精度受限。

前两轮分别发现前景 RGB 严格一致断言失败、排除 1 像素边界后仍有差异。最终按两种检查分别记录。此开发场景顶视深度小于 0.66 m 的 451867 个已知前景像素深度全部一致。原生与混合前景 RGB 有 1311 个边界像素和 6 个内部像素不同，原因未完全确认。独立检查混合渲染前后，每帧每个相机中位于最近高斯之前的已知像素颜色与深度均未被高斯覆盖。合成测试另验证同像素的部分遮挡和重排序。保留差异，不推断真实迁移效果。
