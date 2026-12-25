# #69 · M5.1 刚体高斯视觉

从 experiments/active_real2sim 运行。沿用已有 P、D、M4_PANDA、PYTHONPATH
（m4-env Python 3.12、Torch 2.16.0、MuJoCo 4.1.0、m5-geometry）。
仅评测端运行 #67 的本地工位检查，使用 B 档 dev 的 notched-1，种子 24、91、42。
它通过 capabilities、sense 取得同步帧 0（0 s）并另做至 5400 帧的回放。
视觉仅加载帧 0 的方法快照，不读取审计、动作、留出结果或私有几何。

```sh
set -e
export OMP_NUM_THREADS=1 KMP_USE_SHM=0
R=$(mktemp -d "$D/p1-69/visual.XXXXXX")
"$P" -B m51_scene_check.py "$R/scenes" > "$R/check.log" 2>&1
"$P" -B -m unittest test_m51_visual test_m51_scene > "$R/test.log" 2>&1
for i in 24 91 42; do
  "$P" -B m51_visual_check.py "$R/scenes/$i/world/snapshot.json" "$R/cpu$i" >> "$R/cpu.log" 2>&1
done
# 已有 CUDA + gsplat 环境可独立加载相同方法快照
"$P" -B m51_visual_check.py "$R/scenes/24/world/snapshot.json" "$R/gpu24" --backend gsplat --size 96 > "$R/gpu.log" 2>&1
```

## #72 接口

```python
from m51_visual import build, render, gradient
cloud = build(snapshot["world"])
rgb, depth_m, alpha = render(cloud, pose, camera, (H, W), backend=backend)
status, grad = gradient(cloud, pose, camera, target_alpha, occluder=other_depth_m,
                        backend=backend)
```

pose 为浮点 Torch 向量，世界系绝对 xyz（m）加 #71 顺序 wxyz（内部归一化），
或 xyz 加绕 +z 的 yaw（rad）。初值为 origin_m 加单位四元数。
render 保留计算图，可自定义 RGB-D 损失。gradient 返回轮廓 MSE 对原始输入的同形导数，
可交给上游 VJP。target_alpha 为同设备 H×W 软掩码。可选的其他物体光轴深度
应来自独立遮挡估计，0 表示未知。比预测期望深度近的像素从损失中剔除，
可见性判断不求导。按预测无支持、全部被挡、有效目标为空的顺序返回
out_of_view、occluded、no_foreground 和 None，支持阈值 0.05。

camera 使用工位 K（无偏斜，像素中心 i+0.5）及 world_T_camera（右、下、前）。
#67 按公开顶视深度高于估计桌面 8 mm 的连通域和已知机器人射线去除机器人，
提供局部盒与区域中值 RGB。复制顶面按最大 8 mm 间隔采样独立视觉点，
各向同性标准差 5.2 mm，峰值不透明度 0.95。无碰撞写回。按光轴深度前向合成，
输出黑底预乘 RGB [0,1]、条件期望深度 m（只在前景使用）、软轮廓。
torch 使用透视雅可比、32 点分块与反向重算，限小图。
gsplat 使用 CUDA float32 原生 RGB+ED 光栅化，截断和排序边界可能产生差异。

## Mac 验收

view.npz 含 rgb、depth_m、alpha。result.json 保存标定、位姿、梯度和内存。
虚拟相机距原点约 0.65 m，倾角 0.21 rad，横移 15 mm。以未扰动同一模型的
alpha 为目标，扰动 xyz (+9, −6, +4) mm，四元数 (1,.04,−.03,.07)。
逐分量中心差分，CPU 双精度步长 1e-6，GPU 平移 0.2 mm、四元数 .002。
两组相对 L2 误差分别须低于 CPU 1e-4 或 GPU 0.15（GPU 待复核）。

|种子|高斯数|48² 前景像素 (>0.5)|平移误差|四元数误差|
|---|---:|---:|---:|---:|
|24|345|425|7.99e-10|3.84e-11|
|91|214|272|6.62e-10|3.69e-11|
|42|241|372|9.08e-10|5.93e-11|

Mac 单进程峰值 RSS 最大约 296 MiB。三例空目标和合成 0.1 m 遮挡屏均拒绝输出梯度。
这些检查验证局部导数。没有实测新视角真值，不能据此推断跟踪精度或探索收益。
顶面单色先验会遗漏侧壁、底部及被挡纹理，掠射角或大翻转会失真。
