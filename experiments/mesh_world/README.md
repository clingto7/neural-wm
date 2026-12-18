# Mesh World v1 · A1

只验证已知几何和 Blender 直接实例掩码的跨引擎校准。B 组禁止人工指定尺寸、位置和朝向。geometry.py 仅测试配准和碰撞盒提取，尚未接入 SAM 或 Hunyuan。

## 本机复现

在 experiments/mesh_world 下使用已有 Python 3.11 环境。PyBullet 3.2.7、NumPy 2.4.6、JAX 0.10.2、MuJoCo 和 MJX 4.1.0、Torch 2.6.0、SciPy 1.17.1、Blender 5.2.2。以下路径对应本机已有 uv 缓存。每次用独立输出目录。

```sh
set -e
P="$HOME/Documents/tmp/wm4c/mj/bin/python"
D=$(mktemp -d "$HOME/Documents/tmp/wm-mesh-v1.XXXXXX")
export PYTHONPATH="$HOME/.cache/uv/archive-v0/YCDh3mNQv4zBVYf1"
"$P" -Bu world.py "$D"
/Applications/Blender.app/Contents/MacOS/Blender -b -t 4 --factory-startup --python-exit-code 1 -P capture.py -- "$D"
"$P" -Bu evaluate.py "$D"
"$P" -Bu replay.py "$D"
"$P" -Bu check.py "$D"
"$P" -Bu demo.py "$D" 8791
```

浏览器打开 http://127.0.0.1:8791/ 。每次请求重新推演相同初速度的三个世界，播放时拖动视角。使用已有联合拟合结果，页面没有在线训练。三列是正交几何预览，校准使用固定透视相机。

## 数据和分组

- z 轴向上。A1 已知纸盒 22 × 13 × 7 cm，质量 1 kg。PyBullet 和 MJX 均为 240 Hz。采样第 0–240 步，每 8 步一帧，含首帧共 31 帧。Blender 输出 256 × 160，30 Hz。相机参数和动作见 world.py。capture 文件保存 RGB、直接实例标签、首帧光轴深度（m）。姿态文件是生成端真值，仅供渲染和检查。
- 参考摩擦分别为 0.18、0.32。每组只用一次 (0.95, 0) m/s 滑动。初值 0.11、0.42。fit 只接收掩码、模拟接口、监督模式和初值，不读参考物性或三维轨迹。解析对照将前 7 帧质心反投影到质心高度，以已知初速度拟合减速度。
- CPU 使用凸投影边界的软掩码，边界宽度 0.55 px。局部求导时固定凸包拓扑，不支持凹轮廓。质心像素距离平方除以 400，轮廓为 1 减软 IoU，联合损失取两者之和。Torch 位姿梯度乘 MJX 前向导数，有界 L-BFGS-B，范围 0.07–0.5，最多 20 次迭代。中心差分仅作起点诊断。
- scores.json 逐动作记录三维质心 RMSE、末帧误差、停止帧差、最大穿透和最大转角。停止由水平帧间速度最后一次超过 0.02 m/s 推断，末帧仍移动记空。移动平均对慢、快、侧向、斜向四段等权，静止单列。该批动作已经用于开发诊断。
- directions.json 冻结上述参数，另测 0.82 m/s 的八个方向。仅改变回放摩擦锥。椭圆锥求导在本机出现 NaN，训练使用棱锥。保留所有优化器状态，包括 0.32 从 0.42 开始联合拟合的异常停止。check.py 是事后回归检查，不能代替独立验收。
- 几何检查使用真值掩码和单位立方体测试输入。假设相机已标定，物体直立，顶面可见，背景以水平桌面为主。由可见顶面拟合定向矩形，生成网格须预先统一为 z 向上。长方体前后朝向仍有 180 度歧义。
