# 两个空中方块的偏心碰撞

## 数据与选择

使用 RigidFormer-MOVi 的 movi_a / train 第 0 行 movi_1。HOPNet 通过 Kubric/PyBullet 生成轨迹，RigidFormer 整理发布。本场景有五个刚体，记录 480 帧，采样率 240 Hz，求解器内部为 2400 步/秒。这里帧号从零开始。质心位置使用世界坐标米，四元数顺序 wxyz，角速度为世界系 rad/s，重力为 (0,0,-10) m/s²。由网格坐标到世界坐标的变换为 x + size · R(q) · p。[固定版本数据卡](https://huggingface.co/datasets/frankzydou/RigidFormer-MOVi/blob/e78514b479b11acfa5d23d28f1211d7830646ff9/README.md)

浏览全段速度变化，找到 47→48 帧两个活动物体同时产生反向动量变化的窗口。实例 0 和 1 都是质量 2.99908224 kg、网格缩放 1.4 的方块，此时质心分别高于地面 2.20 和 1.88 m。仓库保存五个物体在 40–54 帧的状态。数据行没有惯量张量；对转动只核验角速度变化，后续角动量监督需要查明仿真器使用的惯量，或明确记录几何估计。事件通过轨迹推断，时间定位精度为一个采样间隔。

## 观测

从速度差中减去重力贡献，以 m(Δv − gΔt) 估计净非重力冲量。实例 0 得到约 (2.396, 1.886, 0.471) N·s，实例 1 方向相反。两者大小均为 3.085 N·s，其余三个物体在该步的非重力冲量均小于 0.000001 N·s。两个方块此前角速度为零，该步后角速度大小分别为 2.405 和 1.511 rad/s。位置、四元数、线速度与角速度原值在 [window.json](fixture/window.json)。

按三角形面积在碰撞网格上采样基元中心。每个实例独立固定随机种子，每帧用该实例的已知位姿变换同一组局部中心。此次仅核验高斯中心与有限球形包络的近邻查询，没拟合渲染协方差。选取每侧 0.075 m 的包络半径作为工作假设。候选图只读第 t 帧，对照量使用第 t→t+1 帧速度差。

| 起始帧 | 每物体采样数 | 最近中心距 m | 跨实例候选边数 | 该步实例 0 冲量大小 N·s |
|---|---:|---:|---:|---:|
| 46 | 128 | 0.0855 | 3 | <0.000001 |
| 47 | 128 | 0.0715 | 3 | 3.085 |
| 48 | 128 | 0.0592 | 3 | <0.000001 |
| 46 | 512 | 0.0687 | 15 | <0.000001 |
| 47 | 512 | 0.0607 | 21 | 3.085 |
| 48 | 512 | 0.0558 | 29 | <0.000001 |

两种密度在速度突变前都覆盖了这对物体。前后帧也有候选边，因此边数不能单独确定碰撞时刻或冲量大小。增加采样点同时改变了离散采样位置，此单例可说明直接累加各边响应对采样敏感的风险。未获取真实接触点，局部作用位置与冲量分配仍待验证。完整逐帧结果见 [observed.csv](observed.csv)。

## 复现

在本目录用 Python 3 和 NumPy 2.0.2 运行下列命令，样本与网格已随仓库提供。

```sh
python3 audit.py > /tmp/neural-wm-audit.csv
diff -u observed.csv /tmp/neural-wm-audit.csv
```

可从上游行接口独立重取轨迹，重新裁剪后与仓库样本比对。行接口随上游更新，fixture 的 SHA-256 为 52f4a9f57959c0199c95078c397ce3311d1b8f4a05f29038b7d029a4ea8882e1。

```sh
curl -fsSL 'https://datasets-server.huggingface.co/rows?dataset=frankzydou%2FRigidFormer-MOVi&config=movi_a&split=train&offset=0&length=1' -o /tmp/neural-wm-row.json
python3 extract.py /tmp/neural-wm-row.json | diff -u fixture/window.json -
```

## 数据署名与许可

窗口经字段选择与裁剪，来自 RigidFormer-MOVi、Amaury Wei 和 Olga Fink 的 HOPNet MOVi 场景，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。[上游数据](https://huggingface.co/datasets/frankzydou/RigidFormer-MOVi)

cube.obj 为原样复制的 Kubric KuBasic 碰撞网格，按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 使用。[固定版本网格](https://huggingface.co/datasets/frankzydou/RigidFormer-MOVi/blob/e78514b479b11acfa5d23d28f1211d7830646ff9/assets/kubasic/cube/collision_geometry.obj)
