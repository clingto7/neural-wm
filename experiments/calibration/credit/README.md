# 6E · 视频残差与参数更新的归属

[ADR-0003](../../../docs/adr/0003-incremental-world-calibration.md) 和 [ADR-0004](../../../docs/adr/0004-anonymous-scene-and-world-updates.md) 要求冻结后独立检验跨动作预测。这里分别检验客厅已发生的更新和 M6 中可重复生成的局部更新。两者不共用渲染器，不合并统计量。没有训练网络。

## 5D 客厅回放

使用 2026-12-17 的 wm4c 存档和 interactive-gs 4b8a467。参考为 Blender 5.2.2，校准时使用 MJX 和 CUDA gsplat。已知对象 3、相机、桌面、初态和动作。5D 人为改变球的颜色及底部密度，详见 [6D](../stages/README.md)。这里不重新训练或渲染高斯。

- A 是拟合用高抛，间隙 0.44 m、水平速度 0.67 m/s。B 是同机位低抛，0.285 m、0.48 m/s。读取每段第 0–30 帧，30 Hz。B 此前已用于诊断，本轮允许用它选候选。
- [choose.py](choose.py) 仅读取拟合存档和两段视频的参考及预测 RGB。在 P（物理 46 步）、S（P 后视觉 46 步）、J（联合 46 步）、K（联合 92 步）间比较全图 MAE、MSE、[M1](../../motion/motion.py) 多尺度时间变化损失和二维运动中心误差。后者用每帧相对时间中位图的 RGB 差平方和作权重，取横纵像素坐标的加权中位数，与 MJX 投影质心比较。仅用于静态机位、单个运动物体的诊断。它可能受阴影和遮挡影响。
- 以 J 为起点，在阻尼、滑动摩擦、重力、刚度四维中分别选择保留 J 或接受 K，按此顺序编码四位二进制。质量固定为 J 的值，因为直接给定速度在这里几乎不提供质量信息。16 组只比较投影运动，不声称有这些组合的 gsplat 视频。局部 Jacobian 的列按参数值的 10% 缩放，unique_px 是去除其他可见列张成空间后的 RMS。只代表线性近似。
- [linear.py](linear.py) 用极小扰动核验导数，再比较线性预测与实际重放。有限差分和参考轨迹不参与更新。
- 写出 choices.json 后才运行 [held.py](held.py)。C 为 [actions.py](actions.py) 的 8 个高度乘 5 个初速度，含反向，和 6D 的 24 组不重叠。Blender 每帧 8 个子步，MJX 960 Hz。仅球和桌子参与碰撞。另取 3 个原动作核验 Blender 导出的直接位姿和 12 条历史 MJX 轨迹。未用接触标签。
- held.json 中 cm 是 31 帧三维球心位置的 RMSE，再按动作等权平均。速度用相邻帧位置差乘 30，角度为四元数夹角换算的旋转误差。每个参数的效应是其余三维固定时接受减保留的 cm，平均 8 对。正值表示退化。数据来自同一个世界，不能当作 40 个独立世界。
- contrasts.json 计算每对组合在 A 和 B 上的二维误差变化方向，分别与 C 上三维误差变化的方向比较。8 对共享参数和动作，只作诊断。linear.json 中 predicted_px 和 actual_px 都是相对于 J 的位移 RMS，带 score 的字段才是与视频测量的偏差。

## M6 合成归属对照

复用 [M6](../../motion/m6/worlds.py) 的 MJX 刚体与解析单高斯投影，直接算候选的 RGB 误差。用新种子 15000–15002，每批 32 个世界，每个世界对应相机、外观、局部中心、质量、多物性、混合、遮挡、无背景纹理 8 种扰动。总计 768 个条件，统计单元为 96 个世界。已知相机名义位姿与背景纹理条件。该合成设置有意隔离误差来源，不能外推至完整重建。

1. A 从 0.34 m 释放，沿 +x 施加 0.075 N·s 冲量。取第 0、2、…、18 帧，用 M6 的鲁棒 Gauss–Newton 步计算 12 个候选。包括保持原值、只拟合物理、只拟合高斯和相机，以及联合解中物理和高斯分别取零、半步或全步的九种组合。九种均保留联合解的相机修正。每个候选都完整重放。
2. 按观测 RGB MSE 最小选择候选。A 用拟合的 10 帧，suffix 用同片第 19–30 帧，A_full 用全部 31 帧。B 从 0.28 m 释放，冲量 0.052 N·s。B_fit、B_suffix 和 B 分别使用相同三个窗口，保持同机位和干扰条件。B_turn 改变机位方位角 0.48 rad。B_reset 对参考和候选均将水平偏移置零、曝光增益置一。B_view 同时做这两项。相机重置是理想条件，未实现自动配准。
3. C 固定三次干预，分别为间隙 0.22 m 加 0.061 N·s 冲量、间隙 0.18 m 加 0.70 m/s 初速度、零间隙加 0.48 m/s 初速度。报告三次各自 31 帧的球心 RMSE 等权均值。RGB RMSE 仅测 C 第一次干预的新机位，0–255。质量误差以克为单位。只在离线评估使用参考位姿和参数，oracle 是每个条件内使用 C 真值选候选的诊断下界。按世界配对重采样 5000 次，种子 42。区间不校正多重比较。
4. synthetic.npz 记录候选分数、选择、物理增量与逐动作误差。report.py 核验规则，另测原本物理正确的前三类条件中物理漂移和超过 5 g 的质量误改。摄像机偏移、曝光属于观测条件，C 的新机位按已校准处理。

## 复现

仓库根执行。使用既有 Python 3.11.16、JAX 0.10.2、MuJoCo/MJX 4.1.0、NumPy 2.4.6 和 ffmpeg。绘图用系统 Python、Pillow 和 STHeiti。D 使用新目录。

```sh
cd experiments/calibration
W="$HOME/Documents/tmp/wm4c"
P="$W/mj/bin/python"
D="$HOME/Documents/tmp/wm6-credit-replay"
mkdir "$D"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JAX_ENABLE_X64=True
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python-exit-code 1 -P room_capture.py -- --spin --stage-grid --credit "$HOME/ws/interactive-gs" "$D/grid"
"$P" -Bu credit/choose.py "$W" "$D"
"$P" -Bu credit/linear.py "$D"
"$P" -Bu credit/held.py "$W" "$D"
"$P" -Bu credit/synthetic.py "$D"
"$P" -Bu credit/report.py "$W" "$D"
python3 -B credit/plot.py "$D"
```
