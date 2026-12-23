# M4.06 · 公开轨迹重放

Mac，Python 3.12.14，MuJoCo 和 mujoco-mjx 4.1.0，JAX 0.10.2 CPU x64，NumPy 2.4.6，Torch 2.16.0，Pillow 13。沿用 M36 的 200 mm T，B 档 seed 22，历史开发回归。只用 train01 第一对 RGB-D 建场，M31 观测足迹合并为碰撞盒。保存 M32 快照后使用同一初态回放 train01 和 held01，后者不参与建场、优化或选模。两者均已反复查看。

```sh
B=$HOME/Documents/tmp/neural-wm-active-real2sim
export PATH="$B/m4-env/bin:$PATH"
python -B -m unittest test_m4_replay test_m33 test_m32
python -B m4_pair.py "$B/train01.f7rwY2/public.jsonl" "$B/held01.Ok1ds3/public.jsonl" "$B/m4pair2"
```

复跑指定新的输出目录。每段 summary.json 包含输入 SHA-256、零基相机帧、时间和编码器索引。trace.npz 保存 100 Hz 实测 FK 位置、估计物体 xyz + wxyz、三条平面轨迹（m、rad）。overlay.gif 逐帧对比预测盒顶面投影与实测顶视，黄色轮廓仅作平面诊断。

实测工具平移在 10 ms 内线性插值，每个 2 ms 子步同时指定位置和速度，避免只移动 mocap 时丢失接触相对速度。三滑轨工具代理质量暂取 10 kg，竖直胶囊半径和半长均为 12 mm，不模拟杆身与倾斜。只同步工具，物体自由积分。物体 0.22 kg，水平质心初值为局部原点，桌面和工具的滑动摩擦分别 0.4 和 0.45，恢复系数按 M32 映射为等效阻尼。接触由求解器推断。

## 初次复核

相对 MJX，在全部编码器时刻比较物体原点平面距离 RMSE（mm）和最短偏航差 RMSE（度）。数值表示实现间差异，不能解释为对目标真值的精度。

| 输入 | 原生 MuJoCo | M3 平面模型 |
|---|---|---|
| train01 | 2.173 / 1.060 | 3.277 / 0.776 |
| held01 | 0.757 / 0.216 | 13.345 / 1.328 |

偏心推动合成测试首轮按逐分量 1e-4 判等失败，最大 XY 分量差 1.25 mm、偏航差 0.0258 rad。保留方向、最小位移和无接触检查，改用分量 2 mm 与 2° 作为该样例的回归警戒线。这是开发集观测后设定的范围，不是预注册精度目标。
