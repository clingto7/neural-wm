# M5-P1 #70 同一估计世界的属性对照

从 research/m5-p1 的 9f8f234 开始。沿用 M5_STATION.md 环境，Mac、Python 3.12、MuJoCo 4.1.0、NumPy 2.4.6。在 experiments/active_real2sim 执行。图形采集需要 CoreGraphics，沙箱中曾报 invalid CoreGraphics connection，需在可用图形会话用新目录重跑。

~~~sh
set -e
export R=$(mktemp -d "$D/p1-70/check.XXXXXX")
export TMPDIR="$R"
mkdir "$R/public"
"$P" -B -m unittest test_m51_attributes test_m51_scene test_m51_params test_m51_table test_m32 >"$R/tests.log" 2>&1
"$P" -B -c 'import m51_scene_check as s, os; s.check(s.Path(os.environ["R"])/"public",24)' >"$R/public.log" 2>&1
"$P" -B m51_attributes.py "$R/public/24" "$R/run" >"$R/run.log" 2>&1
cat "$R/run.log"
"$P" -B m51_scene.py replay "$R/run/material" "$R/public/24/actions.json" >"$R/replay.json"
~~~

工位 m5.1 B，notched-1，dev 24，公开开发样例。方法只取 capabilities、帧 0 sense，经 #67 得到 31 盒估计及动作。对照程序只读 world/snapshot.json 与 actions.json。固定 L1 端点 1800、3600、5400 帧，1 ms/帧，位置 m，四元数 wxyz。每组从相同基线独立导出，复位两遍要求末态和接触计数相同。接触帧由估计世界 MuJoCo 接触记录直接计数。位移差为各自 0 到 5400 帧物体原点三维位移向量之差的范数，包含下落。每项要求大于 1 µm 且两类接触均出现，桌面组另要求支撑接触帧数变化。仅是实现检查。

## 后端支持与变更

调用 m51_attributes.export(base, panda, out, **changes)，可同时指定下列关键字。base 用 m51_scene.estimate 的原始快照或带 #66 参数元数据的同结构输入。局部字典键为 boxes_m 从零开始的整数序号，JSON 读回需转 int。未指定项沿用基线。每版保存 snapshot.json、world.xml、mesh 和带摘要及初态的 manifest.json。run/results.json 记录各组提案、末态、位移和接触。用 m4_world.World 加载完整目录，直接将快照送入旧导出器会丢失局部覆盖。

| 输入 | 本入口 MuJoCo CPU / System 0 | MJX | Bullet |
|---|---|---|---|
| x_m | 绝对世界 x，m，更新物体初态 | 未接入 | 未接入 |
| top_m | 绝对桌高，m，固定物体初态 | 未接入 | 未接入 |
| y_scale | 正倍数，仅改变所选盒局部 y 碰撞尺寸，保留原视觉盒和惯量 | 未接入 | 未接入 |
| masses_kg | 原盒各自均匀质量，按平行轴定理合成质量、质心与完整惯量，经 m51_params.update 校验 | 未接入 | 未接入 |
| table_mu | 仅覆盖指定盒与桌面的两个滑动摩擦分量，无量纲，范围 [1e-5,10] 且受原开放项和范围限制 | 未接入 | 未接入 |

无后端自动切换。未知关键字、越界盒号、非法值、冻结物性和初始穿透超过 1 µm 均拒绝。失败时丢弃暂存目录，原始输入不变。回退可直接重放原目录或不传变更重新导出。禁止覆盖已有目录或以带 attributes 的版本继续叠加。

## 实测

| 单项变更 | 工具接触帧数 | 桌面接触帧数 | 位移差 mm |
|---|---:|---:|---:|
| baseline | 764 | 5169 | 0 |
| registration，x 增加 10 mm | 863 | 5161 | 76.919 |
| table，桌面降低 5 mm | 758 | 5131 | 5.099 |
| collision，跨局部 x=0 且最靠负 y 的盒沿 y 增长 40 mm，中心不动 | 812 | 5181 | 4.778 |
| composite，中心 x>0 的盒密度乘 4，重新归一至总质量 0.25 kg | 833 | 5155 | 83.859 |
| material，同一右侧分区桌面摩擦从 0.5 降至 0.08 | 802 | 5218 | 2.244 |

局部碰撞允许代理盒重叠，不据此重算质量。无跨 x=0 盒的轮廓不适用本诊断动作。合成质量分布若给出相同总质量、质心与惯量，在相同几何和接触下刚体运动无法区分。未接触区的摩擦无法由该次重放辨识。初始间隙同时受桌高与物体高度影响，首次碰触时刻也可能由配准或碰撞边界变化解释。单次扫动不能分离全部组合。没有使用目标轨迹、私有真值或留出集，不主张物性恢复、预测改善或真机收益。
