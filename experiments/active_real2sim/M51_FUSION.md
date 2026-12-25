# M5-P1 #68 主动视角与首帧世界

按 ADR 0008 做仿真开发诊断。基线 9f8f2349，m5.1 B 档 dev，Python 3.12、MuJoCo 4.1.0、NumPy 2.4.6、Shapely 2.1.2。实验目录沿用 M5_STATION.md 的 P、D、M4_PANDA、PYTHONPATH、M5_MESH（LIBERO f78abd6 akita_black_bowl.obj，0.7 倍，SHA-256 026d7a302a831a595cf011580ff8fbe6f4c0234c478af96d6f42344822bc18a5）。采集和工位回归需要 CoreGraphics。

~~~sh
R=$(mktemp -d "$D/p1-68/fuse.XXXXXX")
export TMPDIR="$R"
"$P" -B m51_fusion_check.py collect "$R" >"$R/collect.log" 2>&1
"$P" -B m51_fusion_check.py score "$R" >"$R/score.log" 2>&1
cat "$R/score.log"
E=$PWD
ln -s "$E/m5_station.py" "$R/m5_station.py"
ln -s "$E/m51_scene.py" "$R/m51_scene.py"
(cd "$R" && PYTHONPATH="$E:$PYTHONPATH" "$P" -B -m unittest test_m51_fusion test_m51_scene test_m51_views test_m51_table test_m5_geometry test_m5_station) >"$R/tests.log" 2>&1
~~~

两例均 seed 24。公开 TargetClient 复位后按 #64 扫腕，L0 首关节相对初测加 0.018i rad，端点 100i+10 帧，i=1…12。1 ms/帧。notched、scan 子目录下 observations.json 保存指令、回执、曝光与编码器，station.audit 仅评测端持有。实测各计费 1.210 s，工具接触 0 帧。0…1200 每 100 帧配对，均用 0…800，900…1200 因桌面有效像素不足跳过。Mac 缺 ARB_clip_control，深度精度有限。

## 表示与回退

fuse(rows) 接收 #64 单回合公开快照，要求 B 档同步复位。每次将配对的顶视和最近编码器作为独立单帧输入 #67，以投影质心平移和轮廓 IoU 粗细搜索绕 z 旋转，低于 0.75 跳过。frozen/fusion.json 记录逐帧 initial_T_current、拒绝原因和首帧局部 probes_m（z,y,x 排列，末维 xyz 米）。假设水平刚体、无翻滚。对称轮廓可能有多解。平移旋转由合成凹口测试验证，实际扫腕未推动物体。

在首帧包围框外扩约 6 mm，3 mm 网格取首帧高度的 35%、70%、100%。光轴深度 ±4 mm 记表面，前方自由，后方、无效或视野外未知。top_labels 为 1、−1、0，腕部 hits/free 分开累计，两者全零表示腕部未知。覆盖为至少一次非未知的探针数，冲突也计覆盖。三层均至少两次自由且无命中才删列，显示另加入任一层至少两次命中的列。侧面、机器人和桌面误命中可能带来假阳性。更新时重新栅格化也会改变边界。高度不变，未知区沿用首帧挤出假设。碰撞改变后按均匀密度和原质量 0.25 kg 重算惯量。

single 与 multi 是可独立加载的 m4_world.World 目录，snapshot.json 中 display_m 与 boxes_m 是局部 xyz 下上界，XML 显示盒零质量无碰撞，透明碰撞盒使用显式接触对。保留首帧版本，以下示例仅回退碰撞。两项均 False 即完整回退。评分不反馈给方法。

~~~sh
"$P" -B - "$R/scan/frozen" <<'PY'
import json, os, sys
from pathlib import Path
import m51_fusion as f
from m4_world import World
p = Path(sys.argv[1])
saved = f.select(json.loads((p/"fusion.json").read_text()), display=True, collision=False)
f.export(saved, os.environ["M4_PANDA"], p/"mixed")
World(p/"mixed").reset()
PY
~~~

## 冻结后配对评分

以 #67 首帧 probe 固定 L1 指令，1800、3600、5400 帧靠近、下降、沿 +y 扫过，见 actions.json。评测端按同种子重建 Fixture 探索复位，三者分别用 Servo 执行到首次工具与物体直接 MuJoCo 接触（dist ≤ 0），未接触记 null。偏差为估计减目标。几何为世界 xy 投影边界离散 Hausdorff 距离 mm，IoU 为正投影面积交并比，均对真实显示轮廓。扫描件接触参考为工位 12 条带代理。逐项原值见 scores.json。

|对象|输入|覆盖|显示 mm / IoU|碰撞 mm / IoU|高度偏差 mm|首次帧 / 偏差 ms|
|---|---|---|---|---|---|---|
|notched-1 目标 4196|单帧|5335/8100|7.89 / .8914|7.89 / .8914|+.034|4197 / +1|
|同上|多视角|5741/8100|5.98 / .8905|6.12 / .9054|+.034|4189 / −7|
|碗 目标 4056|单帧|3562/5547|19.37 / .8760|19.37 / .8760|−26.33|4100 / +44|
|同上|多视角|4109/5547|29.97 / .9087|20.33 / .8637|−26.33|4100 / +44|

两例覆盖增加。凹件碰撞 IoU 提高但接触提前，碗显示 IoU 提高但最差边界距离增大，碰撞 IoU 下降。碗内壁和高度未恢复。无法将收益单独归因于相机运动，尚无同预算静止腕多帧对照、盲测或下游结论。
