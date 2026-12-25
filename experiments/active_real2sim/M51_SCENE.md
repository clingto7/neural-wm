# M5-P1 #67 首帧估计世界

基于 #63 36db97a。在 experiments/active_real2sim 下沿用 M5_STATION.md 的 P、D、M4_PANDA、PYTHONPATH。Python 3.12、NumPy 2.4.6、MuJoCo 4.1.0，Mac 工位渲染需要 CoreGraphics。仅本地开发验收。

~~~sh
R=$(mktemp -d "$D/p1-67/scene.XXXXXX")
export TMPDIR="$R"
"$P" -B -m unittest test_m51_scene test_m51_table test_m32 >"$R/tests.log" 2>&1
"$P" -B m51_scene_check.py "$R/run" >"$R/check.log" 2>&1
cat "$R/tests.log" "$R/check.log"
"$P" -B m51_scene.py replay "$R/run/91/world" "$R/run/91/actions.json" >"$R/replay.json"
~~~

## 接口与坐标

- m51_scene.estimate(observation, panda_path=None, mass=.25) 读取公开 sense 字典，默认使用 M4_PANDA。返回 m32-1 快照，可用 m32.update 更新 belief 后重新导出。mass 为仅限关键字的 kg 先验，默认均匀密度，桌面与工具摩擦均为 0.5，恢复系数均为零。未辨识物性。
- m51_scene.export(saved, panda_path, out) 写新目录，含 world.xml、mesh、snapshot.json 和 manifest.json。用 m4_world.World(out) 加载，reset() 恢复编码器角度、静止物体和空队列。直接编译 XML 时按 manifest 设置 qpos 和 qvel。自由体 estimate 的局部原点是投影面积质心在桌面上的点，局部轴初始平行世界轴。朝向已进入 boxes_m，每行是局部 xyz 下界和上界（m）。reset 的 yaw 是相对首帧绕 +z 的弧度。每个 solid_i 同时用于着色与碰撞。有限支撑面使用 #63 的 support_m，未知边仍保留 bounds_m 的 null。
- m51_scene.replay(path, actions) 接收公开 trajectory 字典列表，逐包执行到末帧，再提交下一包。probe(saved) 从估计轮廓生成 L1 诊断动作（世界 m、wxyz），帧 1800、3600、5400 分别移到负 y 侧、下降、沿 +y 扫过，1 ms/帧。独立进程只加载导出目录和动作，复位两次比较末态及接触计数。工位只接收 capabilities 和 sense。动作在估计世界执行，未做目标世界轨迹误差评测。

## 先验与失败

m5.1 B 档帧 0，实测三组 top 和 encoder 均为 0 s。B 有安装平移误差，C 才注入时钟偏移。拒绝非零起始时间、非对齐顶视旋转或倾斜。假设水平主桌面，深度高于桌面 8 mm 排除噪声，四邻域深度跳变达到 80 mm 断开，忽略不足 12 像素的区域。使用已知 Panda 几何和测得关节角（rad）射线采样，过半样本深度差小于 20 mm 判为机器人。只允许一个剩余连通体，无物体高度上限。取中位高度反投影并竖直挤出，RGB 中位数只用于显示。遮挡、薄片、斜面、悬挑、强透视侧壁和相近深度粘连会导致缺失或偏差。未恢复隐藏结构。Mac ARB_clip_control 不可用，深度精度有限。

初版仅按图像连通，91 报 segmentation: 0 objects，加入深度断层后通过。单测覆盖不支持的外参、错时、空前景、两个相邻深度层、180 mm 高物体和旋转 90° 的双色凹口样例。每例保留 method.log（含失败阶段与原因）、station.log、私有 station.audit，成功另存 result.json。估计和重放均不读取审计。

## 开发实测

m5.1 dev，notched-1，B 档。三个首帧均识别 6253 个机器人像素。接触帧直接读取估计世界 MuJoCo contact。Δxy 是末帧相对复位原点的位移。无训练或盲测，不能据此推断留出预测或任务表现。

| 种子 | 观测 RGB 中位数 | 物体像素 / 盒数 | 高度 mm | 工具 / 桌面接触帧 | Δxy mm |
|---|---|---|---|---|---|
| 24 | 255 180 254 | 659 / 31 | 51.68 | 764 / 5169 | −50.01, 88.97 |
| 91 | 255 254 255 | 413 / 22 | 46.52 | 837 / 5199 | −42.55, 79.55 |
| 42 | 227 255 255 | 613 / 13 | 30.69 | 1025 / 5169 | −21.62, 82.97 |
