# M4.16 视觉学生与纠偏标注

沿用 M4_TEACHER 的世界与状态专家。区域任务的数值目标只在估计世界内生成，沿用姿态专家的中心和零朝向偏好。状态专家读取估计物体平面位姿和目标，额外使用局部前向剩余不足 55 mm 就停止的规则。该规则避免正推专家在无法反向时继续推。训练使用原生几何渲染与按回合变化的颜色增益。学生只获得顶视颜色与标定、重建盒范围和教师标签。沿用 M4_RGB 的橙色、青色、初态直立和区域宽度先验。

seed 610。BC 保存 96 条初始状态的视觉特征和三个动作分量。DAgger 另采集 24 次 BC 执行，重复访问当前估计世界的真实运动状态，训练期离线查询专家标注。聚合 24 个新初态和 24 个动作后状态。学生为五近邻分类及动作回归，停止标签多数时停止，否则求未停止标签中的动作均值。BC 执行一次主推，含停止标签的 DAgger 可以重观测并再推一次，只有反馈帧早于 8 s 才继续。实际执行受工位 16 s 时限约束。两者执行上限有差异，不能据此独立归因训练算法。

训练记录 trace.json 的 estimated_pose 和 goal 字段只供监督和审计。部署包只含公开客户端解码、视觉编码、推杆动作生成、学生程序、重建盒及视觉标签表。标签表每行为两个归一化图像特征、是否停止、三个动作分量。24 个动作后状态中 22 个停止，2 个要求纠偏。第 99 行（零起算）物体原点到目标还差约 117 mm 前向距离，学生选择继续推。第 143 行专家仍要求纠偏，但学生判停。视觉特征丢弃偏航且裁剪至有限范围，可能使不同场景的纠偏标签难以区分。

## 复现

使用 M4_WORLD 的 Mac 环境和导出目录 D，M4_PANDA 指向设备 XML。先冻结学生包，再独立部署到 B 档开发 T。固定 n、seed 和训练动作采样，不读取测试目标或评分进行训练。保持原位为基线。正式数据未使用。Mac OpenGL 后端有深度精度警告，学生使用 RGB。

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest test_m4_distill test_m4_teacher test_m4_package
python -B m4_distill.py "$D/world" "$D/teacher/expert.npz" "$D/dagger"
for method in bc dagger; do
  python -B m4_rgb_deploy.py "$D/dagger/eval-$method" --actor "$D/dagger/$method" --panda "$M4_PANDA" --cases 3 --seed 731
  python -B m4_rgb_deploy.py "$D/dagger/paired73-$method" --actor "$D/dagger/$method" --panda "$M4_PANDA" --cases 4 --seed 73
done
python -B m4_rgb_deploy.py "$D/dagger/idle" --panda "$M4_PANDA" --cases 3 --seed 731
python -B m4_rgb_deploy.py "$D/dagger/paired73-idle" --panda "$M4_PANDA" --cases 4 --seed 73
~~~

## 2026-12-24 开发结果

按 95% 覆盖率判定。seed 731 的三个初态和目标均未过阈值。未改动冻结包，再补测默认 seed 73 的四组，BC 和 DAgger 都仅首例达标。各次均正常停止。第二组为补充检查，不能作为预注册样本。

| 方法 | 731 三次覆盖率 | 73 四次覆盖率 | 均值 | 成功数 |
|---|---|---|---:|---:|
| 保持 | .665 / .592 / .602 | .710 / .586 / .649 / .566 | .6241 | 0/7 |
| BC | .937 / .873 / .892 | .989 / .920 / .935 / .882 | .9184 | 1/7 |
| DAgger | .937 / .880 / .892 | .990 / .897 / .935 / .881 | .9160 | 1/7 |

冻结摘要 BC fdc116548ea2f781ea11e72b6bbf01eba1f0f9e1f8b6a570d728186acb0f7f2a，DAgger e4d8dc860e9db8c089c24a96940f3d5e56f2a5aed546007a8ce220d263c034cd。首轮开发对照支持学生能改善覆盖程度，未见 DAgger 成功率提升，绝大部分部署仍未达标。预备版程序两个学生都允许两次操作，未部署。实测前按是否存在停止标签区分上述操作上限并重新生成包。
