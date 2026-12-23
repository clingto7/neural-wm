# M4.08 独立估计世界

沿用 M4_REPLAY 的 M32 快照和工具路径重放设置。下面的命令从公开重建结果及既知 Panda 设备生成估计世界，独立运行后记录同干预配对数据。工作目录为实验目录，D 是临时输出目录。渲染需要可用的 MuJoCo OpenGL 上下文。

~~~sh
B=$HOME/Documents/tmp/neural-wm-active-real2sim
export PATH="$B/m4-env/bin:$PATH"
export M4_PANDA="$HOME/ws/asid/env/robot/inverse_kinematics/franka/panda.xml"
D=$(mktemp -d "$B/m4world.XXXXXX")
python -B -m unittest test_m4_world test_m22_sensors test_m23_trajectory test_m4_tasks test_m4_suite
python -B m4_world.py "$B/m4pair2/snapshot.json" "$M4_PANDA" "$D/world"
python -B m4_world_check.py "$D/world" "$D/check"
~~~

完整复制 world 目录即可在同版运行环境加载。world.xml 使用相对 mesh 路径，可独立由 MuJoCo 加载。manifest.json 保存初始关节与刚体状态、时间步、输入和导出资产摘要，snapshot.json 保留物性认识、视觉重建足迹和碰撞盒。仅加载可信来源的包，私有评估端应单独绑定清单摘要。几何使用观测重建的局部盒，不导入参考世界的物体、配重、标记、求解状态或私有评价。视觉先按估计盒原生渲染，橙色是开发外观先验。Gaussian 混合渲染见后续视觉训练任务。

开发接口为 m4_world.World(path)，model 和 data 供方法自由推演。reset(xy_yaw=None, joints=None) 可设定平面初始位姿和七关节角，默认复位到导出状态。encoders() 返回秒和 rad。execute(request, settle=False) 接受 L0/L1 trajectory，使用同一时序控制器与工作空间检查。估计推演不触发私有工位的违规或评分逻辑。observe() 按 M22 理想观测格式返回当前编码器和 10 Hz 相机帧，按需渲染，调用 close() 释放渲染器。工具位置从 data.site("tcp").xpos 读取，data.qpos[7:] 是估计刚体 xyz 和 wxyz。为不同候选动作重置状态时需确保动力学初速假设一致。

## 2026-12-24 开发验证

Mac，Python 3.12.14，MuJoCo 和 mujoco-mjx 4.1.0，JAX 0.10.2 CPU x64。使用 train01 公开首帧重建的开发物体及 0.22 kg 初始假设，未用留出干预拟合。沿用 M32 的质心、完整惯量和分接触对摩擦、等效阻尼映射。完整机器人为 1 ms implicitfast，工具由机器人驱动，桌面高度使用重建基准。轨迹在 x=19 mm、z=29 mm 从 y=−160 mm 推到 −52 mm 后抬杆返回。记录从 0 到 6.4 s 共 641 个编码器与刚体样本，10 Hz 顶视和腕部各 65 帧 RGB-D，分辨率 160×160。复位重跑时两次轨迹逐项一致，估计原点终态 (−26.97 mm, 81.93 mm)，偏航 0.20924 rad。

以完整仿真实际执行的 100 Hz 工具位置重放 M4.06 的 2 ms 三滑轨代理。全程平面位置和偏航 RMSE 分别为 MJX 对完整机器人 2.781 mm、0.941°，原生 MuJoCo 代理对完整机器人 2.854 mm、0.884°，两代理之间 0.136 mm、0.064°。差异同时包含时间步、驱动方式、离散采样和工具代理等因素，不能归为单一误差来源。此处比较同一引擎族内的转换，未覆盖正式跨引擎迁移或真机。Mac OpenGL 后端有深度精度警告，本轮只核对输出尺寸、有限性和时序。
