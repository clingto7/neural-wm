# M4.03 · 目标世界计时

保留原有 M2/M3 同步模式作历史回归。在实验目录运行以下命令，PANDA 指向已有 Franka 资产，AUDIT 指向未使用的私有路径。输入、输出使用 Unix 管道，按行传输，客户端每次读取完整回复再执行下一步。部署期间保持输入流打开，EOF 表示断连。输入队列上限为 1 MiB。

~~~sh
python3 -B -m unittest test_m4_clock test_m24_life test_m24_audit test_incident test_m23_trajectory test_station test_m22_sensors
python3 -B m24_life_demo.py example | python3 -B m24_life_demo.py serve --realtime --panda "$PANDA" --audit "$AUDIT" --budget-s 1 --seed 22
~~~

探索按物理步计费。轨迹末端继续执行稳定等待并采样，稳定后在请求之间停止推进，重复读取同一时间的观测不会产生额外噪声样本。探索成本读取 end_exploration 的 time_s。exploration_wall 是从启动到阶段切换后的实际耗时，含工位准备开销。

部署接受后按单调时钟推进。等待请求、接收半行或输出背压期间都执行关节保持，沿用原安全边界、传感器和事故判定。保持时仅公开最新观测。无新请求也会耗尽预算。原轨迹仍为整段执行与稳定等待，不能中途改轨。私有日志的 hold 是无新指令时的控制记录，clock 对齐每次部署的物理秒和墙钟秒，clock_session 记录整体耗时。不可向方法暴露这些日志。

这是软实时实现。渲染、IK 预检查、日志或序列化可能造成滞后，服务端追赶到当前时间后才处理下一行。报告末端 drift_s 和 peak_lag_s，正式评测前应在选定机器上单独校验负载及允许偏差。不能由终点时间接近推断每个物理步都满足硬实时期限。

在示例第一轮 deploy 后等待 160 ms，再 sense 并继续轨迹。第二轮 deploy 后保持静默 750 ms，预算改为 0.6 s。Mac 本机 Panda、B 档、seed 22、1 ms 物理步的开发检查中，新增 sense 读到顶视帧 1（100 ms）和编码器 165 ms，第一次主动停止在 395 ms，第二次无新指令超时在 600 ms。实际时序随负载变化，渲染器提示深度精度受限。本检查只验时钟，不作视觉精度或策略表现证据。
