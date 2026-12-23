# M4.05 · macOS 隔离开发区

受信任的 Mac 代理持有工位 JSONL、私有审计和记录文件。M2.5 的临时操作员只能使用 view、run、move、reveal、publish 五个动态工具。run 将标准输入设为公开传感器或任务说明，代码可修改持久工作区。move 仅允许 trajectory，工位继续检查权限、限位和时间。reveal 复制普通文件 world 至独立快照并提交摘要，后续只修改工作副本。publish 校验 package、冻结、在不同初态和目标上启动两次独立部署。工具不给出分数或私有状态。

开发 Python 与部署 Python 均以独立进程、最小环境、-IBS 启动，先应用 macOS 拒绝优先的 sandbox_init 配置，仅读标准库、读写本次工作区。标准库运行时由维护者提供，不能混入私有数据。禁止请求私有工位、评分及其文件路径，只有独立可信预检接触两个真实路径。预检要求私有路径可从维护者进程读取，在隔离进程打开必须出现权限错误，同时核验工作区读写、网络绑定和向父进程发信号的限制。失败即停止，无降级。M2.5 的 Linux 容器检查与此模式分开。这里没有验证任意第三方依赖、GPU 训练或独立 PID 命名空间。

每次 run 最多 16 KiB 代码，墙钟 12 s，保留 stdout、stderr 各前 16 KiB。隔离子进程 CPU 10 s、每个普通文件 8 MiB，无内存或目录总量硬配额。策略包限 128 项共 16 MiB，仅 Python 标准库。部署受工位 16 s 限制，早期受控检查为 2 s。整场默认 600 s，操作员最多 20 次工具调用。sandbox_init 为平台特定接口，须在目标机器逐次预检。

## 开发检查

实验目录运行，P 为 Python，D 为空目录，EVAL 为历史私有审计的绝对路径，PANDA 为已有机械臂资产。输出目录须在受信任位置，不能与运行区共享。日志含原始数据只留给维护者。固定 B 档、seed 24、200 mm T、Pose 两例、1 ms 控制步、S.I. 单位。首个受控版本按初始编码器执行 50 步，稳定后提交估计副本。故意写入一次语法错误，由受控客户端修复并部署关节保持策略。帧号按每条有时间戳的观测复核。

~~~sh
"$P" -B -m unittest test_m4_workspace test_m25 test_m4_package test_m4_clock test_m4_tasks
digest=$("$P" -B m4_workspace_demo.py "$D/run" --evaluation "$EVAL" --panda "$PANDA")
"$P" -B m4_eval.py "$D/run/audit" "$digest"
~~~

开发回归保留 snapshot、policy.zip、trace 和 audit。两例首次部署均未达到成功条件。此检查只涵盖受控客户端。

## 独立操作员验收

仅在获准独立操作后使用全新输出目录并追加 --operator。临时 Codex app-server 启动后核验模型、ephemeral 和 isolatedDynamicTools，拒绝未预期工具。操作员不接收当前对话、私有路径、评测、种子或参考答案。维护者在其退出后核对 trace 与私有工位日志、版本、资源、失败、估计快照和两次策略绑定。若未运行、未自主修改程序、未完成部署或隔离检查失败，则不能据此认定独立验收通过。
