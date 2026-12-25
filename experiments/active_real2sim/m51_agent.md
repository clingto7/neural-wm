# #79 本地探索验收

在 experiments/active_real2sim 使用既有 P、D、M4_PANDA、PYTHONPATH。macOS 原生 sandbox 及图形会话必需。沿用 M5_STATION、ADR 0008 的任务隐藏和决策暂停，限制为一次探索指令包。测试默认跳过图形，以下命令启用。每次用全新目录。

    R=$(mktemp -d "$D/p1-79/check.XXXXXX")
    export TMPDIR="$R"
    M51_CHECK="$R/test" "$P" -B -m unittest discover -p 'test_m51_agent.py' >"$R/test.log" 2>&1
    "$P" -B -m unittest discover -p 'test_m51_dev.py' >"$R/dev.log" 2>&1
    "$P" -B m51_agent.py "$R/handoff" pack 42 >"$R/pack.log" 2>&1

只复制 handoff/public 中四个文件给隔离的新上下文，说明见 m51_input.md。确保它不能访问父目录、仓库、终端历史和评测信息。由协调者收回纯文本源码放入 $R/probe.py，保留各版离线输出。只能在可信实验目录启动代理入口，不加载回传模块或执行回传目录里的工具。

    "$P" -B m51_agent.py "$R/handoff" run "$R/probe.py" >"$R/run.log" 2>&1

重启同配置工位，逐字段核验公开复位包。trial 仅创建一次。M4 probe 验证私有文件、网络和父进程不可访问。空目录子进程只收 input.json，源码和输出见 program.py、execution.json，预演和动作见 plan.json。协调端核验假设和预演质量，格式检查无法证明预演真实有效。控制代理只转发 trajectory。检查 reply.json、actual.json 或 failure.json，异常中断另查 station.log 和 station.audit。仅回传成功的 actual.json 给开发上下文做预测对照。外部上下文隔离和作者身份由协调者保证，原生沙箱仅覆盖提交程序。墙钟含启动和序列化，不含外部 Agent 思考时间。

工程样本为 M5.1 B、MuJoCo 4.1.0、dev、notched-1，测试种子 24、91，独立包 42。均为公开开发样本。8 s 预算，1 ms/帧。基于 b147031 的测试程序在帧 0 请求第 1 关节增加 0.015 rad，帧 300 实测增量分别约 0.01251、0.01458 rad。检查两次复位一致、不同场景图像不同和运动反馈。失败样例为试图发送 end_exploration，代理拒绝并保存失败。测试未验证物体接触、探索收益或独立 Agent 编程。
