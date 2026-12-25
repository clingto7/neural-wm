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

## 独立开发编程实测

B 档 dev 42、91，版本 4f23a15。新上下文 GPT-6.2 Astra medium 在单独的公开工作目录，先仅获 42 的公开包，后收到两次公开输入、初末观测、指令和预测偏差。无任务揭示、未来测量或评分。上下文按指令隔离，未证明模型宿主对目录之外的读取在操作系统层不可达。提交的程序由本机原生沙箱逐次隔离执行。保留生成源码供离线复查，以下命令只重放已生成的程序，不重新调用模型。

~~~sh
R=$(mktemp -d "$D/m51-probe.XXXXXX")
export TMPDIR="$R"
for version in 1 2; do
    for seed in 42 91; do
        case_dir="$R/v$version-$seed"
        "$P" -B m51_agent.py "$case_dir" pack "$seed"
        "$P" -B m51_agent.py "$case_dir" run "m51_examples/probe_v$version.py"
        if [ "$version" = 2 ]; then
            "$P" -B -m m51_examples.check_probe "$case_dir/trial"
        fi
    done
done
~~~

首版预测相机随 TCP 抬升 20 mm 的深度响应，0 到 1000 帧。两例腕部深度预测偏差为 −0.651、−0.466 mm。开发 Agent 根据反馈区分指令与实际运动，改为从腕部深度提取高于支撑面的可见区域，以横向视差预测其图像质心和高度。第二版对两个对象使用同一份源码，均从独立复位开始，0 至 1200 帧，选择沿世界 x 正向移动 35 mm。以相同算法独立测量末帧，质心误差 0.725、0.545 px，高度中位数变化 +0.006、−0.003 mm。第二次测量只用于评分，其动作输出未执行。两版累计每对象 2.2 s。此处是可见区域自洽性，非几何真值精度。两对象参与修订，未验证盲测泛化或接触辨识。
