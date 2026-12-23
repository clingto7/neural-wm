# M4.04 · 独立策略包

开发程序将固定的策略目录传给 m4_package.freeze，保留返回的 SHA-256。目录须只含普通文件或子目录，所有成员（包括初始配置、模型、世界和辅助模块）一起绑定。每次部署由受信任的控制端从保存的摘要验证归档私有副本，在新临时目录启动独立 Python 进程。禁止从待测包自行取得预期摘要。包内可读写的是本次运行副本，下一次部署重新展开原版本。

入口 policy.py 与清单 policy.json 的最小例子见 m4_example。dependencies 为发行包名到精确版本的映射，在冻结和加载时核验。permissions 为允许的控制层数组，feedback 取 closed_loop 或 online_estimation。根目录可选 weights 和 world 文件分别提供权重与估计世界摘要。Agent 须在 agent 中绑定 model、prompt、context、tools 四个非空字符串，提示词和初始上下文可指向包内文件。只声明已有资源，加载器不安装依赖。Python 运行环境由调用者另行记录。

受信任的客户端完成探索后调用 deploy(client, archive, sha256, task)，task 为公开揭示回复，retry 可指定返工实例。每次调用启动新进程。每行输入是 JSON 对象，task 固定，observation 初始为 sense 回复，随后是上个动作的公开回复。策略每行只输出一个 JSON 请求，允许 sense、trajectory 和 end_attempt。RGB-D 及编码器以采集时间秒标记，沿用相机内外参和 FK。轨迹按 L0 七关节弧度或 L1 世界坐标米给出路径点和步数，Panda 每步 1 ms，仍由工位检查限位与合法性。工位计入推理延迟。策略输出上限每行 1 MiB，默认墙钟看门狗 30 s 适用于策略进程通信，工位响应由外层管理。超时、权限错误或进程异常时请求中止，不重发动作。

该入口用于受信任的开发回归。子进程环境仅传临时 HOME、TMPDIR 和最小 PATH，进程分离无法阻止同用户文件或网络访问。未经独立运行隔离检查不得执行不受信任代码。工位核对声明的部署绑定，独立验收端还须核对加载器、实际摘要和工具权限。

## 复现

在实验目录执行，D 为已有空目录，PANDA 为公开机器人 XML。仅将演示程序随附的关节保持策略用于本机回归。审计只由维护者事后读取。

~~~sh
"$P" -B -m unittest test_m4_package test_m4_clock test_m4_tasks
digest=$("$P" -B m4_package_demo.py "$D/run" --panda "$PANDA")
"$P" -B m4_eval.py "$D/run/audit" "$digest"
~~~

开发演示使用 Panda、200 mm T、B 档 seed 24、Pose 两例、每例 2 s。每次读取实时编码器，保持 50 步并等稳定后停止。以私有记录中各次实际时戳和帧号为准。预期核对相同策略摘要、首次部署无遗漏和失败留痕，不用保持策略评价操作能力。
