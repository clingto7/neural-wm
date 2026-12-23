# M4 独立操作员设计奖励

在 macOS 上准备 M4_TEACHER.md 中的双盒估计世界与配对训练集。D 含 world 和 teacher 两个目录。EVAL 指向既有私有审计文件，只作为沙箱拒读测试。OUT 须不存在。显式启用 operator 会调用已登录的 Codex。

~~~sh
python -B -m unittest test_m4_reward test_m4_workspace test_m4_teacher test_m4_package
python -B m4_workspace_demo.py "$OUT" --panda "$PANDA" --evaluation "$EVAL" \
  --operator --reward "$D" --timeout 400
python -B m4_eval.py "$OUT/audit" "$PRINTED_SHA256"
~~~

开发限定为 Pose、B、seed 24、两个初态和目标、每次 16 s。复用先前公开观测重建的估计，不再与工位探索交互。冻结估计，揭示任务样例，操作员仅可调用 reveal、train、publish。训练至多六次，至少两版成功拟合后由操作员选版。奖励源码和修订理由、训练失败、反馈、拟合耗时、选择理由、包绑定、每次决策耗时、操作员起止时间见 trace。各版参数保存在 weights-N.json。模型输出有随机性，保留原始 trace 和 policy.zip 以供复核。费用和推理 token 未计量。

训练只用 seed 142 的 train.jsonl。64 个动作各有两次不同扰动物性和初态下的仿真。首次末态相对初态的位移与前 32 个相对目标交叉配对。隔离子进程只接收这些位移、动作和目标，用操作员的 Python 奖励生成 2048 个标量。宿主拟合每动作一个终止 Q 线性头。后 32 个相对目标用于反馈，取各目标贪心动作在第二次仿真中的位移，近似假设位移不随平移初态改变。该开发回放供反复选版使用，不能当独立评测或工位成功率。原专家奖励、测试集和私有评分均不传入训练。

固定部分包括离线数据、拟合方法、回放指标、顶视 RGB 配准、L1 单推和封装。操作员决定奖励、修改方向和最终选择。部署分别启动全新隔离解释器，用首次顶视图的颜色和上沿估计目标及直立对象，按学习结果选一次动作，分两段执行。协议允许闭环，但此方法执行中没有视觉纠偏。颜色、近直立姿态、可见的上沿、前推动作范围都属于方法先验。工位评分由独立进程事后计算。
