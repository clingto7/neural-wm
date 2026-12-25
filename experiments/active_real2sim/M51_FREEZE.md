# M5-P1 #83 探索成果封存

依据 ADR 0008，在 end_exploration 前封存并提交 freeze.json 的 SHA-256。任务信息不回写。基线 research/m5-p1 9f8f234，格式 m51-freeze-1，Python 3.12.14、NumPy 2.4.6、MuJoCo 4.1.0。沿用 M5_STATION.md 环境，在 experiments/active_real2sim 运行，工位需要 CoreGraphics。

~~~sh
R=$(mktemp -d "$D/p1-83/freeze.XXXXXX")
export TMPDIR="$R"
"$P" -B -m unittest test_m51_freeze test_m51_scene test_m51_table test_m32 >"$R/tests.log" 2>&1
"$P" -B m51_freeze_check.py "$R/run" >"$R/check.log" 2>&1
cat "$R/tests.log" "$R/check.log" "$R/run/sha256"
~~~

## #85–87 调用约定

~~~python
from m51_freeze import freeze, load
from m51_scene import estimate

# obs 为 sense 原始回包。history 按调用顺序保存所有公开请求与原始回包。
history = [{"request": {"op": "sense"}, "reply": obs}]
saved = [estimate(obs, mass=m) for m in (.25, .4)]
notes = dict(prior="uniform density", evidence="top RGB-D + encoder, frame 0",
             uncertainty="two mass hypotheses", validation="unfitted",
             limitations="extrusion", revision="9f8f234")
sha = freeze("new-bundle", saved, history, notes)
bundle = load("new-bundle", sha)
for i in range(len(bundle)):
    world = bundle.world(i, budget_s=60.)
    # world.saved, model, data, system0.submit/tick, reset, observe, close
    bundle.export_cousin(f"new-world-{i}", i)
    world.close()
~~~

- snapshots 是非空有序 #67 m32-1 快照列表，可分别更新 belief、几何。索引从 0 开始，默认 0。共享 bundle.history 和 bundle.notes，逐成员证据可按索引存入 notes。自定义生成脚本用 programs=[path, ...] 随包归档，文件名须唯一。调用者负责如实提供来源和完整历史，限 capabilities、sense、trajectory。
- 每次 world() 返回全新 m4_world.World。复位回第 0 帧，数字近亲按成员复制为可直接加载的新目录，不做额外扰动。频数没有概率含义。包内 source 保存生成及运行源码，0/panda.xml 配合其 mesh 可作为 estimate 的 panda_path。运行需已有 Python 依赖。离线验收仅传 TMPDIR，进程从包内源码启动，不读取 station.audit 或私有资产。
- 可信端独立保留 sha，加载时检查格式、MuJoCo 精确版本和全文件清单。测试覆盖错误摘要、损坏成员清单、XML、源码、多余文件、空输入和带 goal 的观测。仅加载可信、校验后保持只读的目录。摘要不能认证来源，不能防止校验后并发改写。失败目录请弃用。

## 本地开发结果

m5.1 dev B，notched-1，种子 91，无训练或盲测。原始第 0 帧建场，L0 第一关节减 0.03 rad 至第 180 帧，回执和后续 sense 仅归档。估计世界从静止独立执行 #67 L1 扫动，端点帧 1800、3600、5400，1 ms/帧。仅使用首帧和指令。接触按估计世界 MuJoCo contact 直接计帧。每个导出副本复位重跑两次，末态 qpos 与原成员完全相同。

|质量 kg|工具接触帧|桌面接触帧|Δx, Δy mm|
|---|---|---|---|
|0.25|837|5199|−42.548, 79.550|
|0.40|864|5211|−42.662, 78.561|

19 项测试通过。本次摘要 e15f46c450a510d338a2b91fb597b5191a42293bed0e7ac0e86bef7b1f7253ad，原始回包和源码变化会改变摘要。两组均采用均匀密度、桌面与工具摩擦 0.5、恢复系数 0。单体挤出无法恢复遮挡和隐藏结构，Mac 缺 ARB_clip_control，深度精度受限。未检验物性可辨识性、目标世界预测误差或任务效果。
