# M4 任务揭示与配对评测

开发工位使用已有 200 mm T、Panda、B 档误差、顶视及腕部 RGB-D 和关节编码器。协议版本 m4.1，长度 m、时间 s、偏航 rad。探索期间传感器不含任务标记。方法保存冻结的探索产物，用其 SHA-256 小写十六进制摘要作为 end_exploration 的 snapshot_sha256。实际文件由方法留存，验收方另行校验。探索掉桌或耗尽预算先进入 snapshot_pending，仍需提交摘要。安全事故终止。揭示回包给出任务类型、成功条件、目标生成规则和示意样例，禁止此时读取正式观测。

deploy 沿用 M2 的六个绑定字段，其中 policy 是策略包摘要。首次部署绑定版本后才显示当前目标。每次部署通过 sense 重新读取观测，末态由 end_attempt 或工位事件记录。依次进行所有实例的首次部署，保持全部绑定字段一致。随后才允许 deploy 增加零起算的 retry 实例编号，允许更换绑定，每实例最多 K 次含首次。每次外部复位更换初态，重试保留目标。方法只收到传感器与协议状态。独立评测端在方法退出后用私有末态求水平投影 IoU 或覆盖率。未尝试的实例计入分母且列入 missing_first，返工只影响 Success@K。

## 开发复现

从实验目录运行。P 指 Python，PANDA 指公开 Panda XML，D 指已分配的空输出目录。替换 pose 为 region 可测试另一任务。示例用摘要占位和零动作检查协议。它不验证策略包身份或实时调度，正式部署另用独立加载器和实时时钟。不要给方法传入私有审计、种子或服务端命令。

~~~sh
"$P" -B -m unittest test_m4_tasks test_m24_life test_m24_audit
"$P" -B test_m4_tasks.py | "$P" -B m24_life_demo.py serve --m4 --task pose --profile B --seed 24 --budget-s 8 --cases 2 --k 2 --audit "$D/audit" --panda "$PANDA" > "$D/public"
digest=$(shasum -a 256 "$D/audit" | cut -d' ' -f1)
"$P" -B m4_eval.py "$D/audit" "$digest"
~~~

开发记录使用 MuJoCo 4.1.0、Python 3.12.14、NumPy 2.4.6。在每次复位的第 0 帧读取图像后停止。Pose 两例 IoU 0.093720、0.054251，Region 两例覆盖率 0.719578、0.487857，均未达标。Mac 渲染器报告 ARB_clip_control 不可用导致深度精度受限，本次不评估深度重建。所有这些实例仅作开发回归。
