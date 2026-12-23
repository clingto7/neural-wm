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

## 多对象开发和私有配对

维护端先在仅自己可读、方法进程不可访问的目录生成一份清单，然后为每个任务类型、对象和方法启动一个全新会话。输入同一清单及预登记的 SHA-256。清单锁定生成器版本、对象参数、每对象初态与目标的生成种子、相机误差条件、每阶段时长、尝试次数、目标个数和阈值。记录代码版本、NumPy 版本和机器人资产摘要。方法只读 JSONL 回复，不能继承服务器参数、私有文件描述符或访问服务器进程。权限隔离由启动器另行验证。

~~~sh
umask 077
sha=$("$P" -B m4_suite.py "$D/fixture" --cases 2 --k 2 --budget-s 16)
for i in 0 1 2 3; do
  "$P" -B test_m4_tasks.py | "$P" -B m24_life_demo.py serve --m4 --task pose \
    --suite "$D/fixture" --digest "$sha" --entry "$i" --panda "$PANDA" \
    --audit "$D/audit$i" > "$D/public$i"
  "$P" -B m4_eval.py "$D/audit$i" "$(shasum -a 256 "$D/audit$i" | cut -d' ' -f1)"
done
cmp "$D/public0" "$D/public2"
~~~

开发条目依次为 T、L、同外观 T 更换隐藏配重与桌面摩擦、偏心几何变化。T 与物性变体共享初态、目标与传感器噪声。开发实测零动作时二者公开回复逐字节相同。部署重置按实例和尝试编号重置测量噪声序列，保留相机安装偏差。Pose 标记根据实际几何变换，测试逐盒比较标记位置、旋转、尺寸与目标姿态下的实体，并核对满分。

默认未见对象数量为零，不能据此报告未见泛化。正式实验先冻结方法和划分方案，再由独立维护者指定 --unseen N 生成私有实例，索引从 4 起。使用同一份私有清单，不要重生成后跨方法比较。当前未见对象仅涵盖同一双盒族内的新尺寸、偏心、摩擦与配重组合。不得声称验证了任意类别、拓扑或真实物体验证。正式 K、样本量、阈值及资源配置待实验预登记。开发样例和所有公开测试固定种子均不作为未见结果。

## 小规模正式测试的封存协议

固定 m4-suite-1、B 档、两件全新同族双盒（条目 4 和 5）、每对象每任务三组初态和目标，两个任务共十二个配对实例，K=2。每次探索和每次部署各最多 16 s。主报首次，另报两次机会内是否达标，未启动的实例计失败并单列。Pose IoU ≥ 0.8，Region 覆盖 ≥ 0.95，且须正常停止。第二次使用独立初态、相同目标，不能视为初态完全相同的重试。开发组、公开种子与 pilot.iXnDB5 均不参加。本规模仅用于检查完整系统，无法支持总体优越性的统计判断。

维护端先审阅方法版本与固定选型依据，在干净提交上运行以下命令。PRIMARY 与 BASELINE 为已登记的具体方法标识，不得由正式结果调整。清单所在目录由维护者独占，方法只接收工位接口，不能使用启动脚本作为隔离机制。保留回执摘要和对应版本，另存于评测目录之外。生成器使用新的 128 位随机种子，先写方案再生成私有清单，拒绝复用既有目录。复核校验提交、资产、NumPy、方法顺序和全部原始种子派生数据。清单锁定不能代替对实际运行程序、策略摘要、训练成本和审计的事后复核。

~~~sh
tag=$(python -B m4_lock.py "$PRIVATE" "$PANDA" "$PRIMARY" "$BASELINE")
sha=$(python -B m4_lock.py "$PRIVATE" "$PANDA" "$PRIMARY" "$BASELINE" --verify "$tag")
python -B -m unittest test_m4_lock test_m4_suite test_m4_tasks
~~~
