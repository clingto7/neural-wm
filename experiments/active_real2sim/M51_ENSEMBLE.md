# M5.1 多初值世界与历史回放（#75）

沿用 ADR 0008、GLOSSARY 和 M5_STATION 的开发边界。初始基线 16a3f80，合入 de97f42 后使用 #85 的 m51_attributes.export_snapshot 保留局部摩擦、碰撞缩放及融合显示。输入固定为 [#72 的两份记录](M51_FIT.md)（四项 SHA-256 已逐项核对），notched-1，B/dev/24，Radar b147031 长推及 2ba927f 短推，同一对象各从帧 0 复位。无随机抽样。只读 public.json 和 top.json。短推在 v1 冻结后用于开发预测，随后加入 v2 拟合，此后不能作为留出。未使用任务、私有状态或接触标签。

在 experiments/active_real2sim 使用已有 P、D、M4_PANDA 和 PYTHONPATH，Mac CPU 原生 MuJoCo + Torch，版本同 #72。每次使用新目录。

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
R=$(mktemp -d "$D/p1-75/run.XXXXXX")
"$P" -B m51_ensemble.py "$D/p1-72/radar.u5G1Kz" "$D/p1-72/short.bFRSWR" "$R" > "$R/run.log" 2>&1
M51_RUN="$R/check" "$P" -B -m unittest -v test_m51_ensemble > "$R/test.log" 2>&1
~~~

## #76、#77、#82 接口

- initialize(saved, starts) 从同一 M32 快照建立稳定 ID。advance(state, observation, score) 返回新版本。observation 为唯一视频摘要，score(snapshot) 必须仅用截至本轮的数据，按复位顺序返回各段损失。入口按顺序读取，每次落盘并重载。通用回调需调用方保证数据隔离，检查长度、重复摘要和历史重算一致性不能认证来源。
- 用 state["members"].items() 遍历 ID 与可执行快照。reset(state) 返回择优快照的独立副本，可传第二参数指定 ID。export(state, panda, out) 在新目录写 state.json、best/ 和各 ID 子目录，均可用 m4_world.World 加载，执行一步并复位验证。以 history 长度和 ID 定位版本。audit 包含每个分支的原值和试探损失，prediction 是上一赢家的新段误差，forgetting 是新旧赢家在旧段的平均误差差值，正值表示遗忘。
- 每帧 1 ms，编码器 rad，位置与深度 m，姿态 xyz+wxyz。完整 31 盒重放，按 #72 的 12 mm 点间距和可见区域归一化 RGB-D MSE，在 4200 至 5400 帧每 200 帧取样，先帧均再段均。仅改变无量纲有效桌面摩擦，初值按 ID 顺序为 0.8、0.5、0.35、0.2。每轮各试 ±0.025，严格改善才更新，否则回退。按联合损失排序，同分按 ID，剔除重复值和距最优超过 0.002 的分支。容差为工程假设，集合频次无概率含义。

## 开发结果

两版各保留四个 ID，均选 w2（0.325），长推 0.00460975，冻结预测短推 0.00722323，优于 w1（0.5）的 0.00746491。v2 中 w0、w1、w2 回退，赢家历史遗忘 0，未进一步改善。实际未触发剔除，专项测试用更窄的相对筛选范围覆盖剔除行为。

失败例为 w3 从 0.225 更新到 0.25，联合误差从 0.00619843 降至 0.00617900，短推却从 0.00734859 升至 0.00739252。固定几何与局部搜索可能吸收遮挡及编码器插值误差。这里比较的是已执行运动条件下的预测，无法证明恢复真实摩擦、主动探索收益或跨对象泛化。
