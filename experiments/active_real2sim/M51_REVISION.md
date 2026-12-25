# M5.1 局部材料修订（#82，父 #62）

依据 GLOSSARY、ADR 0008 和 M5_STATION，仅做仿真开发。基线 1c59214。输入为 [#72](M51_FIT.md) 列出 SHA-256 的两组 public.json、top.json，按长推 b147031、短推 2ba927f 排序。同一 notched-1，B/dev/24，各自从帧 0 复位，无算法随机数。短推参与选模，不能再算留出。无任务、独立评分、私有状态或接触标签。

沿用 [#75](M51_ENSEMBLE.md) 首轮多初值择优和完整 31 盒原生 MuJoCo 编码器重放。每帧 1 ms，关节 rad，位置和深度 m，姿态 xyz + wxyz。取顶视曝光 4200、4400、4600、4800、5000、5200、5400，12 mm 点间距，逐帧计算 #72 可见区域归一化 RGB-D MSE（无量纲）。这衡量给定已执行运动的预测，不能外推到指令预演。

工作假设为长推连续三个采样点 MSE 超过 0.002 才值得尝试分区。固定估计局部坐标系，以盒中心 x 正负分区，正侧共用一个额外桌面摩擦系数，试原值的 0.5 和 1.5 倍。通过 #70 的 table_mu 改变实际接触对，保持显示、惯量、碰撞几何和另一侧摩擦不变。每增加一个自由度按段均 MSE 收取 0.00001。先在历史段选择成本后最优的挑战者，短推仅验证该选择，两段均须严格优于旧版，否则回退。阈值与成本是工程假设，待跨对象验证。

## 复现

在 experiments/active_real2sim 沿用 #72 的 P、D、M4_PANDA、PYTHONPATH 与 Mac CPU 环境。无需 JAX。输出路径必须全新。

~~~sh
R=$(mktemp -d "$D/p1-82/revision.XXXXXX")
export TMPDIR="$R" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -B m51_revision.py "$D/p1-72/radar.u5G1Kz" "$D/p1-72/short.bFRSWR" "$R/accept" >"$R/accept.log" 2>&1
REVISION_RESULT="$R/accept" REVISION_OUT="$R/check" "$P" -B -m unittest -v test_m51_revision >"$R/test.log" 2>&1
~~~

plan.json 在读取短推前落盘并重载，保存 #75 首轮状态、视频摘要、父版本、提案快照、逐帧历史误差、触发与选择规则。两候选成本相同，历史同分优先 low。result.json 记录新增视频摘要、逐帧误差、两段均值与决策。未入选者的短推仅作诊断。uniform、low、high、selected 可用 m4_world.World 独立加载。测试另以缺失短推检查冻结顺序。入口检查动作、同一估计及重复视频，输入来源仍需按 #72 摘要核对。

## 开发结果与失败案例

w2 的 4200 至 5000 五个采样点连续超限。下表均为未加成本的 MSE。

|版本|正侧摩擦|长推|短推|
|---|---:|---:|---:|
|uniform|0.325|0.00460975|0.00722323|
|low|0.1625|0.00499210|0.00745758|
|high|0.4875|0.00518385|0.00737778|

low 历史优于 high，锁定后在短推上次序反转。二者均劣于 uniform，拒绝 low 并回退到 w2。验证了结构替换与拒绝路径，真实数据没有出现净收益。固定分区可能不适用，残差还混合遮挡、几何和运动插值误差，不能据此辨识真实材料或声称主动探索收益。
