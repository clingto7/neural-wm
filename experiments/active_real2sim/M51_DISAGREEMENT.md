# M5.1 指令预演与可见分歧（#77）

按 GLOSSARY、ADR 0008 与 M5_STATION，从 #75 的 b9ad60b 开始。固定 [#72](M51_FIT.md) 的 Radar b147031 长推和 2ba927f 短推，notched-1，B/dev/24，同一对象每段从帧 0 复位。沿用 #72 软件环境和四份公开文件，v1/state.json SHA-256 为 8124b6d4ddb582fdad3bfa28b73f522a1e02dc8a85c6a41a3f90bf081964dfae。无随机抽样。仅长推用于历史估计，短推是新增开发观测，v2 已见短推，入口拒绝使用。无任务、留出、私有状态或接触标签。

在 experiments/active_real2sim 用已有 Mac CPU 环境和图形会话执行。工作目录也切到新目录以收集 CGL 警告。

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export M51_77="$D/p1-75/run.fw1l1T/v1/state.json"
export TMPDIR=$(mktemp -d "$D/p1-77/check.XXXXXX")
export PYTHONPATH="$PWD:$PYTHONPATH"
(
  cd "$TMPDIR" || exit 1
  "$P" -B -m unittest -v test_m51_disagreement >graphics.log 2>&1 &&
  "$P" -B -m m51_disagreement "$M51_77" "$D/p1-72/radar.u5G1Kz" "$D/p1-72/short.bFRSWR" >run.log 2>&1
)
~~~

## #80 调用

~~~python
from m51_disagreement import candidate
result, videos = candidate(state["members"], actions, panda,
                           range(4200, 5401, 200), history_m, noise_m=.001)
~~~

actions 为从复位开始逐包排空的 System 0 指令，关节 rad，位置 m，四元数 wxyz。每帧 1 ms，曝光取正的 100 帧倍数。每个成员独立导出并执行相同指令，不读取未来编码器。videos 按 ID 返回帧×高×宽的顶视浮雕高度（m），NaN 表示未知。result 为 JSON 可序列化摘要，pairs 按分数降序，ids 标明视频对。history_m 由调用者按 ID 提供同口径旧段预测 RMS（m），errors(videos, observed) 在全员和观测共同有效的前景并集上计算。无共同证据时拒绝更新。调用方负责版本和时间隔离。

工作假设为水平桌面，160×160 顶视深度相对估计桌面 ±12 mm 内记零，更高至估计物高加 12 mm 记前景，其他深度视为缺测或遮挡。两世界前景并集内共同有效像素帧占比为 coverage，visible 是其计数。共同有效处差值 RMS 除以 B 档深度噪声与两者较大历史残差的平方和开根，减 1 后负值截零，再乘 coverage 除以完整运动秒数。无可见证据时 RMS 为空，分数为零。动作取最大对比分数（1/s），全零时放弃推荐。该保守门槛可能重复计入噪声，未计风险或计算代价。

changes 同时列出不同项。盒形、显示及局部缩放属几何，原点、关节初态和桌面差异归配准，belief 数值与局部摩擦属物性。混合变化不能单独归因。这里没有推断相机外参，也没有把成员频次当作概率。

## 开发检验与失败案例

长短推均到 5400 帧，按 4200 至 5400 每 200 帧取七帧。先输出长推残差与短推预演，再读取短推 public.json 核对指令和初始建场，读取 top.json 计误差。以下单位 mm，数值是图像高度误差。

|成员|历史长推|新短推|
|---|---:|---:|
|w0|27.790|27.589|
|w1|29.095|27.508|
|w2|30.116|27.290|
|w3|28.454|27.608|

六对仅有效桌面摩擦不同，覆盖率 98.59% 至 99.67%。最大差异 w0/w3 为 9.625 mm，低于 28.471 mm 门槛，六对均为零分。该对新误差只差 0.018 mm，历史最小的 w0 未保持第一。新段全员极差 0.317 mm。该例支持谨慎弃选，不能证明选动作收益、真实摩擦恢复或跨对象泛化。相同世界图形测试、完全遮挡及亚噪声合成测试均应弃选。真实几何与配准变化未单独实测。高度门限可能误收低位工具，轮廓错位会放大残差，Mac CGL 缺 ARB_clip_control 限制深度精度。
