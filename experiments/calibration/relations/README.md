# 6C · 用运动证据建立和检验实体候选

2026-12-17。沿用 [6B](../direct/README.md) 的匿名高斯输入、CPU 渲染器和标定协议。比较全局运动槽、空间连通性和随运动证据变化的局部关系。三者最终都输出显式的高斯分组和刚体运动参数。这里只拟合运动学，未接入 MJX、估计碰撞代理或学习物性。

## 复现

使用 6B 的 macOS arm64 环境、Apple clang++ 和 [motion-b-v1](../motion_b/README.md) 的 data。需用新的绝对输出目录。所有比较使用同一份静态重建和动态机位 0。生成、评分和预览均单独运行。预览使用系统 Python、NumPy、Pillow 和 STHeiti。

```sh
P="$HOME/Documents/tmp/wm4c/mj/bin/python"
B="$HOME/Documents/tmp/wm-motion-b2-v1/final/data"
D="$HOME/Documents/tmp/wm6-relations-v1"
C=experiments/calibration/relations
PYTHON="$P" sh "$C/run.sh" "$B" "$D"
python3 -B "$C/preview.py" "$D"
```

复核已有运行可单独执行以下命令，检查输入一致性、冻结分组、输出数值及隔离复算。阈值扫描输出 thresholds.json。

```sh
PYTHONPATH="$PWD/experiments/calibration/direct" WM_SPLAT="$D/splat.dylib" \
    "$P" -B "$C/check.py" "$B" "$D"
```

## 数据和划分

- 世界坐标单位 m，速度 m/s，角速度 rad/s。三机位静态 RGB-D 初始化的高斯，动态 RGB 为 384×216、30 Hz。初态第 0 帧，运动优化使用 1、2、4、8、12 帧。机位 1 的动态画面和同一演示的第 18、24 帧只评分。初始点身份来自生成端的直接射线命中，轨迹均为指定运动，无接触事件标注。
- 开发集包括 motion-b-v1 的 pair、bent、still 及 [cases.py](cases.py)、[support.py](support.py) 生成的 translation、joined、split、slide。joined 为两个相切部分组成的单个移动刚体，split 为相同初态的两个独立物体。transfer 重用 split 的冻结分组，用新视频从零拟合新速度，不评价物理外推。
- 选定阈值和外观校准步骤后，[unseen.py](unseen.py) 生成额外四组。tilted 和 rigid_pair 的高斯与首帧分别逐字节或逐像素一致，两个部分初始沿斜线相切。floor 为另一段贴地滑动。tandem 为间隔开但运动相同的两个物体。fresh.json 固定首轮配置，early 和 relative 是看过这些结果后的追加对照。均为同一个合成房间，未验证真实重建。
- 相同运动无法单独证明实体相同。生成端身份定义用于评估，无法据此证明分组的唯一性。贴地运动由生成端直接指定，不含摩擦或碰撞解算。

## 实验流程

1. 用 [direct/motion.py](../direct/motion.py) 的 smooth 优化每点三维速度。输入只有 multi.npz 和 view0.npz。5 cm 体素、96×54 渲染，近邻仅根据初始位置构建。没有手写前景提取、动作输入或运动网络。
2. [group.py](group.py) 比较四种分组。slots2、slots4 使用固定零速度及两或四个可用运动槽，按最远点初始化和最多 32 次质心迭代进行全局速度聚类。geometry 取局部图连通分量。links 在相邻组之间计算 a = τ²/(τ² + ‖Δv‖²)，对应 a²‖Δv‖² + τ²(1−a)² 的条件极小值。反复合并互为最大且 a > 0.5 的关系并重算组均速。合并前预先收缩速度小于 0.05 的相邻点。四种方案均只输出至少 12 点且组均速模长超过 0.12 的运动组。未分配行保留编号 0。关系是可重算的离散决策，未实现跨演示撤销合并。
3. fresh 另测 6B 的软槽参数，用逐点最大 logit 硬化含未归属在内的标签，再用相同方法拟合位姿。这个对照不经过上述速度聚类和小组筛选，硬化会丢失低置信的运动。全局槽对照不代表所有实体模型。
4. [rigid.py](rigid.py) 固定分组，按每组质心、零初始平移速度和角速度优化恒速刚体变换。Adam 100 步，没有分组时保持静止。目标为与首帧相比的 RGB 变化残差平方和，加位移与角速度正则。所有属性更新均通过渲染梯度，分组过程本身不求导。拟合输出包含 keep、groups、centers、params、dx、frames 和 history。
5. rigid.json 的 links 用 τ=0.35，wide.json 用开发扫描后选定的 0.55。fine.json 固定 rigid 的初始分组，用最近邻将归属映射到 2.5 cm 体素和 192×108 画面拟合，仍在原 5 cm 点和公共分辨率评分，省略无运动组的对照。static.json 和 fresh.json 在分组后用第 0 帧优化颜色、尺度、透明度 60 步，再冻结外观拟合运动，links 用 0.55。early.json 将相同外观校准提前到分组之前。relative.json 延续 early，将阈值改为 0.8 倍的相邻两组最大速率，速率下限 0.12。这些是工作假设。
6. [diagnose.py](diagnose.py) 单独读取 translation 的参考运动，仅用于测量目标函数偏差并生成同渲染器对照。其结果不进入任何主实验。check.py 在只有匿名高斯和单机位视频的临时目录里重算 tilted 的五种拟合。

## 指标

- iou 是预测与标注的最佳一对一匹配 IoU 之和除以两侧较大的组数。多报和漏报均计零。matched 矩阵行为预测、列为参考，0 表示未归属或背景。fp 为编入运动组的背景点数，miss 为未分配的物体点数。
- initial、cm、future 是真实物体点的三维位置 RMSE，依次为静止预测、五帧拟合、两帧恒速外推。total 在 cm 的平方误差分子中加入背景误动，分母仍为物体点数乘帧数。warp 是第 12 帧参考实体内部所有点对距离相对初态的 RMS 变化。均以 cm 计。
- train 与 other 分别为机位 0 和机位 1 的 RGB 变化平方残差相对静止预测的降幅，负值表示变差。外观优化方案在两个视角使用同一套机位 0 首帧优化的高斯。still 仅检查无运动组、无位移。
