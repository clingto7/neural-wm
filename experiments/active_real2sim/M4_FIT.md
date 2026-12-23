# M4.07 · MJX 与 Gaussian 视觉反传

以 M4_REPLAY 同一开发对象、两条公开轨迹、首帧重建和初值进行单推辨识。沿用其 100 Hz 实测工具路径、2 ms 积分和每段 16 个零基相机帧（0、4、9、13、17、21、26、30、34、38、43、47、51、55、60、64）。实际索引、时间、输入哈希和冻结文件摘要在 result.json。桌面和工具的摩擦按接触对写入，水平质心改变时同步更新自由关节的逆质量尺度。固定主惯量、质量、几何及颜色。

JAX 前向微分得到 xyz 和 wxyz 对四个物性量的雅可比。将 3 mm 体素化的双视角高斯按归一化四元数刚体变换，CUDA gsplat 渲染顶视。PyTorch 计算轮廓、625 倍深度均方误差与前景 RGB 的总损失对姿态的梯度，再收缩两组导数。估计世界可见性遮挡仍用 M3 规则。未使用参考位姿或接触标签。

## 复现

radar 工作区的 code/experiments/active_real2sim，版本 9aecf8a。CPU JAX 0.10.2 x64、MuJoCo/MJX 4.1.0、Torch 2.6.0 CUDA 12.4、gsplat 1.5.3、4090。使用独立扩展缓存。检查 GPU 和磁盘后执行。

~~~sh
b=$HOME/ws/neural-wm-runs/active-real2sim
r=$(mktemp -d "$b/m4fit.XXXXXX")
cache=$(mktemp -d "$b/m4cuda.XXXXXX")
export CUDA_HOME=/usr MAX_JOBS=2 TORCH_EXTENSIONS_DIR=$cache TMPDIR=$cache CUDA_CACHE_PATH=$cache
export CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=8.9 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 0-5 ~/ws/.venvs/mesh/bin/python -Bu m4_fit.py "$b/train01.eJqFga/public.jsonl" "$b/held01.S4djij/public.jsonl" "$r/out"
~~~

## 梯度与局限

Mac 的 test_m4_sensitivity 在短偏心接触段以中心差分校验四项，另检查自由旋转变换。长轨迹接触切换时局部导数未能稳定预测改进方向。360d8ce 的 m4fit.nicg05 连续五次负梯度提案均变差，保留初值。9aecf8a 的 m4fit.gKahOb 在拒绝后检查相反方向，再缩小步长。初始负梯度方向（按 2 mm 与 0.04 缩放）的自动微分方向导数为 −0.1466，尺度 0.0001、0.01、0.1、1 的中心差分分别为 +0.0045、+0.0029、−0.1422、+0.0671。该差异可能涉及接触和栅格离散变化，尚未分解。

第二次运行按训练损失从 10 次提案中选第 7 步，冻结后独立重放。总计 16.83 秒，不含首次 CUDA 扩展编译。目标函数初值到冻结值如下。

| 后端 | train01 | held01 |
|---|---|---|
| MJX | 0.46119 → 0.43349 | 0.52122 → 0.50073 |
| MuJoCo | 0.50507 → 0.43922 | 0.51570 → 0.51147 |

数据已用于开发回归。该样例不能证明梯度普遍可靠、参数恢复正确或新对象策略收益。
