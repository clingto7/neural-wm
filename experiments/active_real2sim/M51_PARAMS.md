# M5-P1 #66 公开合成估计世界参数更新

基线 0e86906。按 M5_STATION.md 设置 D、P、M4_PANDA、PYTHONPATH，在本目录执行。实测 Python 3.12、NumPy 2.4.6、MuJoCo 和 mujoco-mjx 4.1.0、JAX 0.10.2。

~~~sh
R=$(mktemp -d "$D/m51-66.XXXXXX")
export TMPDIR="$R"
"$P" -B -m unittest test_m51_params test_m32 test_m4_world test_m5_geometry test_m5_station
"$P" -B m51_params.py --panda "$M4_PANDA" --out "$R/world"
cat "$R/world/snapshot.json"
~~~

公开开发自检，固定单盒局部范围 [-.05,-.08,0] 至 [.05,.08,.04] m，原点为零。无随机采样，种子不适用。无训练或留出数据，无工位私有输入。example() 在帧 0 从 m31-rgbd-2 生成 m32-1 快照并提交一次手定提案。导出 m4-world-1，重新加载后通过 System 0 保持初始 L0 关节角（rad）至帧 100，每帧 1 ms。独立 M32 重放模型步长 2 ms，仅用于转换检查。

实测质量 0.2 → 0.25 kg（范围 [0.1,0.4]），局部质心 [0,0,.02] → [.002,-.003,.018] m，Ixy 从 0 到 1e-5 kg m²。桌面滑动摩擦 .55 → .4，工具等效恢复系数 0 → .5。桌面与工具 pair_solref 分别为 [-2500,-100] 和 [-2500,-21.5453762]。其余七项固定。

## 接口与限制

- initialize(world, mass=..., opened=..., values=..., bounds=..., sources=..., identifiability=...) 接受 M31 估计盒。values 中的质量优先用于均匀密度初始化。belief 保存值、闭区间与开放集合，parameters 逐项保存初值、初始和当前来源、单位、映射和可辨识性标签（默认 untested）。update(saved, changes, source=...) 返回独立快照，之后质量变化不会重算固定惯量。
- 质量为正，质心检查轴对齐包围盒。质心处对称惯量按物体系 xx、yy、zz、xy、xz、yz 输入，检查正定和主惯量三角不等式。未证明存在满足全部几何约束的密度分布。测试中 Ixy=.001 kg m² 导致非正定，Izz=.001 kg m² 违反三角不等式。越界、修改固定项、未知项（如独立 stiffness）或非法组合抛 ValueError，调用方保留原快照重试。
- table/tool 分别对应桌面和工具（Panda 中为 tip），每个盒接触对使用相同伙伴参数。非负无量纲摩擦写入两个切向分量。等效恢复系数 e ∈ [0,1] 映射到直接格式 [-2500,-100ζ]（s⁻²、s⁻¹），ζ = -ln(e)/hypot(π,ln(e))，e=0 时 ζ=1。未开放空间变化、滚动和扭转摩擦。
- compile_model(saved) 通过 M32 XML 重新编译，求解器生成主惯量和惯性轴四元数。入口通过 mjx.put_model 核对质量、质心、主惯量、四元数、摩擦和 solref（相对容差 1e-6）。转换在主机侧完成，不支持穿过编译求导。未运行 MJX 动力学或 Warp，未检验实际反弹、物性可辨识性或预测改善。
