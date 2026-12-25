# M5.1 随机安全基线（#78，父 #62）

基于 research/m5-p1 的 9f8f234，遵循 GLOSSARY、ADR 0008 与 M5_STATION.md。
固定 Panda 与工具。方法只用公开观测、设备资产和自己的估计世界。验收器持有工位种子与审计路径。
本例为仿真开发验证，不能用于论文盲测或真机安全认证。

## 使用

- `plan(world, obs, seed, deadline, light_contact=False)` 在当前编码器七轴角度上独立均匀采样 ±0.25 rad，最多 12 次，返回首个通过的 500 帧 L0 包或 None。无方向、接触点或推法先验。None 时不提交。
- `safe(world, obs, packet, deadline, light_contact=True)` 可直接检查下游生成的完整 L0 或 L1 多路点包。调用者提供与观测同步的独立 m51_scene 估计 World，物体初态取该世界的 reset 状态，机器人从当前编码器重置。会修改此预演副本。deadline 为调用方给定的绝对末帧，1 帧 1 ms。内部减去当前帧后交给同版 System 0 验证 IK、关节限位、速度、插值工作空间和包长。通过后用公开 client.call(**packet) 提交原包。适用于探索队列已排空、观测未过期时。
- 逐帧检查估计桌面以上 TCP 净高（默认 0.028 m，最低 0.024 m）、物体全部旋转碰撞盒距桌边至少 0.02 m、物体平移速度 ≤0.15 m/s 以及数值稳定性。默认仅容许桌与物体接触。显式轻接触另允许 tip 与物体接触，接触时 TCP 速度 ≤0.08 m/s，接触力模长之和 ≤10 N。允许接触不保证采到接触。阈值是工作假设，物性误差、未建模碰撞与包结束后的滑移仍待验证。

## 本地复现

在 experiments/active_real2sim 下使用 M5_STATION.md 的 P、D、M4_PANDA、PYTHONPATH（Python 3.12、MuJoCo 4.1.0）。新目录保留每次重建、result.json、私有工位审计与日志。

~~~sh
R=$(mktemp -d "$D/p1-78/run.XXXXXX")
export TMPDIR="$R"
"$P" -B -m unittest test_m51_safety >"$R/tests.log" 2>&1
"$P" -B m51_safety_check.py "$R/verified" >"$R/verified.log" 2>&1
mkdir "$R/regression"
ln -s "$PWD"/*.py "$R/regression/"
(cd "$R/regression" && D="$R" "$P" -B -m unittest discover -p 'test_m5*.py') >"$R/reg.log" 2>&1
~~~

实测 m5.1、B 档、dev、notched-1、工位种子 24、方法种子 78。两次独立首帧重建均从 0 到 500 帧，回执 ok、replaced=0，七轴目标完全一致（首轴 −0.1736062782491504 rad）。预算 499 帧时 actions 为空，仍在第 0 帧。该入口只验收默认观察模式，Mac 的 ARB_clip_control 缺失限制深度精度。

专项测试另用合成 RGB-D 折角物体，无数据划分。两点 L1（600、1400 帧）在默认模式拒绝，轻接触模式通过，末帧由估计世界直接记录 tip 接触，平移超过 1 mm。缩短到 120、280 帧仍能提交给估计 System 0，但风险检查拒绝。另测桌边余量不足、不可达位姿、越限和净高要求过严。测试夹具中的运动仅用于验证过滤器。
