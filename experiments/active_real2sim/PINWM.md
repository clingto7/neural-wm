# M4.20 · PIN-WM Push-T 辨识复核（#41）

验证范围是原生环境下的视觉物性辨识与冻结重放。按 [PIN-WM](https://arxiv.org/abs/2504.16693) 的[公开实现](https://github.com/XuAdventurer/PIN-WM/tree/99d3fde5d233aeffabfa287f94831cf7c7afee64)提供的可微模拟器、2DGS 和渲染损失执行。使用已知网格、初态、相机和工具控制规律。与 M4 未知对象、无复位探索、视觉策略部署分开报告。共同工位适配见 #43，数字近亲和策略训练见 #42。

## 版本与计算边界

- 本机独立仓库 `~/ws/pin-wm-repro`，上游基准 99d3fde，复现分支 repro/push-t。radar 上的 `~/ws/pin-wm-runs/round2-run` 的 fit 和 evaluate 日志记录 0949819f36710b539348e26627c6dee9089fab0d。当前 4145d18 仅追加检查器。用本机该仓库的 git diff 99d3fde..0949819 可核对本地补实现，包括无窗口采集、可配置路径、配对训练、参数封存与留出动作回放。论文完整训练与部署结果不在本记录中。
- 服务器现存 `~/ws/pin-wm-runs/full/2dgs/logs/2026-12-20_09-37-00/point_cloud/iteration_30000/point_cloud.ply` 的 SHA-256 为 `f81bac82b5599871236ec88abc32e20872bf28fc9e9dbde2e2fb37d7d3a96fbe`。历史进程的精确依赖版本与加载文件绑定未重新确认。本轮仅在 Mac 复算 JSON 归档，未重训、重渲染或重新生成盲测。记录的 RGB 摘要来自 fit，未以像素重算。
- 对象为 cube_t。PyBullet 参考轨迹与可微模拟均采用 240 Hz，图像 800×800、24 Hz。坐标单位 m，位姿为 xyz + xyzw，最后时间为 −1/24 s 的背景图不计入动态序列。推杆从 (0.05, 0.05, 0.05) 出发，以目标与当前位置的 XY 差乘 5 控制水平速度，每帧推进 10 步。
- 初值种子 0、1、2。每次 64 次更新，每次使用帧 0–11 的 RGB。single 只用 A (−0.006, 0.04)，repeat 交替 A 与其独立重复采集（前 12 帧像素摘要相同），paired 交替 A 与 B (0.05, −0.025)。优化器沿用复现脚本的分组与学习率。冻结后打分 left (−0.011, 0.062)、diagonal (0.006, 0.016)、down (0.05, −0.015)、oblique (0.042, −0.034) 的帧 0–31。未用留出位姿优化参数。
- 保留平面、物体、工具三组原始和激活参数。质量下界 0.1 kg，对角惯量下界 0.001 kg·m²，摩擦与恢复系数经 sigmoid，接触对按双方系数乘积计算。脚本不使用单参数真值固定诊断。跨引擎迁移前仍需检验惯量可实现性和接触响应。

## 本机离线复核

在本实验目录执行。输入为评测者私有，含参考轨迹，禁止传给被测 Agent。每个种子和动作分别计算 32 帧位置 RMSE、最短旋转角平均误差和末帧位置误差，再对每组 12 条轨迹等权平均。输出 JSON 包含所有材料、接触对、逐帧误差、训练损失和文件摘要。用原始轨迹和冻结状态可进一步复查残差。

~~~sh
q="$HOME/Documents/tmp/neural-wm-active-real2sim/pin41"
python3 -B -m unittest test_pinwm_eval
python3 -B pinwm_eval.py "$q/round2-run" 535ef76e34b22f31812b491d5f963f2c4e1af9f7daa66d75c1168ad761dead3b > "$q/audit.json"
~~~

2026-12-24 核对 81 个输入文件。对相对路径到 SHA-256 的排序 JSON 映射取 SHA-256 为 `33e475ea7a281db08da268fbca2d8811f75cd6396a44aa28b19b989e037f1d77`。本次归档摘要为事后固定，仅用于复核一致性，不能独立证明历史封存时间。

| 组 | 位置 RMSE (mm) | 角度 MAE (°) | 末帧位置 (mm) |
|---|---:|---:|---:|
| single | 10.3012 | 5.2603 | 12.3754 |
| repeat | 10.5891 | 5.4942 | 12.7010 |
| paired | 9.4419 | 5.0727 | 11.3876 |

种子 2 的 paired 位置 RMSE 达 14.4330 mm，差于 repeat 的 11.9305 mm。三个种子和同一已知物体不足以证明策略收益或稳定优势。该组后续按开发回归使用。

## 新运行

使用已审版本和独立 CUDA 环境，在 PIN-WM 复现仓库根执行。P 指项目环境 Python，D 为获准的新空运行目录，PIN_MODEL 为固定 2DGS 模型目录（包含 point_cloud）。记录 Git 版本、环境清单、硬件与实际权重摘要。若缺权重，先用 collect_2dgs_data 和 train_2dgs 生成新版本并单独标记。避免混用其他运行目录或遗留预测。

~~~sh
set -eu
: "${P:?}" "${D:?}" "${PIN_MODEL:?}"
export PIN_MODEL PYTHONDONTWRITEBYTECODE=1
git rev-parse HEAD
mkdir "$D/paired"
"$P" -m scripts.collect_video_data --data-path "$D/train" --frames 32 --no-vis
"$P" -m scripts.paired_push fit "$D/paired"
sha256sum "$D/paired/sealed.json"
~~~

先将摘要独立留存，再由评测者执行下列命令。R 为神经世界模型实验目录，SEAL 为上一步留存的摘要。

~~~sh
"$P" -m scripts.paired_push evaluate "$D/paired"
"$P" -B "$R/pinwm_eval.py" "$D/paired" "$SEAL" > "$D/audit.json"
~~~
