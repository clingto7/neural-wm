# #65 留出干预开发替身

M5.1 / m5.1-dry-2，基线 0e86906，Python 3.12、MuJoCo 4.1.0、NumPy 2.4.6。沿用 M5_STATION.md 的 P、D、M4_PANDA、PYTHONPATH，从 experiments/active_real2sim 运行。工位渲染需要本机图形上下文。切到新目录以收纳 MuJoCo 日志。

~~~sh
set -e
R=$(mktemp -d "$D/m51-65.XXXXXX")
export PYTHONPATH="$PWD:$PYTHONPATH" TMPDIR="$R"
ln -s "$PWD/m5_station.py" "$R/m5_station.py"
cd "$R"
H=$("$P" -B -m m51_heldout seal "$R/suite")
echo "$H"
for n in a b; do
  "$P" -B -m m51_heldout replay "$R/suite" "$H" "$M4_PANDA" "$R/$n"
done
diff -r a b
"$P" -B -m unittest test_m51_heldout test_m5_geometry test_m5_station
~~~

封存 SHA-256 为 9bbb40d11cf25c2f2f015fd1ea1802009cb6be4db3a34a6a3ee46d1fcd42bf48。只接受与本版本重新生成的固定内容逐字节相同的清单，另核对评测端保存的摘要。摘要覆盖清单，未覆盖环境和 Panda 资产。

## 配对与分母

00–07 为 notched-1 dev 24，08–15 为公开替身 unseen 91（几何种子 2⁶⁴ + 91）。对象身份由生成器与几何种子组成，内容摘要取居中条带 boxes 按行及高度的小端 float64 字节。任一身份或摘要重合即拒绝。check_split 对扫描网格接受稳定身份及原始文件 SHA-256，改名不能绕过摘要，重新导出依赖稳定身份。本次未加载扫描资产。

每例从 0 帧复位，每帧 1 ms。世界系 L1 目标单位 m，姿态 wxyz 为 (0,1,0,0)。基准初态 xy 与偏航为零，第 1500 帧到 (0,-0.16,0.032)，2800 帧到 (0,0.005,0.032)。同分布仅指沿用公开校验动作前两段的固定基准。下表给出两次重放可核对的直接接触帧数。

| 层 | 相对基准的变化 | dev | 替身 |
|---|---|---:|---:|
| iid | 无 | 431 | 459 |
| direction | 末点 x 改为 0.045 | 391 | 400 |
| speed | 末帧改为 3300 | 614 | 686 |
| region | 两点 x 都改为 0.025 | 411 | 435 |
| initial | 初态 (-0.01,0.012,0.4 rad) | 351 | 382 |
| continuous | 不复位续到 3800 帧 (0.035,0.10,0.032) | 1169 | 1281 |
| miss | 高度 0.15 | 0 | 0 |
| rejection | 第二段仅 1 ms，Servo 拒绝，保留至 1500 帧 | 0 | 0 |

总计 16，接触 12、无接触 2、失败 2。失败优先计数。direct_frames 只认 MuJoCo tip 与 object 距离 ≤ 0 的直接接触，不从轨迹推断。truth 是 100 Hz 私有物体 xyz（m）与四元数。分层按指令意图定义，未验证接触点分布或预测收益。

## 实际隔离边界

整个输出树仅供评测端。离线导出时 preview 只含第 0 帧 B 档 Sensors 七关节测量（rad）与预定指令，未来端点是计划。motion 仅用于事后诊断，含从第 10 帧起每 10 帧的同一传感器关节测量和时间戳换算帧号。每次重置测量种子分别为 24、91。未向预演提供 RGB-D。private.json 保留全记录，不计算评分。

这里验证输入字段分离，未启动方法进程或提供同账户文件隔离。不得把路径、文件名、清单、命令行、日志或目录交给方法。正式测试仅可在外部可信加载器核验冻结后另行执行，通过隔离进程管道逐例传入对应阶段的 JSON 内容，禁止回传结果给探索端。此入口无正式种子、资产或正式执行模式。两对象均已公开，不能用作正式盲测。
