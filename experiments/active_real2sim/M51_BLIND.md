# #65 开发替身隔离验收

沿用 M51_HELDOUT.md 的 m5.1-dry-2、Panda、Python 3.12、MuJoCo 4.1.0 和环境变量。在 experiments/active_real2sim 运行，要求本机 macOS 沙箱与渲染上下文。

~~~sh
set -e
R=$(mktemp -d "$D/m51-blind.XXXXXX")
echo "$R"
export PYTHONPATH="$PWD:$PYTHONPATH" TMPDIR="$R"
cd "$R"
"$P" -B -m m51_heldout seal suite
H=$("$P" -B -m m51_blind freeze suite predictor.py)
echo "$H"
"$P" -B -m m51_blind run suite predictor.py "$H" "$M4_PANDA" run
"$P" -B -c 'import json; a=json.load(open("run/private.json"));print(a["probes"],[[r["samples"] for r in a[s]] for s in ("preview","motion")])'
"$P" -B -m unittest test_m51_blind test_m51_heldout
~~~

冻结摘要 a2b2d54236ea081453097448dfd8d253b5826271add9dd9af2b4b3474ee5360f 绑定 blind-dry-1、完整清单和固定零位移预测器源码。评测端独立保留摘要。执行前重建并比对开发清单，验证源码和摘要，直接使用已核验的内存字节。更换代码、清单或摘要即拒绝。绑定范围不含环境和机器人资产。

## 管道与验证

沿用公开 dev 24 和 unseen 91 的配对重放，仅 unseen 91 作盲测替身。全部预演完成后才执行轨迹。初始值取 B 档 Sensors 第 0 帧七关节测量（rad），固定复位共用一次读数，逐例与实际复位核对。预演只传初值与 L1 指令，事后只传初值与 100 Hz 编码器序列（帧号按 1 ms，角度 rad）。每例每阶段经 m4_sandbox.execute 的 stdin 传一份 JSON，输出由评测端收取，不回传。物体真值始终私有。

- 16 个独立预测进程分别检查空工作区、环境与输入字段，写入标记以检测跨调用复用。每次都要求读取父目录 suite、future、score 得到 PermissionError。suite 含公开种子，future 在预演时为哨兵，执行后换成实际轨迹与真值，score 为评分哨兵。独立 m4_sandbox.probe 还核验真实可读文件、网络及父进程访问限制。沙箱不可用直接失败。
- 8 例预演测量序列长度全为 0。按 iid、direction、speed、region、initial、continuous、miss、rejection 顺序，事后分别为 280、280、330、280、280、380、280、150。6 次接触、1 次无接触、1 次指令拒绝。拒绝例保留到第 1500 帧。接触由工具与物体的直接记录判定。
- 仅验证本地隔离与时序。零位移预测单位 m，未计算真实评分。公开样例可被事先记忆，沙箱不能保证公开种子不可推断。仅允许固定替身，未接入正式数据、任意模型、训练或正式评测。评测目录和启动参数不得交给方法。
