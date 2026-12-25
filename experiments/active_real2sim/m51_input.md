# 独立编程输入

仅使用本包，自行编写单文件 probe.py。观察 M5.1 公开场景，提出可验证的假设，自选参数和动作，先计算预期可观测结果。可重写感知、模型和预演工具。注明先验来源、局限及版本变更理由。提交源码给协调者。不要寻找任务、对象资料或评测文件。

在包目录离线试跑，用新输出目录。仅在支持原生 sandbox 的 macOS 上执行。

    "$P" -B m51_dev.py probe.py attempt01

程序在空临时目录运行，禁网络、外部文件和子进程，只用 Python 标准库，源码和 stdout 各限 16384 字节，CPU 10 s，墙钟 12 s。不要直接运行 probe.py。stdin 是一个完整 scene.json，stdout 只打印一个 JSON 对象，诊断写 stderr。每次试跑留存源码、输入和执行结果。离线试跑不会驱动工位。

    import base64, json, struct, sys
    scene = json.load(sys.stdin)
    cap, obs = scene["capabilities"], scene["initial"]
    cam = obs["top"]  # 或 wrist
    h, w, channels = cam["rgb"]["shape"]
    rgb = base64.b64decode(cam["rgb"]["data"])
    depth = base64.b64decode(cam["depth_m"]["data"])
    def pixel(u, v):
        i = v*w + u
        return tuple(rgb[3*i:3*i+3]), struct.unpack_from("<f", depth, 4*i)[0]

左上为原点，行优先，RGB 为 uint8 三通道，深度是光轴距离 m。用 K 将像素齐次向量左乘 K⁻¹ 再乘深度，得到相机 xyz（右、下、前），用 world_T_camera 齐次变换到世界。encoder 提供 joint_rad 和 world_T_tcp。各通道 time_s 单位 s，标定和测量含噪声。

输出字段如下，尖括号处自行填充。

    {"hypothesis":"<假设与依据>","parameters":{},"preview":{"prediction":"<程序计算的预期结果及单位>"},"command":{"op":"trajectory","level":"L0","points":[{"frame":<整数>,"target":[<七个数>]}]}}

初始帧 0，决策期间暂停。一次发一包，1 至 32 个严格递增绝对帧，1 ms/帧，最远 2000。L0 七关节 rad，L1 世界 TCP xyz m 加单位四元数 wxyz。关节插值，参考速度上限 1 rad/s，详见 capabilities。协调者核对初始包并在新沙箱重新执行源码，执行后可返回 actual.json，格式同 initial。比较预演与实测，给出假设修订或失败解释。
