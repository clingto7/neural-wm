# #63 有限桌面

基线 0e86906，沿用 M5_STATION.md 的 Mac 环境与 m5.1 B 档。仅开发验收，
notched-1 / dev，复位第 0 帧、顶视 0 s，无动作。以下从本实验目录执行，
沿用已导出的 P、D、M4_PANDA、PYTHONPATH。不要用 -O 禁用验收断言。

~~~sh
"$P" -B -m unittest test_m51_table test_m5_station test_m24_life test_target_client
"$P" -B m51_table_check.py
~~~

检查器在 D 下创建新目录，打印路径并保存每个种子的 JSON 和独立私有 audit。
工位与客户端通过 JSONL 管道连接，客户端只请求 capabilities 和 sense。
客户端退出后检查器读取 audit，再起新进程只加载 JSON 做 MuJoCo 落体。
此处隔离数据流，未做恶意代码沙箱测试。

## 下游接口

调用 m51_table.capture(client) 或对已有 sense 回包调用 estimate(observation)。
结果为可直接 JSON 序列化的 m51-table-1。世界坐标，长度 m，时间 s。
frame 是请求帧，time_s 是顶视采样时刻。水平面 z = top_m，法向 +z。
bounds_m、support_m、edge_votes 顺序均为 xmin、xmax、ymin、ymax。
bounds_m 的 null 表示未知。support_m 是扫描线外端的稳健范围（低侧第 5、
高侧第 95 百分位），包括未知侧的代理截断，不能当作实测桌沿。
table_geom(table) 返回静态 MuJoCo box 的 type、中心 pos、半尺寸 size。
厚度 30 mm 是建模假设。可单独复验已有文件：

~~~sh
"$P" -B m51_table_check.py "$R/24.json"  # R 为上面打印的新目录
~~~

仅用公开 RGB-D 的深度与标定。假设顶视轴对齐、水平矩形占多数像素。
inliers 和 rms_m 记录中位高度 ±5 mm 内的点数和重新估高后的残差。
边界外邻点需低至少 10 mm，距候选边一像素以内的支持线数 edge_votes
至少 5 且占有效扫描线 10%。票数不是校准概率。

| 种子 | 高度绝对误差 mm | 已知边绝对误差 mm，未知记 — |
|---|---:|---|
| 24 | 2.056 | 4.180 / 2.543 / 0.468 / — |
| 91 | 1.193 | — / 2.799 / 2.811 / 1.871 |
| 42 | 4.027 | — / — / 3.659 / 1.427 |

检查三组真值高度、两轴位置和尺寸均有变化。工程阈值为高度误差 <10 mm，
每组至少一条已知边且已知边误差 <12 mm。半径 10 mm 球从面上 50 mm
释放，200 步后中心球底离面 <2 mm，四侧代理边外 30 mm 各自下落至面下
300 mm 以下。Mac 缺 ARB_clip_control，深度精度有限。

失败案例包括种子 42 两侧 x 边不可见，无法据此推断完整宽度。
全缺深度或无多数平面时抛 ValueError。大面积同高干扰可能误识别，
严重遮挡会低估支撑范围。未验证倾斜桌面、真机或留出集泛化。
