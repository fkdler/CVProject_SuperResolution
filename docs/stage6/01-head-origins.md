# 第 1 轮 · 同层注意力头使用两个窗口起点

2026-11-30 冻结首版规格。基线源码版本为 `5057c61`，目标环境为 MindSpore 2.7.2、Ascend 910B4、PYNATIVE、FP32、matmul 卷积。已完成目标设备正确性验证及配对容量测量，正式训练待批准。

## 相关工作与假设

Swin 在相邻层之间切换窗口起点，移窗让上一层分属两窗的像素在下一层相遇。CSWin 在同一层把头分给水平、垂直条带，表明头间可以使用不同的空间分区。超分方法 HAT 通过重叠交叉注意力在邻窗间聚合信息。这些工作分别给出了移窗、按头分区和超分跨窗交互的先例。本轮检验的具体问题是，沿用 DRCT-L 的方窗、权重和单次前向，在同一层同时保留两种邻域能否提高重建 PSNR。[Swin §3.2](https://openaccess.thecvf.com/content/ICCV2021/papers/Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.pdf) · [CSWin §3.2](https://openaccess.thecvf.com/content/CVPR2022/papers/Dong_CSWin_Transformer_A_General_Vision_Transformer_Backbone_With_Cross-Shaped_Windows_CVPR_2022_paper.pdf) · [HAT](https://openaccess.thecvf.com/content/CVPR2023/html/Chen_Activating_More_Pixels_in_Image_Super-Resolution_Transformer_CVPR_2023_paper.html)

## 网络与权重

12 个 RDG 的全部 60 层使用窗口 16。每个 RDG 的五层依次分为 3+3、2+2、1+1、3+3、2+2 个头。前半连续头沿用原层两轴 shift（0、8、0、8、0），后半连续头使用互补 shift（8、0、8、0、8）。在空间坐标上做一次逐点 QKV，各组取对应头及偏置表列，按自己的 shift 循环移位、分窗和计算注意力。移窗组用 0/−100 mask 隔离卷绕边缘，各组独立还原空间顺序后，按头序拼接并做一次输出投影。输入右侧和底部沿用 reflect 补齐，重建后裁回原图。

A 为官方 EMA。B、C 均从同一已审计转换件严格加载，SHA-256 为 `146cfca01fd10398fc0ce1e52534b64f76af16dcebcfd9ae03235bcebbbb716b`。训练、恢复、导出和评测使用实验配置标识模型结构。B 使用默认路径，C 仅增加 `head_origins=half_shift`。[B 配置](../../configs/experiment_baseline.json) · [C 配置](../../configs/stage6_01_head_origins.json) · [模型](../../src/drct_ms/models/drct.py)

## 正确性与算力测量

在已核对环境的 ModelArts 项目根目录运行，输出目录须为新目录。

```bash
python -m tools.verify_head_origins --output /home/ma-user/work/stage6-01-alignment
```

- 在 batch 2、4×6 特征图和 2×2 窗口上，把 Q/K 设为零，V 和输出投影设为恒等。独立按坐标求可见矩形内的均值，与两种起点顺序逐点比较，绝对容差 2e−6。例如 shift=1 时列 1、2 同窗，列 0 与末列隔离。
- 将 29×41 的合成 LR 图补到 32×48。两组同起点的诊断模型仍走分组路径，比较首组五层、首末 RDG、主干节点、完整与裁回输出，容差 atol/rtol 均为 1e−4。用同一随机线性标量目标比较输入梯度及全部 916 个参数梯度，atol 1e−7、rtol 1e−3。报告逐项误差。另检查真实偏移输出有限、形状正确且与原版有差异。
- 核对 B/C 权重摘要、916 个张量、27,580,719 个元素。对齐通过后，B/C 分别实测训练与保存恢复耗时、峰值、64×64 和 256×256 单次推理延迟、整图验证耗时。以实测每步时间、验证频率及快照大小估算两个配置和两个种子共四条训练轨迹的总卡时、费用和存储，再确定正式步数。

## 配对训练与晋级判据

首轮容量测量复用 DIV2K 固定的 32 张训练图及 8 张独立验证图。两组均为 seed 0、batch 1、LR64/HR256、相同逐步裁剪与增强、全网 RGB L1、ReferenceAdam（1e−5，betas 0.9/0.99，epsilon 1e−8）、EMA 0.999。核对采样记录及数据清单哈希。A 在第 0 步评估，B/C 在第 32、64 步保存 EMA 并验证，以固定末步比较。短跑用于测量和检查训练轨迹。[数据 ID](../../configs/div2k_baseline_selection.json) · [训练与评测入口](../../tools/experiment.py)

正式配对训练拟使用 DIV2K 0001–0800 训练，沿用同一组 8 张验证图，每 1000 步及末步验证。在获批的相同步数范围内，各组选平均 Y/裁4 PSNR 最高的 EMA，并列取较早步；同时报告同一步的差值。晋级复核要求 C 在验证均值同时超过 A、B，且对两者各至少改善 5/8 图。第二种子取 1，复用同一规则。冻结权重、测试来源、哈希和协议后评 Set5、Set14、BSD100，逐图报告 PSNR、SSIM 和改善数。若仅 C−B 为正，仅报告该训练条件下的结构贡献。


## Ascend 正确性实测（2026-11-30）

在预置 Python 3.11.10 / MindSpore 2.7.2 / CANN 8.5.2 / Ascend 910B4 环境以 PYNATIVE 执行，最终报告 936/936 项通过。两种分组配置加载后与基线的 916 个具名参数逐张量字节摘要一致，元素共 27,580,719 个。真实半窗偏移的整网输出有限，且与原版存在差异。[逐项报告](../verification/stage6/01-head-origins/alignment.json) · [环境](../verification/stage6/01-head-origins/environment.txt)

| 对照 | 最大绝对误差 |
|---|---:|
| 两种起点顺序的可见邻域均值，各自对独立坐标参考 | 5.96e−8 |
| 同起点整网输出，含补齐与裁回两种比较 | 1.43e−6 |
| 同起点输入梯度 | 1.22e−9 |
| 同起点全部参数梯度中最大值（conv_last.weight） | 1.58e−8 |

首次运行的数值项均通过，两项参数摘要检查失败。第二次在相同加载时点逐名核对，两套权重均一致，差异位于基线执行追踪与反向之后。逐层追踪中的 CellList 切片重建了容器，部分具名参数丢失原路径前缀。追踪改为逐索引访问并保留执行前后的完整参数摘要检查，第三次复跑全部通过。三次运行沿用同一模型、官方权重和容差。预置框架运行时提示 te wheel 7.8 版本匹配警告，本轮验证使用原环境完成。[前两次诊断](../verification/stage6/01-head-origins/diagnostic.json)

云端三个报告分别位于 `/home/ma-user/work/stage6_01_20261130/{alignment,alignment02,alignment03}/report.json`。最终验证进程已退出。本轮只运行合成输入的正确性验证，DIV2K 与测试集画质待测。[结束时设备状态](../verification/stage6/01-head-origins/after_alignment.log)

## Ascend 配对容量实测（2026-11-30）

B/C 从同一个官方 EMA 起跑，在各自独立进程中执行 32+32 步。两组 64 个 LR/HR 批次的字节哈希、裁剪、增强及学习率逐步一致。每一步均得到 916 个有限梯度张量，两个恢复进程都逐项读回了 3,667 个状态张量。恢复前后的下一批次哈希一致。训练保留原定 FP32 `matmul`、ReferenceAdam 和 EMA。恢复验证覆盖优化器、模型、EMA 和采样位置，跨进程 DropPath 随机流仍按现有训练入口的记录解释。

默认 `matmul` 的官方 EMA 和 B 第 32 步均完成整图评测，C 在首张验证图 0879 的重建阶段申请 9,059,696,640 字节的 Stack 输出失败。五份正式短测评测和四个延迟基准统一使用已有的 `matmul_chunked` 后端。该后端按行分块做相同的 FP32 卷积，每张图执行一次网络前向。该图由 LR 468×510 补齐至 480×512。[分块卷积验证](../stage5/01-matmul-row-chunks.md) · [容量原始记录](../verification/stage6/01-head-origins/capacity)

| 权重 | DIV2K 验证 8 图 PSNR（dB） | SSIM |
|---|---:|---:|
| A，官方 EMA | 32.073538 | 0.90059943 |
| B，第 32 步 | 32.073548 | 0.90060474 |
| C，第 32 步 | 31.918022 | 0.89864831 |
| B，第 64 步 | 32.073530 | 0.90061319 |
| C，第 64 步 | 31.917959 | 0.89865320 |

短测采用 32 张训练图，64 步时 EMA 仍保留约 93.8% 的初始权重系数。PSNR 差距在第 32 和第 64 步基本持平，画质判据仍按正式训练及其验证曲线评估。

第 64 步 C 相对 B 低 0.15557 dB、0.00196 SSIM，相对 A 低 0.15558 dB。两个比较中 C 都改善 0/8 图，第 32 步同样为 0/8。官方 EMA 在两个卷积后端的逐图最大差异为 0.00001156 dB 和 0.00000011 SSIM。短测差距远大于这次后端变动在 A 上的实测差异。[逐图报告](../verification/stage6/01-head-origins/capacity/c64_eval_chunked/report.json) · [配对审计](../verification/stage6/01-head-origins/capacity/summary.json) · [默认后端失败日志](../verification/stage6/01-head-origins/capacity/c32_eval.log)

| 容量指标 | B 原版 | C 分组移窗 |
|---|---:|---:|
| 稳态训练步均值，含读图、裁剪及逐步审计 | 2.31 s | 2.72 s |
| 稳态更新中位数 | 1.57 s | 1.96 s |
| 训练分配峰值 / 内存池预留峰值 | 5.85 / 6.41 GiB | 5.85 / 6.23 GiB |
| 训练状态保存耗时（两次范围） | 2.18–2.48 s | 2.06–2.55 s |
| EMA 导出耗时（两次范围） | 0.53 s | 0.50–0.55 s |
| 训练状态恢复耗时 | 3.96 s | 4.36 s |
| 第 64 步 EMA 验证墙钟，整图循环 / 完整进程 | 51.24 / 85.06 s | 56.99 / 90.11 s |
| 第 64 步 EMA 验证分配峰值 / 内存池预留峰值 | 5.35 / 7.66 GiB | 4.37 / 11.19 GiB |
| LR 64×64 单次前向 P50 / P95 | 261 / 289 ms | 401 / 461 ms |
| LR 256×256 单次前向 P50 / P95 | 1,235 / 1,245 ms | 1,418 / 1,428 ms |

每个稳态训练统计排除两个进程各自的首步，包含 62 步。延迟基准使用第 64 步 EMA，使用同一输入，首次前向后预热 5 次并计时 20 次，计时两端同步。原版初始化进程的首步为 159.98 秒，B/C 恢复进程的首步分别为 35.81 和 40.79 秒。短测各进程合计约 28.63 分钟，含默认后端的失败尝试及其前置对照。[原始报告与时间戳](../verification/stage6/01-head-origins/capacity/progress.log)

### 正式训练规模与费用

按 B/C 稳态训练步均值计训练时间。每 1,000 步再各计一次实测恢复段的固定开销及一轮完整验证进程，整项实验计一次官方 EMA 验证。计算费用按项目历史单价 20.828 元/卡时估算，实际单价与额度需核对当前实例及队友账户。表内金额为计算费，存储和可能产生的传输费用按账户实际计费。正式 800 图读盘与当前 32 图的实测差异也需在开跑后校正。[ModelArts Notebook 计费说明](https://support.huaweicloud.com/intl/zh-cn/price-modelarts/price-modelarts-0010.html)

| 每组训练步数 | B/C 一个种子 | B/C 两个种子 | 一个 / 两个种子保留权重容量 |
|---|---:|---:|---:|
| 5,000 | 7.50 卡时 / ¥156 | 14.98 卡时 / ¥312 | 2.67 / 5.35 GiB |
| 10,000 | 14.98 卡时 / ¥312 | 29.94 卡时 / ¥624 | 3.70 / 7.40 GiB |
| 20,000 | 29.94 卡时 / ¥624 | 59.86 卡时 / ¥1,247 | 5.76 / 11.51 GiB |

每条轨迹按保留最近两份完整训练状态和每轮验证的 EMA 估算。完整状态实测 421.08 MiB，EMA 105.26 MiB。正式拆分的 800 个训练对和原有 8 个验证对合计 3.56 GiB，数值取自官方 ZIP 目录内 PNG 字节数。单卡串行的首批 5,000 步方案可为新增数据、权重和临时文件预留约 8 GiB。多实例并行需要分别准备数据和存储。[数据容量依据](../verification/stage6/01-head-origins/capacity/full_div2k_storage.json) · [官方 DIV2K 拆分](https://data.vision.ee.ethz.ch/cvl/DIV2K/)

建议首批采用 seed 0，每组 5,000 步，每 1,000 步验证一次，预算按约 ¥180 计算费预留余量。按已固定的验证晋级判据决定是否投第二个种子，先用这条验证曲线判断候选能否收复初始差距。正式训练待确认额度和批准。

短测证据位于云端 `/home/ma-user/work/stage6_01_20261130/capacity`，包含源文件哈希、步级日志、逐图指标、检查点标识及运行命令。权重保留在云端。最终设备快照显示本轮计算进程均已退出。[结束时设备状态](../verification/stage6/01-head-origins/capacity/after_npu.log)

### 贵阳规格短测

固定两套配置。单卡 snt9b2（`modelarts.bm.npu.arm.1snt9b2`）顺序运行 B、C，参考价 29.552 元/小时。双卡 snt9b1（`modelarts.bm.npu.arm.1snt9b1.2`）每组独占一张卡、同时运行，参考价 37.364 元/小时。价格取自用户提供的控制台截图，实际型号、HBM 与费用按运行时核对。

每组从官方 EMA 起跑，先训练 2 步保存，再跨进程恢复到第 18 步，最后对第 18 步 EMA 做 8 图整图验证。输入、数据清单和采样沿用容量短测，训练用 FP32、batch 1、LR64 和 `matmul`，整图用 `matmul_chunked`。第 4–18 步用于统计稳态吞吐。报告另含首步、保存恢复、显存、验证和整次运行耗时。逐批次核对两组的输入字节摘要。短测用于估算时间及费用，正式训练的画质判据沿用前述协议。

在云端项目根目录、预置 MindSpore 2.7.2 环境和已核对的 CANN 环境下执行。以下设备号为示例，实际运行取本实例可见的 CANN 逻辑设备号。

~~~bash
# 单卡 snt9b2
python -m tools.measure_stage6_hardware --devices 0 --output /home/ma-user/work/drct-stage6-snt9b2
# 双卡 snt9b1
python -m tools.measure_stage6_hardware --devices 0 1 --output /home/ma-user/work/drct-stage6-dual-snt9b1
~~~

现有官方 EMA 检查点及侧车、32/8 图 DIV2K 清单及图片放在项目原路径。脚本将每组的 CANN 可见设备和编译工作目录隔离，并定期保存 `npu-smi` 快照供复核。[设备编号约定](https://www.hiascend.com/document/detail/zh/canncommercial/850/API/appdevgapi/aclcppdevg_03_2057.html) · [短测入口](../../tools/measure_stage6_hardware.py)

本地静态检查通过。两种规格的运行证据见下节。
### 贵阳规格实测（2026-11-30）

单卡 `notebook-485a` 实际为 1×910B3，每卡 HBM 64 GiB。双卡 `notebook-4ce5` 实际为 2×910B4，每卡 HBM 32 GiB。两端均为 ARM64、MindSpore 2.7.2、CANN 8.5.2。双卡运行快照确认训练进程分别位于物理 NPU 3、6。四条轨迹均完成 18 步，恢复各核对 3,667 个状态张量，全部 916 个梯度张量逐步有限。跨 Notebook 核对了模型配置、源码与官方 EMA 哈希、数据清单与全部 18 个批次字节哈希。四份第 18 步 EMA 均完成 8 图验证。[对照审计](../verification/stage6/01-head-origins/guiyang-hardware/comparison.json) · [双卡进程记录](../verification/stage6/01-head-origins/guiyang-hardware/dual/concurrent_processes.txt)

| 指标 | 单卡 snt9b2，B / C 串行 | 双卡 snt9b1，B / C 并行 |
|---|---:|---:|
| 稳态整步均值，B / C | 2.468 / 2.735 s | 2.441 / 2.695 s |
| 训练分配峰值，B / C | 5.85 / 5.85 GiB | 5.85 / 5.85 GiB |
| 训练内存池预留峰值，B / C | 6.41 / 6.38 GiB | 6.41 / 6.27 GiB |
| 保存耗时，B / C | 2.34 / 2.55 s | 2.10 / 2.15 s |
| 恢复耗时，B / C | 4.52 / 4.48 s | 4.38 / 4.14 s |
| 整图验证进程耗时，B / C | 80.84 / 86.01 s | 86.94 / 92.91 s |
| 配对短测总时长 | 12 分 48 秒 | 7 分 18 秒 |
| 参考价折算短测计算费 | ¥6.31 | ¥4.55 |

每组的稳态统计包含第 4–18 步。两种配置的单组步时相差约 1%–1.5%，这一次短测无法区分芯片差异与运行波动。910B3 上整图验证较快，910B4 双卡仍以并行缩短了整组完成时间。目前的 batch 1、LR64 用量远低于两种卡的容量。此轮测量针对训练时长与费用。

| 每组步数 | 单卡串行，墙钟 / 计算费 | 双卡并行，墙钟 / 计算费 |
|---|---:|---:|
| 1,000 | 约 1 小时 33 分 / ¥46 | 约 48 分 / ¥30 |
| 2,000 | 约 3 小时 6 分 / ¥91 | 约 1 小时 36 分 / ¥60 |
| 5,000 | 约 7 小时 44 分 / ¥229 | 约 4 小时 / ¥150 |

外推按实测均值和每 1,000 步一次保存、恢复与验证，双卡按整台实例计费。短测折算和外推均从计算开始，费用以截图参考价计算，另需考虑启动、数据传输、闲置和存储。正式 800 图的数据读取也需实测。两套中优先使用双卡 snt9b1。若以一小时为决策窗口，可把第 1,000 步作为可续跑的检查点。正式训练待批准。

云端证据位于两台 Notebook 各自的 `/home/ma-user/work/drct_stage6_hw_20261130/result`。日志和报告已回收，权重留在云端。结束快照确认两个实例的 NPU 计算进程均已退出。[单卡结束快照](../verification/stage6/01-head-origins/guiyang-hardware/single/after_npu.log) · [双卡结束快照](../verification/stage6/01-head-origins/guiyang-hardware/dual/after_npu.log)
### 双卡下的 batch 1 / batch 4 吞吐短测（2026-11-30）

在贵阳 `notebook-4ce5` 的两张 910B4 上复用官方 EMA 和固定的 32/8 图 DIV2K 清单。原版 B 和候选 C 各占一张卡，依次运行两种 batch 设置。使用官方 ×4 YAML 的 LR64/HR256 裁剪和每卡 batch 4 作为其中一个配置。两种训练均采用 FP32、ReferenceAdam 和 `matmul`，验证采用原定的单次整图前向及 `matmul_chunked`。

每组共处理 64 个裁剪，在前 8 个裁剪后保存并跨进程恢复。batch 1 为 8+56 次更新，batch 4 为 2+14 次更新。四条轨迹的 64 个 LR/HR 裁剪逐一哈希一致，恢复均逐项校验了 3,667 个状态，全部 916 个梯度逐步有限，四份 EMA 均严格加载并完成 8 图验证。[运行入口](../../tools/measure_stage6_hardware.py) · [对照报告](../verification/stage6/01-head-origins/batch-comparison/comparison.json)

| 指标 | B batch 1 | B batch 4 | C batch 1 | C batch 4 |
|---|---:|---:|---:|---:|
| 稳态步均值 | 2.216 s | 2.730 s | 2.558 s | 2.924 s |
| 稳态裁剪数 / 秒 | 0.451 | 1.465 | 0.391 | 1.368 |
| 训练显存分配峰值 | 5.85 GiB | 21.00 GiB | 5.85 GiB | 21.00 GiB |
| 训练内存池预留峰值 | 6.41 GiB | 23.27 GiB | 6.23 GiB | 23.78 GiB |
| 恢复耗时 | 4.12 s | 4.10 s | 4.11 s | 3.81 s |
| 整图验证进程耗时 | 87.90 s | 88.97 s | 91.87 s | 88.87 s |

稳态计时排除首次启动段及跨进程恢复后的首步，batch 1 取 55 步，batch 4 取 13 步。裁剪吞吐分别提高到 B 的 3.25 倍、C 的 3.50 倍，单步耗时分别增加 23.2% 和 14.3%。含编译、两段启动和整图验证的短测墙钟为 batch 1 的 7 分 09 秒、batch 4 的 7 分 03 秒。固定开销占短测的大部分，吞吐倍率用于外推较长的运行。

| 每组训练预算 | batch 1 双卡配对 | batch 4 双卡配对 |
|---|---:|---:|
| 1,000 裁剪 | 约 46 分 / ¥28 | 约 15 分 / ¥9 |
| 5,000 裁剪 | 约 3 小时 48 分 / ¥142 | 约 1 小时 16 分 / ¥47 |
| 1,000 次更新 | 约 46 分 / ¥28 | 约 52 分 / ¥32 |
| 5,000 次更新 | 约 3 小时 48 分 / ¥142 | 约 4 小时 19 分 / ¥161 |

外推沿用 37.364 元/小时参考价和每 1,000 裁剪或每 1,000 次更新（按表格口径）一次恢复、保存与验证的开销。费用范围为计算，训练速率来自 32 图短测，正式 800 图读盘耗时有待校正。固定裁剪数时，batch 4 的更新次数为 batch 1 的四分之一，EMA 按更新步推进。固定 1,000 次更新时，batch 4 约 52 分钟，可在同一轮处理 4,000 个裁剪。短测已验证运行和吞吐，充分训练的画质仍需通过配对验证确认。

云端证据位于 `/home/ma-user/work/drct_stage6_hw_20261130/batch-comparison`，源文件哈希、配置、逐步及逐图报告已同步。结束快照确认两张 NPU 的进程均已退出，正式训练待批准。[结束快照](../verification/stage6/01-head-origins/batch-comparison/after_npu.log)

### 首次正式配对训练（2026-11-30）

用户批准在替代实例 `notebook-7d4f` 上运行，时限两小时。两张 Ascend 910B4 各跑一组，
每卡 batch 4、FP32、LR64/HR256、ReferenceAdam 和原定学习率。原版与候选均从同一官方
EMA 初始化，使用完整 800 张 DIV2K 官方 bicubic ×4 训练图和已冻结的 8 张验证图。
每组训练 1,000 次更新，在第 500 步保存完整状态后跨进程恢复。最后以第 1,000 步 EMA
对照官方 EMA，采用单次整图前向、`matmul_chunked` 和 uint8 Y/裁4 协议。第 500 步
用于保存恢复状态，最终画质比较使用第 1,000 步权重。跨进程 DropPath 随机流仍受现有
恢复语义约束。[原版](../../configs/stage6_01_formal_baseline.json) · [候选](../../configs/stage6_01_formal_candidate.json) · [数据拆分](../../configs/div2k_stage6_formal_selection.json)
完成时间为北京时间 20:38:01，从 19:39:52 开始训练到三组验证结束耗时 **58 分 09 秒**。含新实例环境核对和全量数据准备约 84 分钟。替代实例的两卡均为 910B4，运行时为 Python 3.11.10、MindSpore 2.7.2、CANN 8.5.2。官方训练归档经 HTTP Range 获取，分段校验 ETag、字节范围和长度，解包时校验 PNG CRC 及内容哈希。已复核历史短测的 32 张训练图和 8 张固定验证图。临时下载错误涉及三个分片，补齐后方开始训练。全量清单 SHA-256 为 `d1992c960188f3ee0f9d6552438d1b8a51b9be6b26c22047c96cdee5f9c04642`。[数据准备日志](../verification/stage6/01-head-origins/formal-1000/prepare.log)

原版和候选每组完成 1,000 次更新、处理 4,000 个裁剪。所有 1,000 个批次和 4,000 个样本哈希逐项一致。每步 916 个梯度张量均有限。第 500 步后，两组各逐项恢复 3,667 个状态张量，恢复后的首批次与保存记录一致。排除两段首步后的稳定步均值为原版 2.780 秒、候选 2.995 秒。每卡的训练显存分配峰值约 21.00 GiB。[训练与评测审计](../verification/stage6/01-head-origins/formal-1000/audit.json)

| 权重 | DIV2K 验证 8 图 PSNR（dB） | SSIM |
|---|---:|---:|
| A，官方 EMA | 32.07354 | 0.90059943 |
| B，原版第 1,000 步 EMA | 32.07249 | 0.90070634 |
| C，分组移窗第 1,000 步 EMA | 31.92184 | 0.89876238 |

候选相对原版继续训练组低 0.15066 dB，相对官方 EMA 低 0.15170 dB。两个对照均为 0/8 图改善，未达到本轮晋级判据。当前结论适用于这套 1,000 步继续训练条件。Set14 留作冻结后的测试。[官方逐图](../verification/stage6/01-head-origins/formal-1000/official/validation/per_image.csv) · [原版逐图](../verification/stage6/01-head-origins/formal-1000/baseline/validation/per_image.csv) · [候选逐图](../verification/stage6/01-head-origins/formal-1000/candidate/validation/per_image.csv)

第 500 步和第 1,000 步的完整训练状态与 EMA 均在云端 `/home/ma-user/work/stage6_01_formal_20261130/{baseline,candidate}/step{500,1000}/`。本地详细日志和完整清单归档位于项目忽略目录 `experiments/stage6-formal-records.tar.gz`。设备结束快照显示两卡计算进程均已退出。[结束快照](../verification/stage6/01-head-origins/formal-1000/after_npu.log)

### 第 0 步官方 EMA 迁移诊断（2026-11-30）

在 `notebook-7d4f` 的一张 Ascend 910B4 上，原版与 `half_shift` 均严格加载同一份已审计的官方
`params_ema`，训练更新为 0。复用正式配对的 8 张 DIV2K 验证图，两组逐图核对 LR/HR 哈希，
用 FP32 PYNATIVE、`matmul_chunked` 单次整图前向和 uint8 Y/裁 4 协议评测。
原版 8 张图的 PSNR 与 SSIM 均精确复现上轮官方基线。评测及审计用时 3 分 43 秒。

| 模型与权重 | 平均 PSNR（dB） | 平均 SSIM |
|---|---:|---:|
| 原版，官方 EMA | 32.07354 | 0.90059943 |
| 分组移窗，第 0 步 | 31.91802 | 0.89864461 |
| 分组移窗，第 1,000 步 EMA | 31.92184 | 0.89876238 |

直接切换窗口划分后，8/8 图的 PSNR 与 SSIM 均降低，平均 PSNR 下降 **0.15552 dB**。
第 1,000 步候选 EMA 比其第 0 步平均回升 **0.00382 dB**，7/8 图的 PSNR 回升，均值仍比
官方原版低 0.15170 dB。这表明本轮差距在移植官方权重时已经出现，现有 1,000 步配方只
弥补了很小一部分。建议结束当前全 60 层分组移窗方案的续训。这一结果对应本轮初始化和训练配方。
结束快照确认两张 NPU 上均无计算进程。
[对照汇总](../verification/stage6/01-head-origins/step0/comparison.json) ·
[逐图差值](../verification/stage6/01-head-origins/step0/comparison.csv) ·
[运行入口](../verification/stage6/01-head-origins/step0/run.sh) ·
[结束快照](../verification/stage6/01-head-origins/step0/after-npu.log)
