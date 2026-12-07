# DRCT-L-FIPER Stage A 单卡训练性能

## 环境与测量口径

- 2026-12-07，`notebook-f825`，单张 Ascend 910B4 32 GiB，ARM64，Python 3.11.10，MindSpore 2.7.2，CANN 8.5.2。镜像启动时有 `te` 版本检查提示。沿用预置环境。
- 主扫测沿用 E1 拼接头、E2 分解头的正式 Stage A 训练步。冻结官方教师一次前向，共享 LR 特征和教师 RGB，两个头各做一次 RGB L1、ReferenceAdam、EMA。配置为 LR64/HR256、PYNATIVE FP32、HF32 关闭、`matmul_chunked`。
- 两个归档摘要在解压前校验。DIV2K 800/8 的 1,616 个 PNG 由原加载器逐文件校验。每档从同一 1500 步状态用独立进程读入两头各 291 个状态张量。基准从可供所有 batch 整除的样本索引 6016 起取裁块，另用正式索引 6000–6003 验证第 1501 步的更新和 EMA。归档中的随机恢复信息为固定种子和采样位置。教师处于推理状态，两头的 Dropout 和 DropPath 均为 0。
- 每档舍弃 8 次热身并测 20 次稳态更新。一步处理 B 个共享裁块，同时给 E1、E2 各一次优化器更新。裁块吞吐为 B 除以稳态平均步时，步时含数据读取、教师和两头更新、批次摘要。框架分配峰值与内存池预留是 MindSpore 计数器。整卡 HBM 与 AI Core 是 `npu-smi` 约每秒一次的瞬时样本。
- 内存池停扩线为 24 GiB，为运行时留出余量；相邻两档外推超过该线时结束。连续两档吞吐增幅均低于 5% 时也结束。正式训练状态、训练源码和配置均独立保留，基准更新只在进程内执行。

## 单卡吞吐和推荐批量

| Batch | 均值 / p50 / p90（s） | Patch/s | 框架峰值 / 池预留（GiB） | 整卡 HBM 采样峰值（MB） | AI Core 均值 / 峰值 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.663 / 0.646 / 0.721 | 1.51 | 0.70 / 1.00 | 30,942 | 17.6% / 30% |
| 2 | 0.678 / 0.679 / 0.696 | 2.95 | 1.19 / 1.59 | 30,942 | 34.7% / 64% |
| 4 | 0.987 / 0.986 / 1.005 | 4.05 | 2.16 / 3.49 | 30,941 | 42.4% / 94% |
| 8 | 1.820 / 1.809 / 1.912 | 4.40 | 3.97 / 5.70 | 30,944 | 45.2% / 95% |
| 16 | 3.616 / 3.616 / 3.697 | 4.43 | 7.22 / 10.05 | 30,942 | 48.4% / 99% |
| 32 | 6.976 / 6.943 / 7.093 | 4.59 | 13.77 / 18.79 | 30,942 | 54.3% / 100% |

串行基线在 batch 8–32 进入 4.40–4.59 patch/s 的平台。Batch 8 达到实测峰值的约 96%，稳态步时约为 batch 32 的 26%，池预留约为其 30%。同样的配方、样本暴露和更新轨迹继续第 1500 步时，正式 batch 维持 4。若另设固定样本量的较大 batch 实验，串行路径建议从 batch 8 开始。更大 batch 不按当前配方直接续跑。

Batch 4 正常一步平均耗时 0.987 s。数据等待 0.332 s（33.6%），教师含张量回读 0.262 s（26.5%），E1/E2 更新分别为 0.194/0.194 s（合计 39.3%），余量约 0.6% 为批次摘要和其余循环开销。Batch 32 的数据等待已达 2.702 s（38.7%），AI Core 有满载采样，也有 0% 采样。各档整卡 HBM 约 30.9k / 32,768 MB，池预留随 batch 从 1.00 GiB 到 18.79 GiB。整卡读数包含运行时预分配，整卡忙闲交替与串行数据等待及框架调度开销一致。

首轮设备采样器未解析合并的表格列，六档结论采用修复后的整轮复测。首轮前四档的时间序列仍归档；例如 batch 4 首轮 1.136 s、复测 0.987 s，batch 8 两轮分别为 4.52、4.40 patch/s。费用按复测均值推算，长时预算可留出首轮观察到的波动余量。 [逐档 CSV](../verification/stage5/23-fiper/training-benchmark-f825/batch-summary.csv)

## 分段与算子跟踪

第 1501 步使用实际四对 DIV2K PNG 的冻结哈希恢复，两个头的梯度、参数变化与 EMA 递推均通过。以下分段单独插入同步，按 6 次暖步取中位数，单位为毫秒。前向使用同一 RGB L1；反向估计由一次 `value_and_grad` 减去单独前向，并保留自动微分记录、队列和输入封装的差异。

| 分段 | 教师 | E1 | E2 |
| --- | ---: | ---: | ---: |
| 冻结骨干与 LR 重建特征 | 244.3 | | |
| 官方 RGB 重建 / 特征及 RGB 回读 | 13.6 / 2.6 | | |
| 前向含 RGB L1 | | 72.1 | 71.3 |
| HR 采样（含于前向） | | 46.5 | 46.2 |
| 周期正余弦 / 拼接或调制（含于前向） | | 1.6 / 1.6 | 1.5 / 2.7 |
| 反向与 AD 差额估计 | | 53.8 | 55.3 |
| ReferenceAdam 外层耗时 | | 13.6 | 13.6 |
| EMA、梯度及损失检查等差额 | | 29.6 | 29.2 |
| 外围读权重、步数与参数变化审计等 | | 23.6 | 22.7 |

[分段原始数据](../verification/stage5/23-fiper/training-benchmark-f825/phases.json)

CANN Level1 单独跟踪两步暖态配对更新，复用固定裁块且不含每步 PNG 解码。64 次 HR `GatherV2` 共约 174.41 ms，占内核累计时间约 21.2%；其余 136 次 Gather 来自注意力相对位置。全网 Transpose 占 15.91%，Slice 占 8.00%，三类 MatMul 合计约 21.34%，Sin/Cos 合计约 0.61%，Adam 内核约 0.09%。跟踪中同时出现 656 次流同步 API 和 1,994 次异步拷贝 API。API 累计时间可与设备工作重叠。追踪开销也计入时间线的空闲段，正常训练吞吐采用独立扫测。

[算子统计](../verification/stage5/23-fiper/training-benchmark-f825/op_statistic.csv) · [Gather 输入形状](../verification/stage5/23-fiper/training-benchmark-f825/gather-shapes.json) · [API 统计](../verification/stage5/23-fiper/training-benchmark-f825/api_statistic.csv)

## Batch 4 单变量对照

| 配置 | 稳态均值（s） | Patch/s | 数据等待（ms） | 容差复核 |
| --- | ---: | ---: | ---: | --- |
| 串行基线 | 0.987 | 4.05 | 332.17 | 通过 |
| 后台预取一批 | 0.770 | 5.19 | 0.09 | 通过 |
| 教师特征和 RGB 留卡，仍保留同步屏障 | 1.042 | 3.84 | 346.44 | E1 的一个 Adam 一阶矩超出阈值 |

预取只把下一批原有读取和裁剪移到单个后台线程。两次实际测速的 28 个批次哈希逐一相同，逐步损失最大差为 `8.01e-7`。独立 11 步数值对照中，两头共 582 个状态张量均通过 `atol=1e-6, rtol=1e-4`，整数状态要求逐位一致。串行重复自身的状态最大绝对差为 `7.36e-7`，预取对照为 `9.59e-7`。这个改动使 batch 4 吞吐提高 28.2%，步时缩短约 22%，峰值分配仍为 2.16 GiB，池预留 3.53 GiB。后续训练可优先把该预取方式接入原 batch 4 配方并做接入验收。

留卡对照的损失最大差为 `6.18e-7`，但短程 E1 的 `optimizer.moment1.to_rgb.weight` 最大绝对差为 `2.14e-6`，且端到端未提速。本次将其保留为诊断。 [单变量结果](../verification/stage5/23-fiper/training-benchmark-f825/summary.json) · [逐张量复核](../verification/stage5/23-fiper/training-benchmark-f825/state-audit.json)

## 执行路径评估

- 教师 `matmul_chunked` 对同一 batch 4 裁块从 279.93 ms 变为不分块的 276.88 ms，约 1% 差异，RGB 和 LR 特征逐位一致。测试只涉及教师前向。大 batch 的卷积展开临时张量更大，保留当前分块策略。 [前向对照](../verification/stage5/23-fiper/training-benchmark-f825/unchunked-teacher.json)
- 教师局部 GRAPH O0 的首次调用约 46.49 s，暖态 247.38 ms，独立 PYNATIVE 对照为 288.11 ms，教师前向快约 14%。RGB / LR 特征最大绝对差分别为 `5.96e-7` / `2.15e-6`，通过 `atol=rtol=1e-4`。两头的 GRAPH O0 `value_and_grad` 都在频率展开的双重生成器表达式处编译失败。后续可先将固定几何和频率展开移出编译路径，通过同裁块的输出、72 个梯度张量、Adam/EMA 更新和短程恢复后再测整步。 [教师 GRAPH 对照](../verification/stage5/23-fiper/training-benchmark-f825/graph-teacher.json) · [两头编译记录](../verification/stage5/23-fiper/training-benchmark-f825/graph-heads.json) · [MindSpore 2.7.2 编译选项](https://www.mindspore.cn/docs/en/r2.7.2/api_python/mindspore/mindspore.JitConfig.html)
- HR 采样值得先试固定几何索引和权重的复用，以及融合每轴四次 gather、乘法和加法；保留原边界、tap 顺序和频带语义，并同时量反向。若只将两头 HR 采样前向时间减半，当前 batch 4 每配对步理论上可少约 46 ms。
- 混合精度留作单独对照。优先测试选定 GEMM 的 BF16 计算，保留坐标、三角函数、LayerNorm/Softmax、损失归约和 Adam/EMA 的 FP32 路径。测试先检查逐张量梯度、权重和 EMA、固定裁块输出及多步续跑，再按整步吞吐和峰值显存决定是否采用。FP32 跟踪里的向量内核和主机等待占比意味着 GEMM 加速只能覆盖部分瓶颈。 [MindSpore 2.7.2 AMP](https://www.mindspore.cn/docs/en/r2.7.2/api_python/mindspore.amp.html)

## 训练成本估算

以下是从当前状态继续执行额外 5k、10k 或 50k 个配对步的训练循环时长。每个配对步给每头各一次 Adam 更新；若 (U) 为每头更新次数、(B) 为 batch，则两头共享的裁块数为 (U × B)，总 Adam 调用数为 (2U)。固定样本时，以正式 batch 4 的 20k、40k、200k 共享裁块为基准。若 5k、10k、50k 指最终的累计步号，则先扣除已完成的 1,500 步，再套用相应口径。费用用项目历史参考价 ¥20.828/小时，验证、保存、编译、数据迁移、Notebook 空闲和存储另计。 [ModelArts 按需计费规则](https://support.huaweicloud.com/price-modelarts/price-modelarts-0005.html)

| 配置与约束 | 5k 对应预算 | 10k 对应预算 | 50k 对应预算 |
| --- | ---: | ---: | ---: |
| Batch 4 串行，两种口径等价 | 1.37 h / ¥28.56 | 2.74 h / ¥57.13 | 13.71 h / ¥285.63 |
| Batch 4 预取，两种口径等价 | 1.07 h / ¥22.29 | 2.14 h / ¥44.57 | 10.70 h / ¥222.86 |
| Batch 8 串行，固定更新 | 2.53 h / ¥52.65 | 5.06 h / ¥105.29 | 25.28 h / ¥526.47 |
| Batch 8 串行，固定裁块 | 1.26 h / ¥26.32 | 2.53 h / ¥52.65 | 12.64 h / ¥263.23 |
| Batch 32 串行，固定更新 | 9.69 h / ¥201.80 | 19.38 h / ¥403.59 | 96.89 h / ¥2,017.97 |
| Batch 32 串行，固定裁块 | 1.21 h / ¥25.22 | 2.42 h / ¥50.45 | 12.11 h / ¥252.25 |

例如 20,000 裁块在 batch 4 和 batch 8 下分别为每头 5,000 和 2,500 次更新，在 batch 32 下为每头 625 次更新。画质和收敛需按各自的样本预算和更新预算对照。 [全档成本 CSV](../verification/stage5/23-fiper/training-benchmark-f825/cost-projection.csv)

## 复跑与原始证据

将性能脚本放在恢复源码的 `tools/`，将 Bash 驱动置于工作根目录。下列命令在 ModelArts 上执行。

```bash
root=/home/ma-user/work/fiper-bench-f825
bash "$root/run_fiper_training_benchmark.sh" "$root"
cd "$root/inputs/drct_ms"
/home/ma-user/anaconda3/envs/MindSpore/bin/python -m tools.summarize_fiper_training_benchmark "$root/sweep" --price 20.828
# 有逐张量复核报告时，追加 --state-audit "$root/state-audit/audit.json"。
```

云端原始目录为 `/home/ma-user/work/fiper-bench-f825`。原始性能跟踪、阶段日志和逐步结果保存在本地忽略目录 `experiments/23-fiper/benchmark-f825/`。


[归档恢复校验](../verification/stage5/23-fiper/training-benchmark-f825/restored-archives.txt) · [训练状态前后校验](../verification/stage5/23-fiper/training-benchmark-f825/stage-a-state-after.txt) · [收尾设备状态](../verification/stage5/23-fiper/training-benchmark-f825/after-audit-npu.txt)

后续预取批量扫描、整数坐标采样及精度与缓存验收见 [单卡性能复测](23-fiper-training-performance-followup.md)。
