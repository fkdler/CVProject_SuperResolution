# DRCT-L-FIPER 单卡训练性能复测

## 预取批量曲线

2026-12-07 在 notebook-f825 的单张 Ascend 910B4 32 GiB 上测量。沿用 MindSpore 2.7.2、CANN 8.5.2、FP32、HF32 关闭、`matmul_chunked`、原 E1/E2 Adam 与 EMA，以及单线程预取下一批。每档恢复两头各 291 个第 1500 步状态张量，沿用同一裁块流，从样本索引 6016 开始。前 8 步热身剔除，后 20 步单独计时和采样。每步处理 B 个共享裁块，两头各更新一次。

| Batch | 均值 / p90（秒） | Patch/s | 分配峰值 / 池预留（GiB） | AICore 均值 / 峰值 |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.630 / 0.687 | 3.17 | 1.19 / 1.59 | 36.9% / 65% |
| 4 | 0.675 / 0.680 | 5.93 | 2.16 / 3.53 | 55.6% / 90% |
| 8 | 1.110 / 1.118 | 7.21 | 3.97 / 5.70 | 74.1% / 94% |
| 16 | 2.218 / 2.246 | 7.21 | 7.22 / 10.05 | 87.6% / 100% |
| 32 | 4.277 / 4.296 | 7.48 | 13.77 / 18.79 | 89.1% / 100% |

Batch 8 达到 Batch 32 吞吐的约 96%，只使用其约 30% 的池预留，且有更短的优化器更新间隔。各档整卡 HBM 采样峰值为 30,940–30,943 MB / 32,768 MB，包含运行时预分配。设备利用率均值来自稳态窗口内的瞬时样本，各档 9–58 次。历史 Batch 4 + Prefetch 为 0.770 秒 / 5.19 patch/s，本轮同配置为 0.675 秒 / 5.93 patch/s；两次均保留作为费用参照。

对比历史串行曲线，预取后 Batch 8 的数据等待从约 657 ms 降至 0.12 ms，说明读取已被当前 NPU 工作覆盖。Batch 8 的教师（含回读）约 497 ms，占整步约 45%，两头约各 300 ms。较大的 Batch 仍可提升采样到的 AICore 忙碌率，16 和 32 的裁块吞吐增幅有限。

## 算子与等价实现

前轮同形状 CANN 追踪中，HR Gather 占内核累计时间约 21.2%，Transpose、Slice、Concat 分别约为 15.9%、8.0%、1.9%，三类 MatMul 约 21.3%，Sin/Cos 约 0.6%。该统计覆盖教师和重建头，卷积展开与注意力均可产生 Transpose/Slice。前轮 Batch 4 教师关闭卷积分块只快约 1%。当前分块将卷积展开张量限制在可控范围；更大的 Batch 触发更多条带，每条带仍有切片、堆叠、转置和 GEMM。预取后优先缩减已定形状的 HR 采样工作。

此次采样候选只覆盖 LR64/HR256 全块。先用原 `cubic_axis` 在设备目标环境验证两轴的四个 tap 权重确为 `[0, 1, 0, 0]`，检查中心索引确为 `i mod side`。全尺寸基函数采样等价于恒等映射，半尺寸基函数采样等价于两个空间方向各平铺两次。训练入口只在独立实验进程中替换这处采样。频率值、混合方式、图像尺寸和模型参数均沿用原配置。

两步 CANN 对照复核了算子变化。GatherV2 从 200 次、189.52 ms 降为 136 次、15.12 ms；64 次 HR Gather 消失，余下 Gather 来自注意力相对位置。新增 8 次 Tile 共 0.20 ms。ConcatD 两组均为 334 次，累计时间从 15.66 ms 到 15.11 ms。流同步 API 从 656 次降到 592 次，异步拷贝 API 从 1,994 次降到 1,930 次。这个对照使用固定真实训练裁块，剔除正式吞吐中的文件读写和逐批变化。 [优化后算子统计](../verification/stage5/23-fiper/performance-followup-r01/sampler-op_statistic.csv)


### Batch 4 单变量结果

每组使用相同的 18 个批次，首批另外核对教师特征与 RGB、两头输出、Loss 与每头 72 个梯度张量，记录全部 18 步 Loss、结束实时权重和优化器整数计数。每组前 6 步剔除，后 12 步统计。

| 变量 | 均值（秒） | Patch/s | 相对各自对照 | 结果 |
| --- | ---: | ---: | ---: | --- |
| FP32 PYNATIVE 配对对照 | 0.733 | 5.46 | | 预取基线复现 |
| FP32 等价采样 | 0.557 | 7.19 | 1.317× | 通过 |
| 等价采样 + 局部 GRAPH O0 | 0.554 | 7.23 | 1.005× | 通过 |
| 冻结教师 Dense GEMM FP16 | 0.673 | 5.94 | 1.088× | 通过本次精度阈值 |
| 冻结教师 Dense GEMM BF16 | 约 0.673 | 5.94 | 1.089× | 教师 RGB 超阈 |

- 等价采样的首批输出和 Loss 逐位一致，梯度最大绝对差 `9.31e-10`，18 步逐批 Loss 最大差 `2.24e-7`，结束实时权重最大差 `1.30e-6`。单独优化采样时，冻结教师和其余重建路径仍走原 FP32 等价卷积。
- 局部 GRAPH O0 编译了教师前向和 E1/E2 的前向及梯度，保持原 Python 配对循环、Adam 和 EMA。固定两个频率的表达式绕过上轮解析障碍。首次配对步含教师编译和附加数值检查约 132.6 秒，冷启动开销已排除。相同采样实现下仅快约 0.5%，框架池预留从 3.56 降至 2.67 GiB。两头输出最大差 `4.47e-7`，梯度相对 L2 最大 `5.23e-5`。已测的配置适合作为后续内存实验依据，吞吐优先时保留 PYNATIVE。 [MindSpore 2.7.2 JIT 选项](https://www.mindspore.cn/docs/en/r2.7.2/api_python/mindspore/mindspore.JitConfig.html)
- FP16/BF16 仅改变冻结教师 Dense GEMM 的两个操作数，计算结果转回 FP32 后加偏置。HR 坐标、sin/cos、Softmax、Loss、反向及 Adam/EMA 继续用 FP32。FP16 教师 RGB 最大差 `1.72e-3`，重建头梯度相对 L2 不超过 0.125%，18 步 Loss 最大差 `1.52e-6`。同组对照快约 8.8%，实际吞吐与独立 Batch 4 + Prefetch 的 5.93 接近。BF16 教师 RGB 最大差 `1.56e-2`，超过 `1e-2` 门槛。此范围的混合精度收益低于 FP32 采样优化，当前推荐保持 FP32。 [MindSpore 2.7.2 AMP](https://www.mindspore.cn/docs/en/r2.7.2/api_python/mindspore.amp.html)


### Batch 8 复验与推荐

Batch 8 的 matched PYNATIVE FP32 对照为 1.173 秒、6.82 patch/s。只替换等价采样后为 1.016 秒、7.87 patch/s，快 1.154×。框架峰值为 3.94 GiB，池预留 5.70 GiB，整卡峰值 30,943 MB。两头首批输出和 Loss 逐位一致，梯度最大差 `9.31e-10`，结束实时权重最大差 `8.69e-7`。本组 AICore 瞬时样本均值为 57.6%（8 个样本），同档配对对照为 91.8%（10 个样本）；两者样本较少，实测吞吐和步时用于判断优化收益。

- **延续第 1500 步的正式更新口径**：推荐 Batch 4 + Prefetch + 等价采样，FP32、PYNATIVE。实测 7.19 patch/s，相对同轮 5.93 为 1.212×、预计成本下降 17.5%；相对历史 5.19 为 1.384×、下降 27.8%。接入时将整数坐标路径限定为已验证的 LR64/HR256 全块形状，其它形状继续沿用原通用采样。
- **独立的固定样本吞吐配置**：推荐 Batch 8 + Prefetch + 等价采样。实测 7.87 patch/s，相对同轮 Batch 4 基线为 1.328×、预计成本下降 24.7%；相对历史基线为 1.517×、下降 34.1%。固定更新次数时，相较同轮 Batch 4 成本增加 50.6%，且裁块数翻倍。


## 冻结教师的特征缓存

同一 Batch 4 裁块流生成 28 批、112 个真实裁块的 LR 特征与教师 RGB。以 FP32 文件落盘并逐文件同步，回读逐字节对齐；在独立恢复的训练头上回放同一 28 步，和在线预取逐步 Loss 最大差 `3.61e-7`。缓存内容不含 HR 标注数据，适用范围仅为冻结教师蒸馏。

| 指标 | 实测 |
| --- | ---: |
| 含读取与裁剪、教师前向、写盘及摘要的生成总时长 | 19.13 秒 / 28 批 |
| 平均每批生成 | 0.683 秒 |
| 热页缓存读取均值 / 提示逐出页缓存后读取均值 | 4.17 / 18.57 ms |
| 已存在缓存的稳态训练回放 | 0.454 秒/步，8.81 patch/s |
| 计入生成后的首次使用 | 1.137 秒/步 |
| 同轮在线 Batch 4 + Prefetch | 0.675 秒/步 |
| 按实测均值摊销至省时 | 同一批精确裁块至少回放 4 遍 |

每个裁块约 1.75 MiB，20k/40k/200k 个裁块约 34.2/68.4/341.8 GiB。实测 112 个裁块的图像 ID、位置和增强组合无重复。同一图像上，在 LR128 教师结果中裁取与独立 LR64 所对应的中心区域，RGB 与 LR 特征最大绝对差分别为 0.0654 与 1.5836。这验证了上下文造成的差异，不能以整图缓存裁剪替代独立随机裁块教师前向。当前继续使用在线预取，精确缓存只适合使用同一冻结教师且多遍回放同一裁块清单的诊断。


## 成本与比较口径

按历史参考价 ¥20.828/h 外推稳态训练循环。基准是从第 1500 步后再执行 batch 4 等价的 5k/10k/50k 个配对步，相应为 20k/40k/200k 共享裁块。固定优化器更新次数时，Batch 8 读取两倍裁块，Batch 32 读取八倍裁块。固定样本量时，Batch 8 的更新次数为一半，Batch 32 为八分之一。编译、评测、Notebook 空闲与存储另计。 [ModelArts 按需计费](https://support.huaweicloud.com/price-modelarts/price-modelarts-0005.html)

| 配置和预算口径 | 5k（小时 / 元） | 10k（小时 / 元） | 50k（小时 / 元） |
| --- | ---: | ---: | ---: |
| 历史 Batch 4 + Prefetch | 1.07 / 22.29 | 2.14 / 44.57 | 10.70 / 222.86 |
| 同轮 Batch 4 + Prefetch | 0.94 / 19.52 | 1.87 / 39.03 | 9.37 / 195.16 |
| Batch 8 + Prefetch，固定样本 | 0.77 / 16.06 | 1.54 / 32.11 | 7.71 / 160.57 |
| Batch 8 + Prefetch，固定更新 | 1.54 / 32.11 | 3.08 / 64.23 | 15.42 / 321.13 |
| Batch 32 + Prefetch，固定样本 | 0.74 / 15.46 | 1.49 / 30.93 | 7.43 / 154.65 |
| Batch 32 + Prefetch，固定更新 | 5.94 / 123.72 | 11.88 / 247.44 | 59.40 / 1,237.19 |
| Batch 4 + Prefetch + 等价采样，两种口径 | 0.77 / 16.10 | 1.55 / 32.20 | 7.73 / 161.00 |
| Batch 8 + Prefetch + 等价采样，固定样本 | 0.71 / 14.70 | 1.41 / 29.39 | 7.06 / 146.95 |
| Batch 8 + Prefetch + 等价采样，固定更新 | 1.41 / 29.39 | 2.82 / 58.78 | 14.11 / 293.90 |

以同轮 Batch 4 为对照，Batch 8 固定样本吞吐为 1.215 倍、成本下降 17.7%；相对历史基线为 1.388 倍、成本下降 28.0%。固定更新次数时，Batch 8 的成本比同轮 Batch 4 高 64.5%。

## 复跑与证据

在恢复源码目录中运行 `tools.benchmark_fiper_training --prefetch --batch 2/4/8/16/32` 进行批量对照，每次单独传入档案、数据集和新输出目录。用 `tools.benchmark_fiper_kernels` 的 `control`、`sampler`、`graph`、`fp16-dense`、`bf16-dense` 模式做独立短测，使用 `--compare` 逐数组核验。缓存用 `tools.benchmark_fiper_cache --reference` 指向同轮 Batch 4 结果。所有入口用 ModelArts 预置 MindSpore Python 通过 `-m` 执行。

[预取汇总](../verification/stage5/23-fiper/performance-followup-r01/prefetch-summary.csv) · [候选稳定性能](../verification/stage5/23-fiper/performance-followup-r01/kernel-summary.csv) · [Batch 4 数值验收](../verification/stage5/23-fiper/performance-followup-r01/kernel-parity.json) · [Batch 8 数值验收](../verification/stage5/23-fiper/performance-followup-r01/sampler-batch8-parity.json) · [缓存](../verification/stage5/23-fiper/performance-followup-r01/cache.json) · [双口径成本](../verification/stage5/23-fiper/performance-followup-r01/cost-projection.csv)

云端路径为 `/home/ma-user/work/fiper-bench-f825/followup-r01`。本地原始证据备份在忽略目录 `experiments/23-fiper/performance-followup-r01/`，缓存块可从清单再生成。正式模型文件的前后哈希一致，收尾时 NPU 无实验进程。 [归档 SHA-256](../verification/stage5/23-fiper/performance-followup-r01/fiper-performance-followup-r01.tar.gz.sha256) · [正式检查点复核](../verification/stage5/23-fiper/performance-followup-r01/state-final.txt) · [收尾 NPU](../verification/stage5/23-fiper/performance-followup-r01/npu-final.txt)

## 接入 Stage A

正式续训入口使用单线程预取下一批。第 1,500 步检查点的下一裁块索引为 6,000，由原采样器继续生成。两头共享每一批裁块和同一次教师前向。整数采样仅用于 LR64 对应的 HR256 完整训练块，其他尺寸、分条和整图评测沿用通用双三次路径。正式报告分别保存原模型与采样配方的指纹，以及本次训练执行代码的指纹。[续训入口](../../tools/continue_fiper_direct.py) · [采样实现](../../src/drct_ms/models/fiper_training.py)

用正式入口从同一第 1,500 步状态各跑 18 步，逐一比较样本位置、增强和批次哈希。72 个裁块逐一配对，首批教师输出、两头输出及 Loss 逐位一致。梯度最大绝对差为 `1.86e-9`，逐批 Loss 最大差为 `1.62e-7`。两头各 291 个最终状态均通过检查，模型、优化器和 EMA 的最大差分别为 `1.26e-6`、`6.62e-6`、`1.19e-7`，整数步数精确一致。完整训练块、整图评测、非方形输入及分条均按预期选择采样路径。第 1,500 步原检查点用于正式续训起点。[短测入口](../../tools/verify_fiper_continuation.py)
