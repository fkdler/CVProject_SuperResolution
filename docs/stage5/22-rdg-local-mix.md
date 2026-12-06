# 第 22 轮 · RDG 组内局部特征混合

本轮采用 L4 × M2。以官方 DRCT-L ×4 EMA 初始化所有原版参数，在第 9 个 RDG 的 `adjust1` 和 LeakyReLU 之后处理 32 通道特征。处理后的同一特征进入本组后四层的拼接。两条新增支路在第 0 步均为零，训练时更新全网。[研究动机](research.md#第-22-轮让-rdg-后续层读到局部邻域)

| 组别 | 第一份密集特征 | 新增参数 |
|---|---|---:|
| 原版 | 原特征 | 0 |
| 通道 | 原特征加无偏置的四组 1×1 通道混合 | 256 |
| 空间 | 原特征加逐通道的八邻域加权和，边界反射 | 256 |

先在 Ascend 上验证分组、八邻域方向和反射边界。合成非方形输入与固定 DIV2K 图须在第 0 步逐字节对齐原版，新增权重的梯度须有限且非零。随后用同一随机种子、裁剪序列、`3e-6`、RGB L1、ReferenceAdam、EMA 0.999、FP32 PYNATIVE 和 batch 4 做配对冒烟及正式筛选。冒烟使用既有 32/8 子集，每组 2 步。正式筛选使用固定 800/8 拆分，每组 256 步，主结果使用第 256 步 EMA。

整图统一单次前向、`matmul_chunked`、uint8 BT.601 Y／裁 4。报告实时权重及 EMA 的逐图结果，并将两个训练支路的 EMA 增量分别置零重做评测，记录启用时的相对特征 RMS。空间组须在平均 Y-PSNR 上同时超过原版续训和等参数通道组，且相对每个对照至少改善 5/8 图。主对照另报告中位数和逐一移除任一图后的均值。Set14 保留到后续方案冻结后。该筛选覆盖一个 RDG 位置与一个随机种子。[对照配置](../../configs/stage5_22_rdg_baseline.json) · [通道配置](../../configs/stage5_22_rdg_channel.json) · [空间配置](../../configs/stage5_22_rdg_spatial.json)

## 零步验收（2026-12-06）

`notebook-3c2b` 实测为单张 32 GiB Ascend 910B4，Python 3.11.10、MindSpore 2.7.2、CANN 8.5.2。通道分组与反射八邻域的逐元素误差均为零。两组在合成图和固定 DIV2K 图 0879 上的 FP32 输出均与原版逐字节一致，各新增 256 个参数。零初始化支路的最大绝对梯度依次为 `8.0465e-4` 与 `5.8305e-4`，均有限且非零。[验收证据](../verification/stage5/22-rdg-local-mix/parity.json) · [云端驱动](../verification/stage5/22-rdg-local-mix/run.sh)

三组在固定 32/8 子集均完成两步，8 个裁块哈希逐一匹配，全部梯度有限。空间组的两步实时权重严格回读后完成 8 图评测，特征增量 RMS 比为 `2.23e-5` 至 `2.71e-5`。该结果验证诊断入口。完整 DIV2K 800/8 归档校验后，正式筛选于 18:36:29（北京时间）在 `/home/ma-user/work/stage5_22_rdg_mix` 开始。[短训审计](../verification/stage5/22-rdg-local-mix/pilot-training.json) · [实时评测验收](../verification/stage5/22-rdg-local-mix/pilot-evaluation.json)

## 正式结果（2026-12-06）

三组各完成 256 步，正式审计确认 256 个批次、1,024 个裁块逐一匹配，全部梯度有限。9 组整图评测在 19:30:28（北京时间）通过审计，设备无计算进程。完整状态和 EMA 留存在云端 `formal/{baseline,channel,spatial}/train`。[训练审计](../verification/stage5/22-rdg-local-mix/training-audit.json) · [评测来源](../verification/stage5/22-rdg-local-mix/evaluation-provenance.json) · [设备状态](../verification/stage5/22-rdg-local-mix/after-npu.log)

| 组别 | EMA Y-PSNR（dB） | EMA SSIM | 实时权重 Y-PSNR（dB） | 实时权重 SSIM |
|---|---:|---:|---:|---:|
| 官方 EMA | 32.073538 | 0.90059943 | — | — |
| 原版续训 | 32.074145 | 0.90063045 | 32.071014 | 0.90075415 |
| 通道混合 | 32.074178 | 0.90063330 | 32.072808 | 0.90077656 |
| 空间混合 | 32.074092 | 0.90063271 | 32.071650 | 0.90076397 |

空间组 EMA 相对原版续训平均低 0.000053 dB，6/8 图改善，中位差为 +0.000051 dB。相对等参数通道组平均低 0.000086 dB，3/8 图改善，移除任意单图后平均仍低 0.000022 至 0.000157 dB。相对官方平均高 0.000555 dB，2/8 图改善。实时权重也落后于通道组 0.001158 dB。空间组未达预定晋级条件。[配对统计及逐一去图结果](../verification/stage5/22-rdg-local-mix/comparison.json)

关闭任一 EMA 支路均改变了 8/8 张量化输出图。空间支路的增量 RMS 平均为输入特征的 `4.65e-5`，启用相对禁用的平均收益约 `9.07e-7` dB。通道支路对应 `2.32e-5` 和 `7.82e-7` dB。两条路径都影响了输出，但在这个插入点、训练长度和种子下，EMA 输出上的直接画质影响很小。该单点候选止于初筛。[逐图禁用诊断](../verification/stage5/22-rdg-local-mix/comparison.csv)
