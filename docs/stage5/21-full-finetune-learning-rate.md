# 第 21 轮 · 全量微调学习率对照

改进层级为 L1，训练方式为 M2。两组加载同一份官方 DRCT-L ×4 EMA，更新原版的全部 916 个参数张量。比较较低的学习率能否在相同裁剪和更新预算下，提高单次前向全图画质。官方 EMA 第 0 步提供实际起点。第 18 轮的第 1,000 步原版 EMA 为 32.07249 dB，官方起点为 32.07354 dB。[共同研究范围](research.md) · [历史配对结果](18-head-origins.md#首次正式配对训练2026-11-30)

## 固定对照

| 组别 | 初始学习率 | 更新数 | 评测 |
|---|---:|---:|---|
| A · 官方原版 | — | 0 | 官方 EMA |
| B · 原版续训 | `1e-5` | 1,000 | 第 256、1,000 步实时权重及 EMA |
| C · 较低学习率 | `3e-6` | 1,000 | 第 256、1,000 步实时权重及 EMA |

复用固定的 DIV2K 800/8 拆分、seed 0、LR64 / HR256、batch 4、ReferenceAdam、RGB L1、EMA 0.999、FP32 PYNATIVE 及等价卷积。两组使用第 256 步作为同一恢复边界，逐步核对样本与批次哈希，记录跨进程恢复时随机 DropPath 流的既有局限。本轮在一张卡上依次执行。训练用 `matmul`，整图评测统一用 `matmul_chunked`、单次前向、uint8 Y/裁 4。

第 1,000 步 EMA 为主要比较点，第 256 步与两份实时权重用于解释学习轨迹。报告 C−B、两组相对 A 的逐图差、均值、中位数、改善图数和 SSIM，并保存权重与数据哈希。若收益接近零或集中于单图，按未取得稳定收益记录。Set14 保留用于后续配置冻结后的测试。

## 状态

方案已固定。单卡驱动按两个共同边界执行，完整检查点存入持久工作盘。实时与 EMA 全图评测使用同一入口，并核对两份权重来自同一步训练。归档与汇总分别由云端驱动和配对审计生成。[对照配置](../../configs/stage5_21_lr_control.json) · [低学习率配置](../../configs/stage5_21_lr_lower.json) · [云端驱动](../verification/stage5/21-full-finetune-learning-rate/run.sh) · [配对审计](../../tools/audit_learning_rate.py)

2026-12-01，现有 `notebook-2604` 实测为单张 32 GiB Ascend 910B4，预置 Python 3.11.10、MindSpore 2.7.2 和 CANN 8.5.2。两组在已有 DIV2K 32/8 拆分上各完成两步，2 个批次和 8 个增强样本指纹逐一相同，每步 916 个梯度张量有限。对照组的第 2 步实时权重严格回读并通过全部 8 图评测。这些记录用于确认两条训练路径和实时权重评测入口。[短验收](../verification/stage5/21-full-finetune-learning-rate/pilot.json)

正式数据恢复后，将 808 张 HR 与 808 张 LR 逐文件对照已有清单，两类均通过 SHA-256 校验。Notebook 重启后发现启动脚本写入了无效的数据就绪标记，上一轮正式训练未运行。重新核对数据清单、官方 EMA 与两组配置后修正标记，于 2026-12-02 00:11:28（北京时间）启动正式任务，并确认对照组实际写出更新记录。检查点保存在 `/home/ma-user/work/stage5_21_learning_rate_20261201` 下的对应组别与步数目录。[数据恢复校验](../verification/stage5/21-full-finetune-learning-rate/recovery.log) · [正式输入哈希](../verification/stage5/21-full-finetune-learning-rate/input-sha256.txt) · [云端启动时间](../verification/stage5/21-full-finetune-learning-rate/started.txt)

00:40（北京时间），两组均已保存第 256 步完整训练状态与 EMA。每组更新 27,580,719 个参数，现场审计通过 256 个配对批次与 1,024 个裁块，确认每步 916 个梯度张量有限。两份训练报告记录的下一批输入摘要相同。[256 步训练审计](../verification/stage5/21-full-finetune-learning-rate/training-256.json)

## 训练完成与评测暂停（2026-12-02）

01:53:55（北京时间），两组的第 1,000 步训练状态及 EMA 均已存盘，单卡串行从启动到转入评测用时 1 小时 42 分 27 秒。两个进程各从第 256 步恢复了 3,667 项状态，续训首批输入和保存时记录的预期下一批一致。合计 1,000 个配对批次与 4,000 个增强裁块的哈希逐一相同，全部 916 个梯度张量在每步均有限。[1,000 步续训审计](../verification/stage5/21-full-finetune-learning-rate/training-1000.json)

官方零步基线完成 8 图整图评测，平均 Y-PSNR 为 32.07353762 dB，SSIM 为 0.9005994313。最后一次成功的状态读取记录到第 256 步低学习率组实时权重评测已开始。随后用户手动关闭 Notebook，SSH 连接关闭，训练组画质结果尚未回收，1,000 步 EMA 的主要对照尚无结论。[已回收的评测证据](../verification/stage5/21-full-finetune-learning-rate/evaluation-provenance.json) · [关闭前状态](../verification/stage5/21-full-finetune-learning-rate/last-observed-status.txt)

## 正式结果（2026-12-06）

重启后复用已完成的官方基线和第 256 步的四组结果。从 16:52:49 至 16:59:19（北京时间）补齐第 1,000 步的四组评测。9 份评测报告共含 72 条逐图记录。配对审计核对了采样、恢复状态、权重来源、环境、数据和评测协议，退出码为 0。评测结束时 NPU 无计算进程。[事件记录](../verification/stage5/21-full-finetune-learning-rate/events.log) · [评测来源](../verification/stage5/21-full-finetune-learning-rate/evaluation-provenance.json) · [设备状态](../verification/stage5/21-full-finetune-learning-rate/after-npu.log)

| 检查点 | `1e-5` Y-PSNR | `3e-6` Y-PSNR | `3e-6` 相对 `1e-5` | 改善图数 |
|---|---:|---:|---:|---:|
| 第 256 步 EMA | 32.074407 | 32.074098 | −0.000310 dB | 2/8 |
| 第 256 步实时权重 | 32.065201 | 32.071545 | +0.006343 dB | 5/8 |
| 第 1,000 步 EMA | 32.072429 | 32.073584 | +0.001155 dB | 5/8 |
| 第 1,000 步实时权重 | 32.064072 | 32.070088 | +0.006016 dB | 6/8 |

主要比较点上，`3e-6` EMA 比 `1e-5` EMA 高 0.001155 dB，中位数高 0.000868 dB。相对官方 EMA 的 32.073538 dB，`3e-6` 仅高 0.000047 dB，只有 2/8 图改善。0892 单图增加 0.018832 dB，移除此图后其余 7 图平均下降约 0.002636 dB。两组最终 EMA 的 SSIM 均约为 0.900705，官方为 0.900599。按本轮预先约定，结果未达到相对官方 EMA 的稳定画质增益。结论范围为固定种子的 DIV2K 8 图，本轮只使用该验证集。[完整统计](../verification/stage5/21-full-finetune-learning-rate/comparison.json) · [逐图对照](../verification/stage5/21-full-finetune-learning-rate/comparison.csv)

## Notebook 迁移备份

本地 `D:\CV_Project\experiments\stage5-21-transfer` 保存了三份归档。各归档的 SHA-256 与云端源文件一致，本地也逐一核对了四份训练状态、四份配套 EMA、官方 EMA 和 DIV2K 的 1,616 个 PNG。评测归档包含九份完整报告及各自的逐图指标。[归档校验和](../verification/stage5/21-full-finetune-learning-rate/migration-sha256.txt)

| 归档 | 内容 |
|---|---|
| `round21-checkpoints.tar` | 两组第 256 和 1,000 步的模型及优化器状态、配套 EMA、官方 EMA、训练报告与日志、原运行源码包和 `run.sh` |
| `div2k-800-8.tar` | 本轮固定的 800 张训练图、8 张验证图及每张图的 LR/HR 配对文件和清单 |
| `round21-results.tar` | 九组评测报告、逐图 CSV、配对审计、运行时序与设备记录 |

如需在新 Notebook 复验本轮，将三个 tar 文件及校验和清单复制到 `/home/ma-user/work` 下的同一个实验目录。先验证归档，再按下列顺序恢复源码、权重、数据和评测目录。

```bash
sha256sum -c migration-sha256.txt
tar -xf round21-checkpoints.tar source.tar
tar -xf source.tar
tar -xf round21-checkpoints.tar
tar -xf div2k-800-8.tar
tar -xf round21-results.tar
```
