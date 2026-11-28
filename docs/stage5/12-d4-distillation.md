# 12 · D4 教师蒸馏的整网微调对照

## 目标与实验设计

这一轮以论文测试集上的绝对画质为目标。第 02 轮的官方 EMA 加等权 D4 是现有 Set14 最高平均 PSNR 的设置。本轮检验冻结的 D4 教师是否能帮助学生在同样的微调预算下提高单次前向画质，以及在学生端继续使用 D4 时能否提高绝对指标。测试先用项目已核验的 Set14 ×4。 [官方 D4 结果](02-geometric-self-ensemble.md)

- 两组从同一份官方转换 EMA 独立起跑，均训练 DRCT-L 全部 916 个参数张量。固定 DIV2K 的 32 张训练图、128 次更新、batch 1、LR64 增强裁剪、ReferenceAdam、学习率 `1e-5`、EMA `0.99`。两组关闭 DropPath，控制同一步的随机差异。
- HR 微调使用 RGB L1。蒸馏保持同样的 HR L1，并加上系数为 0.25 的 RGB 教师 L1。教师使用冻结的官方 EMA，对每个已经采样和增强的 LR 裁剪做八视角逆变换及 FP32 平均。保存未裁剪、未量化的预测，训练时逐步核对 LR/HR 配对和缓存哈希。
- 全图验证使用固定的八张 DIV2K 验证图，比较官方 EMA、HR 微调、D4 蒸馏。每组同时记录单视角和等权 D4 的 Y／裁 4 PSNR、SSIM，三个权重都用同一评测入口。先按 DIV2K 的 D4 平均 PSNR 排序，再冻结三个预定权重及评测设置，完成 Set14 全量对照。测试结果用于报告各组绝对指标和配对差值。
- 主要判据是蒸馏加 D4 是否超过同轮官方 D4 及 HR 微调加 D4。单视角的差值用于衡量蒸馏本身的收益。记录逐图增益、同样本检查、梯度有限性、EMA 严格回读及各环节耗时。

## 运行

ModelArts 的训练使用已验证的 FP32 `matmul`，教师和完整图像评测使用 `matmul_chunked`。运行目录须位于持久卷。每个训练和评测分组开独立进程。

```bash
. /usr/local/Ascend/cann-8.5.2/set_env.sh
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
run="$PWD/experiments/12-d4-distillation/run01"
mkdir -p "$run"
python -u -m tools.study_d4_distillation --run "$run" teacher
for arm in hr distilled; do
    python -u -m tools.study_d4_distillation --run "$run" train --arm "$arm"
done
for split in div2k-valid set14; do
    for arm in official hr distilled; do
        python -u -m tools.study_d4_distillation --run "$run" evaluate --split "$split" --arm "$arm"
    done
    python -u -m tools.study_d4_distillation --run "$run" audit --split "$split"
done
```

## 训练与 DIV2K 验证

在 ModelArts Ascend 910B4、MindSpore 2.7.2、CANN 8.5.2 上完成训练。生成 128 个教师目标使用了 1,024 次前向，目标生成循环耗时 253.74 秒。两组各完成 128 次更新，逐步的 LR/HR 批次哈希完全一致，916 个 FP32 梯度张量在每一步均有限，两份 EMA 均通过逐张量严格回读。HR 组和蒸馏组的训练循环实际耗时分别为 443.63 和 305.97 秒，稳态更新中位耗时分别为 1.430 和 1.427 秒。循环耗时包含各自的首次编译与参数审计。 [运行环境](../verification/stage5/12-d4-distillation/environment.json)

| DIV2K 验证 8 图 | 单视角 PSNR（dB） | 单视角 SSIM | 八视角 D4 PSNR（dB） | 八视角 D4 SSIM |
|---|---:|---:|---:|---:|
| 官方 EMA | 32.07354 | 0.90059943 | 32.14138 | 0.90130508 |
| HR 微调 | 32.07253 | 0.90070681 | 32.14119 | 0.90142465 |
| D4 教师蒸馏 | 32.07123 | 0.90054311 | 32.13338 | 0.90119224 |

蒸馏相对仅用 HR 的微调平均降低 0.00130 dB（单视角）和 0.00781 dB（加 D4）。在加 D4 的相同口径下，蒸馏模型的八张验证图 PSNR 全部低于官方 EMA。验证集的最高 PSNR 仍由官方 EMA 加 D4 取得。三个预定权重同时冻结到 Set14。 [DIV2K 配对差值](../verification/stage5/12-d4-distillation/div2k-valid.json) · [冻结记录](../verification/stage5/12-d4-distillation/freeze.json)

## Set14 冻结测试

| Set14 测试 14 图 | 单视角 PSNR（dB） | 单视角 SSIM | 八视角 D4 PSNR（dB） | 八视角 D4 SSIM |
|---|---:|---:|---:|---:|
| 官方 EMA | 29.57983 | 0.80088198 | **29.64014** | 0.80178910 |
| HR 微调 | 29.57577 | 0.80106669 | 29.63758 | **0.80198607** |
| D4 教师蒸馏 | 29.57876 | 0.80084121 | 29.63582 | 0.80168955 |

- **单视角蒸馏效果**。蒸馏比 HR 微调高 0.00299 dB，14 张中有 9 张提高，平均 SSIM 下降 0.00022548。相比官方单视角，蒸馏仍低 0.00106 dB，SSIM 低 0.00004077。
- **绝对 PSNR**。蒸馏加 D4 比 HR 微调加 D4 低 0.00177 dB，比官方加 D4 低 0.00432 dB。相比官方 D4，14 张图中只有 1 张提高。这轮蒸馏未提高绝对 PSNR。
- **绝对 SSIM**。HR 微调加 D4 比官方加 D4 提高 0.00019697 SSIM，PSNR 下降 0.00256 dB。蒸馏加 D4 的两项均低于 HR 微调加 D4。这些差值对应固定的 32 张训练图、单种子、128 步和同一个教师损失系数。

两个测试口径的官方模型均在 DIV2K 和 Set14 完全复现第 10 轮的逐图 PSNR 与 SSIM。两个训练组、教师缓存和第 10 轮的 128 个裁剪哈希一致。Set14 的排名只用于报告，同时保留在 DIV2K 冻结时选出的官方 D4。 [Set14 配对差值](../verification/stage5/12-d4-distillation/set14.json) · [132 条逐图记录](../verification/stage5/12-d4-distillation/per_image.csv) · [历史对照审计](../verification/stage5/12-d4-distillation/verification.json)

## 归档

2026-11-28 的云端实验窗口为 17:37:22 至 18:15:22（北京时间），共 38 分钟。Notebook 通过 Computer Use 启动，沿用界面的一小时自动停止设置。实验结束后确认 NPU 无运行进程。 [NPU 退出状态](../verification/stage5/12-d4-distillation/after_npu.log)

运行源码包的 SHA-256 为 `5ac59417ffce10a1c629107a889b493481c640fc23030c77f7479eb9479958ae`。完整报告、日志和运行脚本位于 `experiments/12-d4-distillation/run01/records_run01.tar.gz`，SHA-256 为 `a6b2b6e02d92af90795b50bb566ad0af355ae968bc11f960180b9aeb6d73dae4`。两份最终 EMA 分别备份在本地的 `train_hr/` 和 `train_distilled/`，均核对 SHA-256。完整训练态和教师缓存留在云端持久卷 `/home/ma-user/work/stage5_20261128_12/run01`。
