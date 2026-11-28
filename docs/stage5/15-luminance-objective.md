# 15 · 亮度重建损失短训对照

第 12 轮的 RGB L1 微调提高了 D4 的 Set14 SSIM，PSNR 低于官方 EMA。该轮的 D4 教师蒸馏也未提高绝对 PSNR。本轮测试加入与发布协议同通道的亮度重建项，检查短训能否同时提高单次前向与 D4 的画质。 [第 12 轮记录](12-d4-distillation.md)

## 固定设计

从相同的官方 EMA 独立起跑，沿用第 12 轮的完整 DRCT-L、128 步、batch 1、LR64 裁剪、学习率 `1e-5`、ReferenceAdam 和 EMA `0.99`。关闭 DropPath，并逐步核对 128 个 LR/HR 批次哈希。比较既有官方 EMA、第 12 轮的 RGB L1 对照和本轮亮度损失。三份权重的评测使用同一 FP32 分块后端和逐图数据清单。

训练目标为全裁剪 RGB L1 加 `0.25×sqrt(mean(ΔY²)+10⁻⁶)`。其中 `ΔY` 用 BT.601 系数将 RGB 残差映射到归一化亮度，每边舍去 4 HR 像素。亮度项使用连续 FP32，以便计算梯度。RGB L1 约束全部颜色通道。系数和裁剪规格在运行前固定。

候选训练检查更新步数、梯度有限性和 EMA 精确回读。DIV2K 八张全图分别评测原图方向与等权 D4，再冻结这两种推理配置及权重，按相同协议做 Set14 14 图测试。对照直接使用第 12 轮的逐图结果，复核数据哈希、权重、D4 视角和评价协议。主指标采用 uint8 量化、BT.601 Y、HR 每边裁 4 像素。

## 复跑

在 ModelArts 上使用 `tools.study_luminance_objective` 依次执行 `train`、`div2k-valid` 与 `set14`。三个子命令均需 `--run` 指向同一个新运行目录，并用 `--reference-run` 指向第 12 轮保存的训练和逐图报告。Set14 评测会校验冻结时的权重和验证报告哈希。

## 训练报告

在 Ascend 910B4 完成 128 步训练，128 个批次哈希逐步与 RGB L1 对照一致。每步 916 个梯度张量均为有限值，EMA 通过精确回读。含首次编译和参数审计的训练循环用时 439.16 秒，稳态更新中位耗时 1.445 秒。EMA SHA-256 为 `feb1aa86e71608b705293da842824d3b27bc96d2e7e38a1c7f7b04db3bb6f3e3`。 [训练报告](../verification/stage5/15-luminance-objective/training.json)

## DIV2K 八图验证

| 权重 | 单视角 PSNR（dB） | 单视角 SSIM | D4 PSNR（dB） | D4 SSIM |
|---|---:|---:|---:|---:|
| 官方 EMA | **32.07354** | 0.90059943 | **32.14138** | 0.90130508 |
| 第 12 轮 RGB L1 | 32.07253 | **0.90070681** | 32.14119 | **0.90142465** |
| RGB L1 + 亮度项 | 32.07258 | 0.90066849 | 32.14033 | 0.90137722 |

亮度项的单视角 PSNR 与 RGB L1 相差约 +0.00005 dB，D4 PSNR 低 0.00086 dB。两种推理配置的 SSIM 都介于官方与 RGB L1 之间。按固定设计将同一份 EMA 的单视角与 D4 一并冻结。 [验证对照](../verification/stage5/15-luminance-objective/div2k-valid.json) · [冻结记录](../verification/stage5/15-luminance-objective/freeze.json)

## Set14 十四图测试

| 权重 | 单视角 PSNR（dB） | 单视角 SSIM | D4 PSNR（dB） | D4 SSIM |
|---|---:|---:|---:|---:|
| 官方 EMA | **29.57983** | 0.80088198 | **29.64014** | 0.80178910 |
| 第 12 轮 RGB L1 | 29.57577 | **0.80106669** | 29.63758 | **0.80198607** |
| RGB L1 + 亮度项 | 29.57758 | 0.80101057 | 29.63846 | 0.80192870 |

相对 RGB L1 微调，亮度项单视角和 D4 的 PSNR 分别提高 0.00181 dB 和 0.00088 dB，分别有 11/14 和 9/14 图提高。相对官方 EMA，两组 PSNR 分别低 0.00225 dB 和 0.00167 dB。两组 SSIM 均比官方高、比 RGB L1 微调低。候选也低于第 14 轮的绝对画质最高值。 [Set14 配对对照](../verification/stage5/15-luminance-objective/set14.json) · [逐图指标](../verification/stage5/15-luminance-objective/set14_per_image.csv) · [第 14 轮记录](14-multi-origin-fusion.md)

本轮结论适用于固定的 128 步和一个亮度项系数。增加亮度项改变了短训模型的重建误差，四个绝对指标的最高值仍来自已有两个对照。 [第 12 轮配对实验](12-d4-distillation.md)

## 裁剪上下文预诊断

在同一 Notebook 用官方 EMA 做单视角推理。每张 DIV2K 验证图取 4 个固定位置，共 32 个中心 LR64 裁剪。比较仅输入中心裁剪、增加 16 像素反射邻域、增加等宽真实邻域。后两组均为 LR96 输入，中心裁剪相对窗口网格的起点保持一致。三组均在同一个中心 HR256 上评测。Y/裁 32 是去掉更多外缘后的诊断口径。

| 上下文 | Y/裁 4 PSNR（dB） | Y/裁 4 SSIM | Y/裁 32 PSNR（dB） | Y/裁 32 SSIM |
|---|---:|---:|---:|---:|
| 仅中心 LR64 | 34.61907 | 0.89392490 | 35.22832 | 0.89767506 |
| LR96 反射邻域 | 34.50724 | 0.89304077 | 35.21192 | 0.89754740 |
| LR96 真实邻域 | **34.70239** | **0.89461314** | **35.24763** | **0.89788633** |

按主协议，真实邻域比等尺寸反射补边高 0.19514 dB，31/32 个裁剪提高。比只输入中心高 0.08332 dB，27/32 个裁剪提高。裁 32 后两个差值分别为 +0.03572 和 +0.01931 dB。可用 `python -m tools.probe_crop_context <新运行目录>` 复跑。 [逐裁剪结果](../verification/stage5/15-luminance-objective/context_probe.json)

下一轮优先测试上下文能否转化为整图画质。让两组输入同为 LR96，分别使用真实邻域和反射邻域，只监督同一中心 HR256，固定窗口对齐、初始权重、RGB L1、采样和训练步数。这样可以直接比较外围像素的来源。SwinIR 曾在 ×2 场景消融训练裁剪大小，此处仍以 DRCT-L ×4 的整图验证结果为准。 [SwinIR 图 3(d)](https://openaccess.thecvf.com/content/ICCV2021W/AIM/papers/Liang_SwinIR_Image_Restoration_Using_Swin_Transformer_ICCVW_2021_paper.pdf)

## 归档

短训及全图执行时间为北京时间 2026-11-29 00:38:31 至 00:52:41。运行源码包 SHA-256 为 `4f6e6f40bceab596a2cf2ec57a054baf363e2d17883176019df7b9bb7bce65ed`。短训和全图的完整日志保存在 `experiments/15-luminance-objective/run01/records_run01.tar.gz`，本地与云端 SHA-256 均为 `3aae2fcfe15cd1fca759a4114b64184dda3f602942029bdb98c872bdf6bdde66`。EMA 和完整训练状态留在云端持久工作卷 `/home/ma-user/work/stage5_20261129_15/run01/train_luminance`。上下文预诊断随后运行，报告 SHA-256 为 `6256238c7bd1d11e3d41c08245ecf8a624c982bceb94d03283b965204cc4ae41`，本地与云端一致。 [全图评测退出时 NPU 状态](../verification/stage5/15-luminance-objective/after_npu.log)

Notebook 通过 Computer Use 启动，并保留一小时自动停止。归档下载完成后 NPU 空闲。到期后两次新建 SSH 连接均由对端关闭，检查时间为北京时间 01:15:08 和 01:16:05。控制台的最终状态复核受 Computer Use 的 URL 自动校验阻断，SSH 检查记录留在本地实验目录。
