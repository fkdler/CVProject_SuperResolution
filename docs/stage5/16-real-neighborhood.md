# 16 · 真实邻域训练对照

第 15 轮的裁剪预诊断固定 LR96 输入和窗口对齐。真实邻域相对反射邻域在 32 个 DIV2K 验证裁剪上提高平均 PSNR 0.19514 dB。本轮检验这种上下文差异能否转化为整图画质。 [裁剪预诊断](15-luminance-objective.md#裁剪上下文预诊断)

## 固定设计

对每一个配对训练样本，从同一张图抽取 LR96 与 HR384，并施加相同增强。计算损失时只取预测与真值的中心 HR256。两组的中心 LR64、中心 HR256 和窗口对齐一致。真实邻域组保留原 LR96。反射邻域组提取中心 LR64，再沿每边反射补 16 个 LR 像素，输入也为 LR96。

两组各从官方 EMA 独立起跑，固定 32 张 DIV2K 训练图、128 步、batch 1、ReferenceAdam、学习率 `1e-5`、EMA `0.99` 和 RGB L1。全部 916 个张量可训练，DropPath 关闭。训练使用 Ascend PYNATIVE FP32 的 `matmul`。逐步比较裁剪参数、中心和目标哈希及两个实际输入的哈希，并核对梯度和 EMA 回读。

用两组 EMA 对固定的八张 DIV2K 验证图作全图单视角和 D4 评测，再冻结这两个权重和推理配置，在 Set14 14 张全图上测试。评测采用 FP32 `matmul_chunked`、uint8 量化、BT.601 Y 和 HR 每边裁 4 像素。复用第 12 轮同协议的官方单视角及 D4 结果，并把第 14 轮的四起点结果作为绝对画质参照。审计同一数据清单、逐图内容哈希、权重与协议。

## 复跑

在 ModelArts 持久工作卷创建新运行目录。使用 `python -m tools.study_real_neighborhood --run <目录>`，先按 `reflect`、`real` 顺序执行 `train --arm <组>`。在每个 `--split` 取值下分别执行两次 `evaluate --arm <组> --split <拆分>`，再执行 `audit --split <拆分> --reference-run <第12轮目录> --round14-run <第14轮目录>`。拆分按 `div2k-valid`、`set14` 顺序运行。Set14 评测会校验冻结的权重和验证报告哈希。

## 训练结果

两组的 128 对裁剪位置、增强参数、中心 LR64 与 HR256 哈希逐项一致，128 对外围输入的哈希均不同。每步 916 个 FP32 梯度张量均为有限值，EMA 严格回读逐张量一致。两组的 MindSpore 张量分配峰值均为 13,162,366,464 字节。 [运行环境](../verification/stage5/16-real-neighborhood/environment.json)

| 训练组 | 更新步数 | 训练循环（秒） | 稳态更新中位数（秒） |
|---|---:|---:|---:|
| 反射邻域 | 128 | 488.75 | 1.777 |
| 真实邻域 | 128 | 366.43 | 1.789 |

训练循环含各组的首次编译与参数审计。验证和测试报告保存两组 EMA 与完整训练报告的 SHA-256。 [训练审计与验证汇总](../verification/stage5/16-real-neighborhood/div2k-valid.json)

## DIV2K 八图验证

| 权重 | 单视角 PSNR（dB） | 单视角 SSIM | D4 PSNR（dB） | D4 SSIM |
|---|---:|---:|---:|---:|
| 官方 EMA | **32.07354** | 0.90059943 | **32.14138** | 0.90130508 |
| 反射邻域 | 32.06462 | 0.90042645 | 32.12247 | 0.90102939 |
| 真实邻域 | 32.07192 | **0.90073720** | 32.14110 | **0.90146076** |

真实邻域相对反射邻域的单视角与 D4 PSNR 分别提高 0.00730 和 0.01864 dB，对应 4/8 和 6/8 图提高。相对官方 EMA，真实邻域单视角 PSNR 低 0.00162 dB，D4 低 0.00028 dB。真实邻域 D4 的 SSIM 相对官方提高 0.00015569。按计划冻结两组权重及单视角、D4 两种配置。 [验证汇总](../verification/stage5/16-real-neighborhood/div2k-valid.json) · [冻结记录](../verification/stage5/16-real-neighborhood/freeze.json)

## Set14 十四图测试

| 权重 | 单视角 PSNR（dB） | 单视角 SSIM | D4 PSNR（dB） | D4 SSIM |
|---|---:|---:|---:|---:|
| 官方 EMA | **29.57982569** | 0.80088198 | **29.64014** | 0.80178910 |
| 反射邻域 | 29.57979908 | 0.80070778 | 29.63519 | 0.80152295 |
| 真实邻域 | 29.57509514 | **0.80110470** | 29.63789 | **0.80204000** |

真实邻域加 D4 相对反射邻域提高 0.00270 dB 和 0.00051705 SSIM，有 9/14 图的 PSNR 提高。真实邻域单视角相对反射邻域提高 0.00039692 SSIM，PSNR 下降 0.00470 dB。 [Set14 配对差值](../verification/stage5/16-real-neighborhood/set14.json) · [真实组逐图](../verification/stage5/16-real-neighborhood/set14_real_per_image.csv) · [反射组逐图](../verification/stage5/16-real-neighborhood/set14_reflect_per_image.csv)

相比官方 D4，真实邻域组的 SSIM 增加 0.00025090，PSNR 低 0.00225 dB。真实邻域训练的 SSIM 增益在 DIV2K 和 Set14 的单视角与 D4 中均出现。Set14 的两项绝对最高值仍来自第 14 轮。若重视 SSIM，真实邻域 D4 每图八次前向，距第 14 轮最高 SSIM 只差 0.00002552，该极值使用四十次前向。 [第 14 轮绝对画质参照](14-multi-origin-fusion.md)

## 归档

云端执行时间为北京时间 2026-11-29 02:35:01 至 03:03:38。运行源码包 SHA-256 为 `219e4eb6f4247e84eeb76353e5bc509ef7fb86f489649d2433211046355e6957`。完整日志、配对训练审计和指标归档到 `experiments/16-real-neighborhood/run01/records_run01.tar.gz`，本地与云端 SHA-256 均为 `dc0b5cdf2cde6a90a618cb35ac2f59c98fea154db44d85470de00d66fba48acc`。两份 EMA 及完整训练态保留在云端持久工作卷 `/home/ma-user/work/stage5_20261129_16/run01`。 [退出时 NPU 状态](../verification/stage5/16-real-neighborhood/after_npu.log)

归档下载并校验后，通过 Computer Use 提前关停 Notebook。ModelArts 控制台在北京时间约 03:06 显示「停止」。
