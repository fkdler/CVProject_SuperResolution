# Stage5 改进与消融总览

结题补测片 4 完成 Set14、Urban100 窗口边界误差诊断，以及第 11,000 步 DRCT-L-F-Small 的 Set14 冻结补测与展示图组 D。[窗口诊断](19-high-frequency-residual.md#结题补测-o3--set14-与-urban1002026-12-11) · [FIPER 补测](23-fiper/final-set14-11000.md)

第 26 轮臂 A 单臂续至第 1536 步。按历史八图锁定 EMA 后，在五套基准完成 243 图单次前向。Urban100 相对官单、A-512 各有 90/100 图改善，平均 PSNR 分别提高 0.00997、0.00313 dB。[冻结五基准结果](26-lsdir-out-of-sample-plan.md#五基准固定权重一次性评测)

结题补测片 2 与片 3 完成官权的四起点 32×，包括四个完整基准及三张 Set14 展示图。[四卡实测与展示图](../Presentation&Report/final_report.md#表-22-五大基准推理帕累托前沿与正交四起点旗舰全量实测官方-ema)

结题补测片 1 已验收五基准的官方 1×／2×／3×／4×／8× 与第 26 轮 A/B 实时权重。[片 1 实测与逐图索引](../Presentation&Report/final_report.md#五全项目五大基准核心总成绩单一键查数主表)

全部优化及结构实验均归入 Stage5，后续按本目录续记。所有实验直接使用或继承官方 DRCT-L ×4 EMA。阶段范围限于基于官方参数的推理优化与微调，排除全量从零训练和完全不用官方参数的实验。M2 全量微调从官方权重起步并更新全部参数。[研究层级、权重利用与对照原则](research.md) · [阶段性机理复盘与收官总结](synthesis-and-next-directions.md) · [结题实测总汇](../Presentation&Report/final_report.md) · [结题补测计划存档](../Presentation&Report/final_report_plan.md)

[第 24 轮 · RGB MSE 收尾短筛](24-l2-finishing-probe.md)完成全网 L1／MSE 各 500 步，MSE EMA 与 L1 EMA 基本持平，未过八图门槛。第 22 轮单点空间支路未通过初筛。第 21 轮第 1,000 步的低学习率 EMA 与官方 EMA 平均 PSNR 基本持平。归档内的脚本、配置文件名、云端目录和运行标识沿用执行时名称，以保留证据和复跑依据。

已完成原版短训基线、01–20 轮实验及原有 21 个固定条件的 Set14 补测。第 14 轮官方四起点在 Set14 达到 **29.65427 dB / 0.80201529**，PSNR 最高。第 17 轮真实邻域双权重融合达到 **29.65079 dB / 0.80209489**，SSIM 最高。两组均先在 DIV2K 验证，再冻结到 Set14。[Set14 补测](set14-frozen-comparison.md) · [四起点归一化](14-multi-origin-fusion.md) · [等预算融合替换](17-neighborhood-fusion.md)

FIPER 从第 23 轮残差首筛延伸到直接重建和入口投影局部解冻。第 10000 步，继续蒸馏的两头 EMA 均逐图领先真实 HR 对照，最佳为 31.73087 dB，距历史八图上的官方基线 0.34267 dB。[FIPER 研究索引](23-fiper.md) · [DAT、HAT 与 FIPER 路线图](dat-hat-fiper-roadmap.md)

## 方法与证据索引

| 轮次与方法 | 验证进度 | 汇总证据 |
|---|---|---|
| [原版对照基线](../experiment_baseline.md) | 32+32 步训练、跨进程恢复、EMA 导出、全图评测和测速通过端到端验收 | [验收 JSON](../verification/experiment_baseline/acceptance.json) |
| [01 · 按行分块卷积](01-matmul-row-chunks.md) | 推理输出、DIV2K 画质容差、内存和延迟均达标 | [验收 JSON](../verification/stage5/01-matmul-row-chunks/acceptance.json) |
| [02 · 几何自集成](02-geometric-self-ensemble.md) | 两视角完成 DIV2K 消融。等权 D4 通过 DIV2K 筛选和冻结后的 Set14 测试 | [DIV2K](../verification/stage5/02-geometric-self-ensemble/div2k-valid_acceptance.json) · [Set14](../verification/stage5/02-geometric-self-ensemble/set14_acceptance.json) |
| [03 · ViT 式 patch token 重建分支](03-vit-patch-adapter.md) | 局部和全局注意力均完成短训及 DIV2K 全图评测，候选未达门槛 | [验收 JSON](../verification/stage5/03-vit-patch-adapter/div2k-valid_acceptance.json) |
| [04 · bicubic 退化一致性回投影](04-bicubic-back-projection.md) | 三种回投影降低再降采样误差，均未达到 DIV2K 画质门槛 | [验收 JSON](../verification/stage5/04-bicubic-back-projection/div2k-valid_acceptance.json) |
| [05 · Swin 窗口起点自集成](05-window-phase-ensemble.md) | 五组全图对照完成，双起点 D4 的增量低于预设门槛 | [五组汇总](../verification/stage5/05-window-phase-ensemble/div2k-valid_summary.json) |
| [06 · 末层亮度残差校准](06-luminance-readout-calibration.md) | 逐点和 3×3 邻域校准均完成拟合与全图评测，均未达门槛 | [拟合报告](../verification/stage5/06-luminance-readout-calibration/fit.json) · [验收 JSON](../verification/stage5/06-luminance-readout-calibration/div2k-valid_acceptance.json) |
| [07 · 跨 RDG 历史特征融合](07-cross-rdg-history-fusion.md) | 静态与逐位置动态融合均完成短训和全图评测，均未达门槛 | [验收 JSON](../verification/stage5/07-cross-rdg-history-fusion/div2k-valid_acceptance.json) |
| [08 · 逐位置纹理检索](08-pointwise-texture-retrieval.md) | 局部与跨窗检索均完成短训和全图评测，均未达门槛 | [验收 JSON](../verification/stage5/08-pointwise-texture-retrieval/div2k-valid_acceptance.json) |
| [09 · 亚像素相位加权 D4](09-subpixel-phase-fusion.md) | 全局权重和相位权重完成留出裁剪预实验，结束于全图验证前 | [预实验汇总](../verification/stage5/09-subpixel-phase-fusion/pilot_summary.json) |
| [10 · 等权 D4 的两视角与四视角子集](10-d4-view-budget.md) | 四旋转通过 DIV2K 验证并冻结到 Set14，用四次前向保留约 91% 的 D4 增益 | [DIV2K](../verification/stage5/10-d4-view-budget/div2k-valid_report.json) · [Set14](../verification/stage5/10-d4-view-budget/set14_report.json) |
| [11 · 预测分歧与两至四视角切换](11-d4-early-exit.md) | 自适应未达门槛，固定 0°、180°、逆时针 90° 通过 DIV2K 验证并完成 Set14 冻结测试和独立稳态测速 | [DIV2K](../verification/stage5/11-d4-early-exit/validation.json) · [Set14](../verification/stage5/11-d4-early-exit/set14_report.json) · [测速](../verification/stage5/11-d4-early-exit/followup_audit.json) |
| [12 · D4 教师蒸馏的整网微调对照](12-d4-distillation.md) | 两组 128 步配对微调及冻结测试完成。官方 D4 保持最高 PSNR，HR 微调加 D4 提高 SSIM | [DIV2K](../verification/stage5/12-d4-distillation/div2k-valid.json) · [Set14](../verification/stage5/12-d4-distillation/set14.json) |
| [13 · 内区窗口融合与双权重预测融合](13-region-fusion.md) | 官方渐变刷新 Set14 PSNR，双权重渐变刷新 SSIM，两组分别通过 DIV2K 冻结 | [DIV2K](../verification/stage5/13-region-fusion/div2k-valid.json) · [Set14](../verification/stage5/13-region-fusion/set14.json) |
| [14 · 正交窗口起点与按轴渐变](14-multi-origin-fusion.md) | 九个新配置及四个对照完成 DIV2K 评测。冻结的四起点归一化和双权重归一化分别刷新 Set14 PSNR 和 SSIM | [DIV2K](../verification/stage5/14-multi-origin-fusion/div2k-valid.json) · [Set14](../verification/stage5/14-multi-origin-fusion/set14.json) |
| [15 · 亮度重建损失短训对照](15-luminance-objective.md) | 128 步配对训练及冻结测试完成。Set14 PSNR 高于同预算 RGB L1 对照，低于官方 EMA | [训练](../verification/stage5/15-luminance-objective/training.json) · [DIV2K](../verification/stage5/15-luminance-objective/div2k-valid.json) · [Set14](../verification/stage5/15-luminance-objective/set14.json) |
| [16 · 真实邻域训练对照](16-real-neighborhood.md) | 固定 LR96 与中心 HR256 的两组 128 步训练完成。真实邻域 D4 提高 Set14 SSIM，PSNR 低于官方 D4 | [DIV2K](../verification/stage5/16-real-neighborhood/div2k-valid.json) · [Set14](../verification/stage5/16-real-neighborhood/set14.json) |
| [17 · 等预算的邻域权重融合替换](17-neighborhood-fusion.md) | 新旧融合均为每图 40 次前向。真实邻域融合刷新 Set14 SSIM，14/14 图高于同预算旧融合 | [DIV2K](../verification/stage5/17-neighborhood-fusion/div2k-valid.json) · [Set14](../verification/stage5/17-neighborhood-fusion/set14.json) |
| [18 · 同层注意力头使用两个窗口起点](18-head-origins.md) | 候选的第 0 步已下降 0.15552 dB，1,000 步后仍弱于同预算原版 | [零步诊断](../verification/stage5/18-head-origins/step0) · [正式配对](../verification/stage5/18-head-origins/formal-1000) |
| [19 · 高频残差支路](19-high-frequency-residual.md) | 256 步后三组无一致的高频收益 | [三组汇总](../verification/stage5/19-high-frequency-residual/comparison.json) |
| [20 · 单处重叠跨窗注意力](20-single-overlap-attention.md) | 256 步后跨窗仅改善同窗对照的 3/8 图 | [三组汇总](../verification/stage5/20-single-overlap-attention/screen-256/comparison.json) |
| [21 · 全量微调学习率对照](21-full-finetune-learning-rate.md) | 两组各 1,000 步，9 组整图评测通过配对审计 | [比较摘要](../verification/stage5/21-full-finetune-learning-rate/comparison.json) · [逐图对照](../verification/stage5/21-full-finetune-learning-rate/comparison.csv) |
| [22 · RDG 组内局部特征混合](22-rdg-local-mix.md) | 三组各 256 步，空间组未通过配对初筛 | [统计](../verification/stage5/22-rdg-local-mix/comparison.json) · [逐图干预](../verification/stage5/22-rdg-local-mix/comparison.csv) |
| [24 · RGB MSE 收尾短筛](24-l2-finishing-probe.md) | 两臂各 500 步，MSE EMA 未通过双对照门槛 | [汇总](../verification/stage5/24-l2-finishing-probe/comparison.json) · [逐图差值](../verification/stage5/24-l2-finishing-probe/comparison.csv) |
| [25 · 整图几何自蒸馏](25-full-image-distillation-plan.md) | 200 图上两臂各 256 步，最佳混合权重与官方基本持平，未过门槛 | [第三片实测](25-full-image-distillation-plan.md#第三片实测2026-12-10) · [逐图结果](../verification/stage5/25-full-image-distillation/slice3-per-image.csv) |
| [26 · LSDIR 样本外高清数据与大视野精修](26-lsdir-out-of-sample-plan.md) | 已完成 1,200 图 MATLAB 逐码对齐配对及 LR96 batch 4 双臂各 512 步微调；B 臂相对官权 +0.00618 dB（7/8 涨、SSIM 高于官方），未达预设双对照门槛收尾于 512 步 | [末点实测](26-lsdir-out-of-sample-plan.md#第-512-步末点评测) · [逐图指标](../verification/stage5/26-lsdir-out-of-sample/step512-per-image.csv) |
| [Set14 已有方案补测](set14-frozen-comparison.md) | 21 个固定条件均完成 14 张全图评测，历史单视角与 D4 逐图一致 | [汇总 JSON](../verification/stage5/set14-frozen-comparison/summary.json) · [逐图 CSV](../verification/stage5/set14-frozen-comparison/per_image.csv) |

## 共用基线与评测口径

整网结果来自 ModelArts 上的 Ascend 910B4、MindSpore 2.7.2、CANN 8.5.2，采用 PYNATIVE FP32 并关闭 HF32。各轮以官方 `params_ema` 转换权重为起点。全图画质采用 uint8 量化、BT.601 Y、HR 每边裁 4 像素，按图等权平均。早期短测使用 DIV2K 32 张训练图和 8 张验证图。第 18 轮和第 21 轮的正式训练使用完整的 800 张训练图和相同的 8 张验证图。Set14 用于固定方案的测试和补测。各轮增量以同轮对照为参照。第 09 轮的原始预实验采用训练拆分的裁剪和连续亮度指标。[短测拆分](../../configs/div2k_baseline_selection.json) · [正式拆分](../../configs/div2k_stage6_formal_selection.json) · [Stage3 基线](../verification/stage3.md)

表中约 32 dB 的全图 PSNR 对应 DIV2K 八图均值，约 29.6 dB 对应 Set14 十四图均值。比较增量时使用同一数据集和评测协议。

| 原版短训对照（DIV2K 验证 8 图） | 平均 PSNR（dB） | 平均 SSIM |
|---|---:|---:|
| 官方转换 EMA | 32.07353679 | 0.90059943 |
| 原版第 64 步 EMA | 32.07347715 | 0.90061232 |

完整训练状态跨进程恢复，下一批次哈希一致，64 步的 916 个梯度张量均有限。原版官方 EMA 的 LR 64×64 和 256×256 稳态 p50 实测分别为 265.24 ms 和 1,233.42 ms，每档预热 5 次后计时 20 次。64 步结果为训练流程与短跑画质提供参照，完整训练的收敛仍待验证。 [原版对照基线](../experiment_baseline.md)

## 01 · 按行分块卷积

`matmul_chunked` 按输出行展开 3×3 卷积，保持原 OIHW 权重。以下每档在同轮比较两个后端，batch 1，预热 5 次后各取 20 次同步前向。GB 为十进制的 MindSpore 张量分配峰值。

| LR 尺寸 | p50 原版 → 分块（ms） | p95 原版 → 分块（ms） | 张量分配峰值原版 → 分块（GB） | 峰值降幅 |
|---|---:|---:|---:|---:|
| 64×64 | 224.41 → 222.32 | 238.82 → 236.42 | 0.56 → 0.56 | 未触发分块 |
| 256×256 | 1,234.41 → 1,231.76 | 1,254.67 → 1,241.18 | 5.51 → 1.76 | 68.05% |
| 480×512 | 4,236.64 → 4,223.33 | 4,242.87 → 4,231.34 | 20.33 → 5.48 | 73.04% |

三档整网输出均通过 `atol=rtol=1e-4`。原版与分块的 DIV2K 八图均值分别为 32.07353679 / 0.9005994267 和 32.07353762 / 0.9005994313，最大逐图差为 1.16e-5 dB PSNR 和 1.09e-7 SSIM。两档触发分块的 p50 差均在 0.32% 内。PYNATIVE 与 GRAPH O0 各通过三项卷积组件测试，涵盖输出与输入梯度。完整 GRAPH 推理、训练内存与更大输入仍待实测。评测和测速可显式使用 `--conv-backend matmul_chunked`。 [第 01 轮记录](01-matmul-row-chunks.md)

Set14 单视角纯推理复测的张量峰值由 2.439 GB 降至 1.473 GB，降幅 39.61%，14 图的累计推理耗时分别为 16.05 和 16.11 秒。 [Set14 后端复测](../verification/stage5/set14-frozen-comparison/clean_backend_audit.json)

## 02 · 几何自集成

两视角为原图和水平翻转。D4 使用翻转与转置组合的八个视角，串行前向，输出逆变换后在设备上做 FP32 等权平均。下表增量相对同数据集单视角，累计耗时含各形状首跑与输出回传。

| 数据集 | 方案 | PSNR（dB） | ΔPSNR（dB） | SSIM | PSNR 提高 | 累计推理（s） | 张量峰值（GB） |
|---|---|---:|---:|---:|---:|---:|---:|
| DIV2K | 单视角 | 32.07354 | — | 0.900599 | — | 37.05 | 5.47 |
| DIV2K | 水平翻转两视角 | 32.10758 | +0.03404 | 0.900944 | 8/8 | 63.66 | 5.53 |
| DIV2K | 等权 D4 | 32.14138 | +0.06784 | 0.901305 | 8/8 | 220.67 | 5.58 |
| Set14 | 单视角 | 29.57983 | — | 0.800882 | — | 16.36 | 1.43 |
| Set14 | 等权 D4 | 29.64014 | +0.06031 | 0.801789 | 13/14 | 51.67 | 1.44 |

D4 在两套数据上均达到平均 PSNR 至少提高 0.05 dB、平均 SSIM 持平或提高、超过半数图改善的门槛。Set14 的 `img_004` 下降 0.01471 dB。复跑时使用 `--self-ensemble d4 --conv-backend matmul_chunked`。 [第 02 轮记录](02-geometric-self-ensemble.md)

## 03、04、06–08 · 单次前向画质实验

五轮全图对照使用 `matmul_chunked`。各轮官方单视角对照的八图均值均为 32.07353762 dB / 0.90059943。表内增量和改善图数均相对本轮原版。各候选未达原轮次的 DIV2K 门槛，固定参数的后续结果见 [Set14 补测](set14-frozen-comparison.md)。

| 轮次 | 对照分支与做法 | PSNR（dB） | ΔPSNR（dB） | SSIM | PSNR 提高 | 累计推理原版 → 分支（s） |
|---|---|---:|---:|---:|---:|---:|
| 03 | 局部 patch token，2×2 token 组内注意力 | 32.073469 | −0.000068 | 0.90060726 | 2/8 | 36.62 → 37.62 |
| 03 | 全局 patch token，全图 token 自注意力 | 32.073459 | −0.000078 | 0.90060471 | 1/8 | 36.62 → 37.53 |
| 04 | 中心回投影 1 轮 | 32.073526 | −0.000012 | 0.90059877 | 4/8 | 36.44 → 37.25 |
| 04 | 中心回投影 4 轮 | 32.073100 | −0.000437 | 0.90058444 | 2/8 | 36.44 → 37.75 |
| 04 | 按 uint8 量化区间回投影 4 轮 | 32.073502 | −0.000036 | 0.90059930 | 4/8 | 36.44 → 38.04 |
| 06 | `point`，逐点亮度岭回归 | 32.071106 | −0.002432 | 0.90052543 | 0/8 | 37.09 → 36.72 |
| 06 | `spatial`，3×3 邻域亮度岭回归 | 32.053237 | −0.020300 | 0.90022194 | 0/8 | 37.09 → 36.85 |
| 07 | 静态融合，第 3、6、9、12 个 RDG 的权重全图共享 | 32.070956 | −0.002582 | 0.90064036 | 0/8 | 36.71 → 37.66 |
| 07 | 动态融合，对同四个 RDG 逐位置预测深度权重 | 32.070965 | −0.002572 | 0.90063997 | 0/8 | 36.71 → 37.59 |
| 08 | 局部检索，锚点距查询位置 3 个 LR 像素 | 32.071695 | −0.001843 | 0.90061637 | 0/8 | 37.73 → 41.27 |
| 08 | 跨窗检索，锚点距查询位置 16 个 LR 像素 | 32.071727 | −0.001810 | 0.90061713 | 0/8 | 37.73 → 40.61 |

- **03** 两组各 12,208 个参数，在冻结主干上配对训练 128 步。组件测试、有限梯度和 EMA 严格回读均通过。全局注意力比局部组低约 0.000010 dB。 [第 03 轮记录](03-vit-patch-adapter.md)
- **04** 原版再降采样 LR RMSE 为 0.16540 码值，中心 1 轮、中心 4 轮、区间 4 轮分别降至 0.11241、0.04614、0.14529。三种修正的 HR 平均 PSNR 和 SSIM 均小幅下降。 [第 04 轮记录](04-bicubic-back-projection.md)
- **06** 两组从同一批 64 个裁剪、131,072 个 HR 位置拟合，校准系数折叠进末层卷积。3×3 邻域组的训练亮度 MSE 最低，留出的八张全图上 PSNR 降幅也最大。 [第 06 轮记录](06-luminance-readout-calibration.md)
- **07** 静态与动态分支各训练 384 步，新增 7,740 和 7,772 个参数。诊断裁剪的动态权重仍接近均匀，动态组只比静态组高 0.00000978 dB。两组张量分配峰值为 6.00 GB，原版为 5.47 GB。误触发的原版 Set14 复跑在产出任何逐图结果前终止。 [第 07 轮记录](07-cross-rdg-history-fusion.md)
- **08** 两组各 4,816 个参数、各训练 384 步，训练批次哈希与第 07 轮逐一相同，两轮均从官方 EMA 独立起跑。在诊断裁剪上，跨窗组有 76.46% 的查询使用锚点邻域，加权读取距离由 1.27 增至 4.16 个 LR 像素。跨窗组相对局部组仅提高 0.00003223 dB。 [第 08 轮记录](08-pointwise-texture-retrieval.md)

## 05 · Swin 窗口起点自集成

在 LR 图上、左侧加反射补齐，改变 16×16 窗口分区起点并在重建后恢复坐标。五组共用 20 个独立视角的结果。耗时为各方案使用的视角前向之和，增量相对原点的等权 D4。

| DIV2K 验证 8 图 | 每图前向 | PSNR（dB） | ΔPSNR（dB） | SSIM | PSNR 提高 | 视角前向（s） |
|---|---:|---:|---:|---:|---:|---:|
| 单视角 | 1 | 32.07354 | −0.06784 | 0.900599 | 0/8 | 36.38 |
| D4 | 8 | 32.14138 | — | 0.901305 | — | 220.78 |
| `phase4`，四起点 | 4 | 32.11330 | −0.02808 | 0.900960 | 0/8 | 116.86 |
| `phase8`，四起点各加水平翻转 | 8 | 32.13492 | −0.00646 | 0.901191 | 1/8 | 223.57 |
| `joint16`，双起点各做 D4 | 16 | 32.14957 | +0.00819 | 0.901376 | 8/8 | 438.85 |

同为八次前向，原点 D4 优于四起点加翻转。双起点组在 Y／裁 32 诊断下仍有 +0.00862 dB。主协议增量低于 0.02 dB 门槛，前向耗时约为 D4 的两倍，本轮结束于 DIV2K。 [第 05 轮记录](05-window-phase-ensemble.md)

## 09 · 八视角加权的裁剪预实验

固定相同八个 D4 预测，比较等权、全图共享的视角权重，以及按原生亚像素相位分组的权重。DIV2K 训练拆分中的 16 张图用于拟合、另 16 张留出，每图 4 个 LR64 裁剪，三组共享 1,024 次前向。以下采用连续 BT.601 Y、HR 裁 4，先按图合计四块的误差再计算 PSNR。

| 融合方法 | 拟合 PSNR（dB） | 拟合 ΔPSNR（dB） | 留出 PSNR（dB） | 留出 ΔPSNR（dB） | 留出 PSNR 提高 |
|---|---:|---:|---:|---:|---:|
| 等权 D4 | 30.821102 | — | 29.865712 | — | — |
| 全局视角权重 | 30.821319 | +0.000217 | 29.865301 | −0.000411 | 5/16 |
| 亚像素相位权重 | 30.821166 | +0.000064 | 29.865469 | −0.000243 | 3/16 |

相位组在留出图上优于全局权重 0.000168 dB，但相对等权 D4 的平均增益与改善图数均低于门槛，原轮次结束于裁剪预实验。首跑的 JSON 序列化错误已修复，正式复跑的样本清单与首跑逐字节一致。归档权重随后在 Set14 补测，平均 PSNR 比等权 D4 低 0.000129 dB。 [第 09 轮记录](09-subpixel-phase-fusion.md) · [Set14 补测](set14-frozen-comparison.md)

## 10 · 等权 D4 的两视角与四视角子集

固定包含原图方向，在 DIV2K 训练裁剪上分别选最好的两、四视角等权组合，与规则的翻转、旋转和完整 D4 在八张 DIV2K 验证图上配对评测。增量分别相对同数据的官方单视角。

| 方案 | 每图前向 | DIV2K PSNR（dB） | DIV2K ΔPSNR（dB） | Set14 PSNR（dB） | Set14 ΔPSNR（dB） |
|---|---:|---:|---:|---:|---:|
| 单视角 | 1 | 32.07354 | — | 29.57983 | — |
| 原图＋水平翻转 | 2 | 32.10758 | +0.03404 | 29.61840 | +0.03858 |
| 拟合两视角 | 2 | 32.11535 | +0.04181 | — | — |
| 四种翻转组合 | 4 | 32.13231 | +0.05878 | — | — |
| 拟合四视角 | 4 | 32.13432 | +0.06079 | — | — |
| 四旋转 | 4 | 32.13575 | +0.06221 | 29.63477 | +0.05495 |
| 等权 D4 | 8 | 32.14138 | +0.06784 | 29.64014 | +0.06031 |

四旋转在 DIV2K 的 8/8 图和 Set14 的 13/14 图上提高 PSNR。Set14 的 SSIM 为 0.80173349，共享流程内的视角前向耗时为 30.11 秒，D4 为 49.16 秒。LR 256×256 的独立稳态 p50 为 4.93 秒，D4 为 9.86 秒。 [第 10 轮记录](10-d4-view-budget.md)

## 11 · 固定三视角与按分歧追加视角

| 方案 | DIV2K 平均前向 | DIV2K PSNR（dB） | Set14 PSNR（dB） |
|---|---:|---:|---:|
| 单视角 | 1.00 | 32.07354 | 29.57983 |
| 0°、180° | 2.00 | 32.11721 | — |
| 0°、逆时针 90° | 2.00 | 32.11535 | — |
| 0°、180°、顺时针 90° | 3.00 | 32.12860 | — |
| 0°、180°、逆时针 90° | 3.00 | 32.13141 | 29.62724 |
| 0°、顺时针 90°、逆时针 90° | 3.00 | 32.12596 | — |
| 四旋转 | 4.00 | 32.13575 | 29.63477 |
| 预测分歧自适应 | 2.75 | 32.12822 | — |

平均三次前向的理想分配只比最强固定三视角高 0.00033 dB。固定三视角在 Set14 的 13/14 图上提高 PSNR，平均增量为 0.04741 dB。LR 256×256 稳态 p50 为 3.71 秒，较同轮四旋转的 4.96 秒低 25.10%。 [第 11 轮记录](11-d4-early-exit.md)

## 12 · 整网 HR 微调与 D4 教师蒸馏

| 权重 | DIV2K 单视角 PSNR（dB） | DIV2K D4 PSNR（dB） | Set14 单视角 PSNR（dB） | Set14 D4 PSNR（dB） | Set14 D4 SSIM |
|---|---:|---:|---:|---:|---:|
| 官方 EMA | 32.07354 | 32.14138 | 29.57983 | 29.64014 | 0.80178910 |
| HR 微调 | 32.07253 | 32.14119 | 29.57577 | 29.63758 | 0.80198607 |
| D4 教师蒸馏 | 32.07123 | 32.13338 | 29.57876 | 29.63582 | 0.80168955 |

固定同样本、同可训练层和同步数。Set14 蒸馏单视角比 HR 微调高 0.00299 dB，比官方单视角低 0.00106 dB。加 D4 后蒸馏比官方低 0.00432 dB。 [第 12 轮记录](12-d4-distillation.md)

## 13 · 内区窗口融合

| 配置 | DIV2K PSNR（dB） | DIV2K SSIM | Set14 PSNR（dB） | Set14 SSIM |
|---|---:|---:|---:|---:|
| 官方 D4 | 32.14138 | 0.90130508 | 29.64014 | 0.80178910 |
| HR 微调 D4 | 32.14119 | 0.90142465 | 29.63758 | 0.80198607 |
| 双权重均值 | 32.14183 | 0.90136914 | — | — |
| 双起点等权 | 32.14957 | 0.90137646 | — | — |
| 官方渐变 16／48 | **32.14994** | 0.90140420 | **29.65057** | 0.80192885 |
| 双权重渐变 16／48 | 32.14876 | **0.90144591** | 29.64665 | **0.80199302** |
| 官方渐变 32／64 | 32.14970 | 0.90140328 | — | — |
| 双权重渐变 32／64 | 32.14854 | 0.90144458 | — | — |

破折号对应留在 DIV2K 的配置。两个冻结方案在 Set14 均有 11/14 图超过官方 D4 的 PSNR，平均分别提高 0.01043 dB 和 0.00652 dB。 [第 13 轮记录](13-region-fusion.md)

## 14 · 正交窗口起点与按轴渐变

| 新配置 | 每图前向 | DIV2K PSNR（dB） | DIV2K SSIM | Set14 PSNR（dB） | Set14 SSIM |
|---|---:|---:|---:|---:|---:|
| 水平半窗渐变 | 16 | 32.15130 | 0.90138739 | — | — |
| 垂直半窗渐变 | 16 | 32.15046 | 0.90140837 | — | — |
| 四起点等权 | 32 | 32.15516 | 0.90142439 | — | — |
| 四起点统一渐变 | 32 | 32.15509 | 0.90145005 | — | — |
| 四起点按轴渐变 | 32 | 32.15554 | 0.90145124 | — | — |
| 四起点按轴归一化 | 32 | **32.15570** | 0.90144883 | **29.65427** | 0.80201529 |
| 双权重四起点统一渐变 | 40 | 32.15279 | 0.90148323 | — | — |
| 双权重四起点按轴渐变 | 40 | 32.15307 | 0.90148460 | — | — |
| 双权重四起点按轴归一化 | 40 | 32.15329 | **0.90148470** | 29.65050 | **0.80206552** |

破折号对应留在 DIV2K 的配置。冻结测试同时复跑了上节四个对照，逐图指标完全一致。相对第 13 轮各自的最高值，新方案使 Set14 PSNR 提高 0.00370 dB、SSIM 提高 0.00007250，对应 10/14 和 13/14 张图提高。 [第 14 轮记录](14-multi-origin-fusion.md) · [对照审计](../verification/stage5/14-multi-origin-fusion/audit.json)

## 15 · 亮度重建损失短训对照

| 权重与推理配置 | DIV2K PSNR（dB） | DIV2K SSIM | Set14 PSNR（dB） | Set14 SSIM |
|---|---:|---:|---:|---:|
| 官方 EMA，单视角 | 32.07354 | 0.90059943 | 29.57983 | 0.80088198 |
| 官方 EMA，D4 | 32.14138 | 0.90130508 | 29.64014 | 0.80178910 |
| 第 12 轮 RGB L1，单视角 | 32.07253 | 0.90070681 | 29.57577 | 0.80106669 |
| 第 12 轮 RGB L1，D4 | 32.14119 | 0.90142465 | 29.63758 | 0.80198607 |
| RGB L1 + 亮度项，单视角 | 32.07258 | 0.90066849 | 29.57758 | 0.80101057 |
| RGB L1 + 亮度项，D4 | 32.14033 | 0.90137722 | 29.63846 | 0.80192870 |

Set14 上亮度项的单视角和 D4 PSNR 比 RGB L1 微调分别高 0.00181 dB 和 0.00088 dB，比官方低 0.00225 dB 和 0.00167 dB。两项 Set14 最高值仍来自第 14 轮的四起点方案。 [第 15 轮记录](15-luminance-objective.md)

另在 32 个 DIV2K 验证裁剪上用官方 EMA 比较三种输入。只输入中心 LR64、LR96 加反射邻域、LR96 加真实邻域的中心 PSNR 分别为 34.61907、34.50724、34.70239 dB。真实邻域相对同尺寸反射在 31/32 个裁剪提高。第 16 轮进一步用等尺寸和相同中心监督验证整图收益。 [裁剪上下文预诊断](15-luminance-objective.md#裁剪上下文预诊断)

## 16 · 真实邻域训练对照

| 权重与推理配置 | DIV2K PSNR（dB） | DIV2K SSIM | Set14 PSNR（dB） | Set14 SSIM |
|---|---:|---:|---:|---:|
| 官方 EMA，单视角 | 32.07354 | 0.90059943 | 29.57982569 | 0.80088198 |
| 官方 EMA，D4 | 32.14138 | 0.90130508 | 29.64014 | 0.80178910 |
| 反射邻域，单视角 | 32.06462 | 0.90042645 | 29.57979908 | 0.80070778 |
| 反射邻域，D4 | 32.12247 | 0.90102939 | 29.63519 | 0.80152295 |
| 真实邻域，单视角 | 32.07192 | 0.90073720 | 29.57509514 | 0.80110470 |
| 真实邻域，D4 | 32.14110 | 0.90146076 | 29.63789 | **0.80204000** |

两组训练的 128 对中心样本和目标逐项一致。Set14 上，真实邻域 D4 相对反射组提高 0.00270 dB 和 0.00051705 SSIM。相对官方 D4，SSIM 提高 0.00025090，PSNR 低 0.00225 dB。该轮两项指标均低于第 14 轮的最高值。 [第 16 轮记录](16-real-neighborhood.md)

## 17 · 等预算的邻域权重融合替换

| 预测配置 | 每图前向次数 | DIV2K PSNR（dB） | DIV2K SSIM | Set14 PSNR（dB） | Set14 SSIM |
|---|---:|---:|---:|---:|---:|
| 官方四起点 | 32 | **32.15570** | 0.90144883 | **29.65427** | 0.80201529 |
| 官方四起点 + 普通 HR EMA D4 | 40 | 32.15329 | 0.90148470 | 29.65050 | 0.80206552 |
| 官方四起点 + 真实邻域 EMA D4 | 40 | 32.15337 | **0.90150293** | 29.65079 | **0.80209489** |

新融合相对同预算旧融合在 DIV2K 和 Set14 的 SSIM 分别提高 0.00001823 和 0.00002937，分别有 8/8 和 14/14 图提高。Set14 PSNR 平均提高 0.00029978 dB，官方四起点保持最高 PSNR。两套数据上的五个历史对照均逐图精确复现。 [第 17 轮记录](17-neighborhood-fusion.md)

## 记录与复跑

每轮使用 `NN-<优化主题>` 标识，主题采用小写英文和短横线。复跑沿用标识并递增 `run01`、`run02` 等运行编号。中断、未达门槛和搁置的轮次保留原编号及结论。

| 内容 | 固定位置 |
|---|---|
| 假设、实现、复跑命令、结果与分析 | `docs/stage5/NN-<优化主题>.md` |
| 小型可追溯证据、逐图指标、数据与权重身份 | `docs/verification/stage5/NN-<优化主题>/` |
| 权重、原始数组和完整日志归档 | `experiments/NN-<优化主题>/runNN/`，位于各自的本地或云端项目工作目录 |

复跑时记录环境、配置、数据与权重哈希。方案修改后补写变更依据及各次运行结果。项目整体进度与运行约定见 [开发进度](../progress.md) · [云端操作单](../cloud_validation.md)。
