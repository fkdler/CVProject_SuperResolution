# Stage5 第 25 轮整图几何自蒸馏计划

从官方 DRCT-L ×4 EMA 全量微调。用离线整图几何教师和 LR96 真实邻域，把多视角与整图上下文带来的画质收益压缩到学生的单次前向。第 12 轮用的是增强后 LR64 裁块的 D4 教师与 L1，第 16 轮单独测试过 LR96 真实邻域。本轮检验整图教师、真实邻域和 MSE 的组合。[第 12 轮](12-d4-distillation.md) · [第 16 轮](16-real-neighborhood.md)

第 24 轮收尾。LR64、DIV2K 800 图、真实 HR 的纯 MSE 对照停在 500 步。MSE 实时权重比 L1 高 0.005212 dB，去掉 0892 后高 0.006702 dB，EMA 基本持平。这个单种子短窗结果用于选择下一轮损失。910B3 上的 LR64 batch 4 分配峰值为 20.99 GiB，LR96 的实际容量由短测确定。公开 EMA 的实际 L2 收尾历史仍待确认。[第 24 轮实测](24-l2-finishing-probe.md#第-500-步结果)

## 教师图容量与成本

全轮固定四旋转 `0°/90°/180°/270°`，复用现有单张 64 GiB 910B3。历史 DIV2K 八图上，四旋转相对单次前向提高 0.06221 dB，保留约 92% 的 D4 增益，前向用时约一半。[历史四旋转与 D4](10-d4-view-budget.md#结果)

| DIV2K 训练图 | 四旋转墙钟 / 计算费 | 单套教师 FP16 / FP32 |
| --- | ---: | ---: |
| 首片 24 图 | 约 6–7 分钟 / ¥3.0–3.4 | 0.38 / 0.75 GiB |
| 200 图累计 | 约 50–57 分钟 / ¥25–28 | 3.13 / 6.25 GiB |
| 800 图累计 | 约 3.35–3.77 小时 / ¥99–111 | 12.46 / 24.93 GiB |

时间按归档 PNG 文件头及 16 像素对齐后的 LR 面积外推，另计 20%–35% 启动和写盘余量。计算费按 910B3 同规格历史参考价 ¥29.552/小时，存储、数据迁移和训练另计。后续用首片实测修正。[历史规格参考价](18-head-origins.md#贵阳规格实测2026-11-30) · [ModelArts 计费口径](https://support.huaweicloud.com/intl/zh-cn/price-modelarts/price-modelarts-0010.html)

## 分步执行

1. **第一片，24 图四旋转与 LR96 容量/恢复。** 将 800 张训练图按补齐后 LR 面积排序，面积相同按 ID，等分四档。每档按 `SHA256("stage5-25-v1/" + 四位图 ID)` 排序，前 6 张用于验收、前 50 张组成 200 图。用官方 EMA、PYNATIVE FP32、`matmul_chunked`，整图补齐后执行四次前向，逆变换后用 FP32 平均，再裁回 `4H×4W`。缓存保存未量化的融合 RGB，逐图核验 FP16 转存的 RGB RMSE ≤ `2.5e-4` 且量化后 PSNR 差绝对值 ≤ `0.005 dB`，超限图保留 FP32。首片用混合 MSE 跑 LR96 batch 2 的 4+4 步，在独立进程核对完整状态与下一批裁块。若 `2 × batch 2 实测分配峰值 + 8 GiB ≤ 64 GiB`，加测 batch 4 的 3 步。记录暖步、分配峰值和内存池峰值。同一张卡、直接 batch 更新。[首片驱动](../verification/stage5/25-full-image-distillation/slice1.sh) · [断点入口](../../tools/study_full_image_distillation.py)
2. **第二片，补齐至 200 图。** 教师缓存逐图原子落盘、逐图核验 LR、EMA、视角、尺寸、dtype 和 SHA-256。`teacher --count N` 的 `N` 是累计目标，按每档轮转取样，增大数量只补缺图。中断后用原参数重跑，已有校验通过的图直接复用。如果后续有多卡可用，仅在独立进程中按图分片生成教师，合并后核对清单。学生训练单卡串行。
3. **第三片，200 图、各 256 步与训后插值。** LR96 输入含每边 16 像素真实邻域，损失只看中心 HR256。裁块起点对齐原图 LR 的 16 像素网格，LR、老师与真实 HR 共享坐标和增强。两臂同官方 EMA、全网 FP32、ReferenceAdam、固定 `5e-6`、关闭 DropPath。A 用纯教师 RGB MSE，B 用 `0.5 × 教师 RGB MSE + 0.5 × 真实 HR RGB MSE`。默认 batch 2，EMA `0.99` 作诊断。实测预算超过 40 分钟时，以 128 步为保存边界，跨片恢复到 256 步。两臂完成后，以各臂实时权重作端点扫描 `θ(α) = (1−α)θ官方 + αθ微调`，`α ∈ {0, 0.25, 0.5, 0.75, 1}`。评测历史八图的单次前向 Y-PSNR/SSIM，使用 uint8、BT.601 Y、HR 裁 4。[WiSE-FT 原论文](https://openaccess.thecvf.com/content/CVPR2022/papers/Wortsman_Robust_Fine-Tuning_of_Zero-Shot_Models_CVPR_2022_paper.pdf#page=4)

第三片出现明确正信号后再决定是否扩至 800 图。建议先确保候选相对官方至少 +0.01 dB、改善至少 5/8 图，去掉涨幅最大的一图后均值仍为正，再补同预算 LR96 真实 HR MSE 对照。对照用相同裁块、保存边界和插值网格，候选相对对照也须至少 +0.005 dB 且改善至少 5/8 图，同样复核去掉最大涨幅单图后的均值。预留 24 图与 Set14 留待最终冻结后评测。

## 第一片实测（2026-12-10）

24 张四旋转教师共执行 96 次整图前向，生成进程计时 5 分 20 秒，分配峰值 5.80 GiB。24 图均通过 FP16 验收，缓存共 0.376 GiB。逐图最大 RGB RMSE 为 `1.31e-4`，最大量化 PSNR 差为 `0.000178 dB`。重复执行 `teacher --count 24` 后校验并复用全部文件，新增 0 图。[教师和容量汇总](../verification/stage5/25-full-image-distillation/slice1-summary.json) · [断点复用审计](../verification/stage5/25-full-image-distillation/cache-reuse.json)

| LR96 混合 MSE | 更新 | 暖步中位数 | 分配峰值 | 内存池预留峰值 |
| --- | ---: | ---: | ---: | ---: |
| batch 2 首段 | 4 | 2.71 秒 | 23.44 GiB | 25.93 GiB |
| batch 2 跨进程恢复 | 4 | 2.75 秒 | 23.44 GiB | 25.91 GiB |
| batch 4 容量验收 | 3 | 3.08 秒 | 46.34 GiB | 50.03 GiB |

batch 2 在独立进程逐项恢复 3,667 个状态张量，第 5 步 LR、教师和真实 HR 的批次哈希与第 4 步保存的预期值一致。11 次更新各有 916 个有限梯度，三个检查点的 SHA-256 均复核。batch 4 证据覆盖三步，第三片仍以 batch 2 为默认。[容量审计](../verification/stage5/25-full-image-distillation/slice1-summary.json)

第一片墙钟 13 分 09 秒，按历史同规格价约 ¥6.48。首片四档实测暖态均值外推，补齐剩余 176 图约需 35 分 28 秒、约 ¥17.47，启动与数据检查另计。教师和检查点均留在 `/home/ma-user/work/stage5-25-full-image-r01`。本地小型原始归档为 `experiments/stage5-25-full-image-r01/slice1-records.tar.gz`，SHA-256 为 `c37a73dd8852c88d7d757a0abfeaa910a4ef1dcd8a1b81396c3e3e36dd71f417`。

## 第二片实测（2026-12-10）

同一 910B3 上以 `teacher --count 200` 从首片续跑。首片 24 张记录逐项一致，新生成 176 张，共 704 次整图前向。最终四个面积档各 50 张，200 张全部为 FP16，共 3.13 GiB。逐图核对了选样顺序、官方 EMA 与 LR 哈希、`4H×4W` 输出尺寸、dtype 和缓存文件 SHA-256。最大 FP16 RGB RMSE 为 `1.36e-4`，最大量化 PSNR 差为 `0.000854 dB`。[第二片审计](../verification/stage5/25-full-image-distillation/slice2-summary.json)

北京时间 00:31:31 至 01:07:43，第二片生成工作流墙钟 36 分 12 秒，按历史参考价约 ¥17.83。200 图清单位于 `/home/ma-user/work/stage5-25-full-image-r01/teachers-200.json`，SHA-256 为 `121b7cffd0928b338e2f15357ff91054490be06fd90137ca3700e2f6e8a76f23`。本地 `experiments/stage5-25-full-image-r01/slice2-records.tar.gz` 保存原始清单和日志，SHA-256 为 `b3025f57d6142b589e4dbca2e9d522a5a1f7b75b4536f6877555ca991641bebb`。

## 第三片实测（2026-12-10）

两臂以 LR96、batch 2 分别完成 128+128 步。各跨进程恢复 3,667 个状态张量，恢复首批哈希与保存记录一致。两个分段合计 256 个配对批次、512 个配对裁块，覆盖锁定的全部 200 张训练图，每步 916 个梯度张量均有限。四份完整状态检查点均通过文件校验。暖步中位数 2.39–2.47 秒，训练分配峰值 23.44 GiB。[第三片驱动](../verification/stage5/25-full-image-distillation/slice3.sh) · [训练和评测审计](../verification/stage5/25-full-image-distillation/slice3-summary.json)

官方端点八图逐图复现历史记录，均值为 32.07353762 dB／0.90059943。以下为同一单次前向协议相对官方的八图平均 Y-PSNR 差值和改善图数。两臂各四档非零插值与各自 EMA 合计得到 88 个逐图结果，含共享官方端点。[逐图结果](../verification/stage5/25-full-image-distillation/slice3-per-image.csv)

| 权重 | 纯教师 MSE（ΔdB，改善） | 教师与 HR 混合 MSE（ΔdB，改善） |
| --- | ---: | ---: |
| α=0（共享官方） | 0 | 0 |
| α=0.25 | −0.001839，4/8 | +0.000175，5/8 |
| α=0.5 | −0.004435，1/8 | +0.000108，5/8 |
| α=0.75 | −0.007848，1/8 | −0.000359，5/8 |
| α=1（实时权重） | −0.011981，1/8 | −0.001087，4/8 |
| EMA 0.99 | −0.008839，2/8 | −0.001217，3/8 |

混合臂在各相同插值档位上均领先纯教师臂。最佳候选为混合臂 `α=0.25`，均值 32.07371281 dB／0.90058115，去掉涨幅最大的一图后均值增量为 −0.000126 dB。它低于 +0.01 dB 门槛，且增益未通过剔除最大涨幅图的复核。本轮停在 200 图、每臂 256 步。现有结果覆盖这次固定配方及八图，预留 24 图、Set14 和 800 图扩展保持未开启。

两个训练片和评测的有效墙钟分别为 15 分 32 秒、13 分 59 秒和 6 分 59 秒，合计 36 分 30 秒，按历史参考价约 ¥17.98。完整状态保存在云端运行目录的 `probe/{teacher,mixed}/step{128,256}`。本地 `experiments/stage5-25-full-image-r01/slice3-records.tar.gz` 保存源码、状态 sidecar、日志、评测及审计报告，SHA-256 为 `e12ad53d88cd31a09e722240e8e8a53d56cf2e1f6619b32986864fbc7fb37732`。
