# Stage 5 优化记录

Stage 5 的主目标是在现有 Ascend 910B4 上提高超分重建画质。画质实验以 DIV2K 验证集逐图 PSNR 和 SSIM 为判据，冻结后再测 Set14。内存与耗时用于衡量运行代价。

每轮使用 `NN-<优化主题>` 作为固定标识。`NN` 从 `01` 起递增，主题使用小写英文和短横线。同一设计的复跑沿用原标识，在产物目录里递增 `run01`、`run02`。测试失败或决定搁置的轮次仍保留编号和结论。

| 内容 | 固定位置 |
|---|---|
| 每轮文档 | `docs/stage5/NN-<优化主题>.md` |
| 小型可追溯证据 | `docs/verification/stage5/NN-<优化主题>/` |
| 权重、原始数组、日志归档 | `experiments/NN-<优化主题>/runNN/`，本地与云端均在各自的项目工作目录下 |

每轮文档依次记录「思考与假设」「实现」「结果」「分析」。实测结果注明运行编号、环境、配置、数据和权重身份，落盘证据从文档直接链接。方案修改后补写变更依据和各次运行结果。

| 轮次 | 内容 |
|---|---|
| [01-matmul-row-chunks](01-matmul-row-chunks.md) | 工程性能实验，降低 3×3 等价卷积的展开内存 |
| [02-geometric-self-ensemble](02-geometric-self-ensemble.md) | 画质实验，比较单视角、水平翻转和八视角自集成 |
| [03-vit-patch-adapter](03-vit-patch-adapter.md) | 结构实验，同参数量对照局部与全局 patch token 注意力 |
| [04-bicubic-back-projection](04-bicubic-back-projection.md) | 退化一致性实验，测量 LR 误差与 HR 画质的关系 |
| [05-window-phase-ensemble](05-window-phase-ensemble.md) | 推理分窗实验，与 D4 对照同预算及额外视角 |
| [06-luminance-readout-calibration](06-luminance-readout-calibration.md) | 学习末层亮度残差，对比逐点和邻域读出 |
| [07-cross-rdg-history-fusion](07-cross-rdg-history-fusion.md) | 对比 RDG 历史特征的静态融合与逐位置动态融合，已完成 DIV2K 验收 |
| [08-pointwise-texture-retrieval](08-pointwise-texture-retrieval.md) | 对比候选数量相同的局部与跨窗纹理检索，已完成 DIV2K 验收 |
| [09-subpixel-phase-fusion](09-subpixel-phase-fusion.md) | 固定八次前向，留出图相位加权低于等权 D4，完成预实验 |

## 两轮结构实验计划

先完成第 07 轮的组件测试、配对短训、全图评测和结果分析，再运行第 08 轮。两轮都以同一官方转换 EMA 独立起跑。这样可以分别测量按深度融合与沿空间检索的增益，再决定是否有必要组合。每轮保留原版单视角结果，并用同样本、同初始化、同步数的两种分支区分模块的净增益和动态融合或跨窗检索的增益。

两轮复用固定的 DIV2K 32 张训练图和 8 张验证图。验收依次检查零初值、有限梯度、EMA 回读、全图尺寸和逐图画质。方案通过对应轮次的画质门槛后才冻结到 Set14。两轮共享 PYNATIVE FP32、`matmul_chunked`、单次前向及 uint8 / BT.601 Y / HR 裁 4 的评测规格，同时记录推理用时和显存。

就绪后分轮使用既有 ModelArts Notebook。第 07 轮按 25 分钟计划，标称费用约 8.68 元。第 08 轮先检查检索算子的耗时和最大输入，再按剩余窗口决定是否继续。扩大训练集或进行长训练前另行估算。
