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
