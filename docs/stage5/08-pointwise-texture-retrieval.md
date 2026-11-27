# 08 · 逐位置纹理检索

## 思考与假设

第 03 轮把 16×16 LR 区域汇聚为一个 token。局部与全局分支在短训下结果接近。第 08 轮把检索单位改为 LR 像素位置，检验精确对齐的跨窗重复纹理能否帮助重建。IET 的逐 token 候选传播和 ATD 的相似 token 分组都为远处位置保留了独立的特征。 [第 03 轮记录](03-vit-patch-adapter.md) · [IET](https://arxiv.org/html/2601.08341) · [ATD 扩展版](https://arxiv.org/html/2603.02581v1)

比较官方转换 EMA、局部检索 `local` 和跨窗检索 `cross`。两组检索使用同一个被冻结主干的 64 通道上采样前 LR 特征、相同数量的候选、参数和初始化。实验变量是第二批候选的可达距离。两组以第 07 轮同样的 384 步、batch 1、LR64、RGB L1、ReferenceAdam、学习率 1e-4 和 EMA 0.95 做配对训练。两轮各以官方主干独立起跑。

局部组需比原版平均 PSNR 至少高 0.05 dB、平均 SSIM 持平或提高、至少 5/8 图的 PSNR 提高。跨窗组另需比局部组高至少 0.01 dB。只将合格组中平均 PSNR 最高的一份 EMA 冻结到 Set14。

## 实现

从每个查询坐标出发，各组保留中心 3×3 的邻域。相似度先在八个方向等距分布的锚点中选一个，再把锚点周围 3×3 的逐位置特征加入候选。局部组锚点偏移为 3 个 LR 像素，跨窗组为 16 个 LR 像素。第二次按归一化特征相似度在合并后的 18 个候选中选 4 个，聚合原坐标的值向量。只使用常规 `TopK` 和 gather 张量算子，按 LR 位置分块控制全图临时内存。边界屏蔽越界候选，最后以零初值的亚像素残差接回原版超分输出。

两组分别使用 16 维描述子、32 维值向量、固定相似度缩放系数 8，每块最多处理 4,096 个 LR 位置。查询和候选共享同一描述子投影。锚点和候选的边界以补齐后的 LR 坐标网格为准，越界项用合法下标占位并在排名前屏蔽。 [MindSpore 2.7.2 gather](https://www.mindspore.cn/docs/en/r2.7.2/api_python/ops/mindspore.ops.gather.html) · [gather_elements](https://www.mindspore.cn/docs/en/r2.7.2/api_python/ops/mindspore.ops.gather_elements.html)

云端复用[第 07 轮命令](07-cross-rdg-history-fusion.md#实现)的训练、全图评测和验收入口。使用 `configs/stage5_08_pointwise_texture_retrieval.json`、两组分支 `local cross`、运行目录 `experiments/08-pointwise-texture-retrieval/run01`，组件测试改为 `python -m pytest tests/test_pointwise_retrieval.py --ms-mode pynative -q -ra --durations=5`。运行编号随复跑递增。

## 结果

`run01` 复用同一台 Ascend 910B4 和预置 MindSpore 2.7.2 / CANN 8.5.2。四项组件测试通过，覆盖精确命中远处候选、无合法锚点时的屏蔽、非方形双批次和 480×512 LR 最大补齐尺寸。官方 EMA 的两档整网输出通过参考对齐，原版预测及两组零初值输出逐元素一致。两组各有 4,816 个参数，各完成 384 步，全部梯度有限，描述子权重均有更新，EMA 严格回读通过。第 07、08 轮的 384 个训练批次哈希逐一相同。配对训练循环耗时 205.22 秒，含首次编译。 [运行环境](../verification/stage5/08-pointwise-texture-retrieval/environment.json) · [组件测试](../verification/stage5/08-pointwise-texture-retrieval/component.log) · [原版输出对齐](../verification/stage5/08-pointwise-texture-retrieval/official_alignment.json) · [训练与检索诊断](../verification/stage5/08-pointwise-texture-retrieval/training.json)

| DIV2K 验证 8 图 | 平均 PSNR（dB） | 相对原版（dB） | 平均 SSIM | PSNR 提高的图像 | 累计推理（s） |
|---|---:|---:|---:|---:|---:|
| 官方 EMA | 32.07353762 | — | 0.90059943 | — | 37.73 |
| 局部检索 | 32.07169502 | −0.00184260 | 0.90061637 | 0/8 | 41.27 |
| 跨窗检索 | 32.07172725 | −0.00181037 | 0.90061713 | 0/8 | 40.61 |

跨窗组比局部组高 0.00003223 dB，两个分支均未达到预设画质门槛。验收 JSON 的 `selected` 为 `null`，驱动按此结束于 DIV2K。三组报告的 MindSpore 张量分配峰值均为 5.47 GB。累计推理时间包含形状首跑和输出回传。 [DIV2K 验收与逐图差异](../verification/stage5/08-pointwise-texture-retrieval/div2k-valid_acceptance.json) · [原版逐图](../verification/stage5/08-pointwise-texture-retrieval/official.csv) · [局部逐图](../verification/stage5/08-pointwise-texture-retrieval/local.csv) · [跨窗逐图](../verification/stage5/08-pointwise-texture-retrieval/cross.csv)

云端执行窗口为 2026-11-27 11:13:30 至 11:24:13（北京时间）。退出后确认 NPU 无任务。日志、逐步样本记录、完整评测报告及两份分支 EMA 备份到 `experiments/08-pointwise-texture-retrieval/run01/records_run01.tar.gz`，SHA-256 为 `5a139dcc030ef485e314b7e6dc1b8e296ef76fcf41a3e75c5cdd6b36d1fcad28`，两份 EMA 的 SHA-256 均与各自元数据一致。源码包 SHA-256 为 `63ba4625bb9d7459b3bcf1ddfcd78f41af132c5480e94bf50a9519604b928476`，本地静态检查覆盖 61 个 Python 文件。 [退出时 NPU 状态](../verification/stage5/08-pointwise-texture-retrieval/after_npu.log)

## 分析

在末次训练裁剪上，局部与跨窗组分别有 93.16% 和 76.46% 的查询使用了锚点邻域。锚点候选平均获得 32.64% 和 23.73% 的权重。按权重计算的平均切比雪夫距离从 1.27 增至 4.16 个 LR 像素，最远实际读取位置由 4 增至 17 个像素。跨窗组的候选使用比例较低，实际读取距离仍明显增加。

两组在每张图上的 PSNR 都小幅下降，平均 SSIM 分别只增加 0.000017 和 0.000018。扩大检索距离改变了特征来源，对平均 PSNR 的额外影响约为 3.2e-5 dB。结论限于冻结官方主干、固定距离锚点、一次位置细化和当前短训预算。一个裁剪上的检索统计用于证实机制生效，全图上的纹理类型与候选利用率尚未逐项对应。
