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

待第 07 轮分析后执行。先用矩形输入和可定位的远处特征检查索引、屏蔽及局部对照，再验证最大尺寸和全图推理。记录候选距离与使用比例、训练审计和逐图 PSNR、SSIM、耗时及显存。

## 分析

按逐图成绩和跨窗候选实际使用情况判断距离增加的作用。重点区分检索模块整体的增益与跨窗距离带来的额外增益。远处源位置的可达范围由候选布局限定，结果用于判断此布局和当前训练预算下的效果。
