# Stage5 第 24 轮 RGB MSE 收尾短筛

2026-12-09。用同一份官方 DRCT-L ×4 EMA 开两臂，检验纯 RGB MSE 在小学习率、LR64 条件下是否比 RGB L1 和静态官方权重带来更好的八图画质。论文将 L2 列为经典超分最后阶段，发布的 L ×4 YAML 只给出 L1。这里用全 batch、全 RGB 元素的平方误差均值实现 L2 像素训练。官方 EMA 的训练历史仍未知，短窗结果只回答当前起点对两种损失的响应。[论文训练流程](https://arxiv.org/html/2404.00722v5#S5.SS3) · [公开训练配置核对](../source_analysis.md#6-数据训练配置与论文差异)

## 固定方案

| 项目 | 条件 |
| --- | --- |
| 起点 | 官方 DRCT-L ×4 `params_ema`，两臂的 Adam 状态各自从零开始 |
| 模型 | 原版 DRCT-L，全网 27,580,719 个参数可训练，含 `conv_last` |
| 两臂 | A 为 `mean(abs(SR - HR))`，B 为 `mean((SR - HR)²)`，训练作用在未量化 RGB 上 |
| 数据 | 第 21 轮 DIV2K 800 张训练图、历史 8 张验证图，使用真实 HR 与官方 bicubic ×4 配对 LR |
| 训练 | LR64，batch 4，seed 0，配对裁剪、翻转及旋转，PYNATIVE FP32，`matmul` |
| 优化 | ReferenceAdam，`3e-6` 恒定学习率，β=(0.9, 0.99)，ε=`1e-8`，EMA 0.999 |
| 短筛 | 各 8 步验收，保存完整状态。两臂及其数据采样随后从同一边界恢复到各 500 步 |
| 评测 | 500 步 EMA 为主，实时权重作诊断。八图整图单次前向，uint8、BT.601 Y、HR 裁 4，`matmul_chunked` |

小学习率沿用第 21 轮已有的 `3e-6`。八图信号在开跑前固定为 MSE EMA 对同预算 L1 EMA 和静态官方各提高至少 0.005 dB、各改善至少 6/8 图，各自剔除涨幅最大的单图后均值仍为正。逐图差值、SSIM、实时权重和去掉 0892 后的差值一并记录。24 张预留图和 Set14 封存。

[L1 配置](../../configs/stage5_24_rgb_l1.json) · [MSE 配置](../../configs/stage5_24_rgb_mse.json) · [云端驱动](../verification/stage5/24-l2-finishing-probe/run.sh) · [配对审计](../../tools/audit_l2_probe.py)

## 单卡 8 步验收

在 `notebook-7d75-910B3` 的单张 64 GiB 910B3 上运行，预置环境为 Python 3.11.10、MindSpore 2.7.2、CANN 8.5.2。新容器从本地恢复第 21 轮已归档的 DIV2K 800/8 数据。传输中断后从断点续传，归档、解包后的清单、逐文件 PNG 和官方 EMA 均通过校验。

三通道解析小样本验证了 L1 与 MSE 的标量损失、梯度和一次 Adam 更新。未指定损失时，L1 的损失和梯度与显式选择 L1 一致。整网两臂各完成 8 步，32 个裁块的样本与批次哈希逐项一致，全部更新的 916 个梯度张量均有限。两份检查点各含 3,667 个状态张量。[解析小样本](../verification/stage5/24-l2-finishing-probe/objective-smoke.json) · [配对审计](../verification/stage5/24-l2-finishing-probe/pilot-audit.json)

取第 3–8 步统计整步耗时，L1 和 MSE 的中位数分别为 2.518、2.569 秒，两臂的训练分配峰值均为 20.99 GiB。剩余 492 步每臂的纯训练合计约 42 分钟，含恢复、保存和四组整图评测预留 55 分钟，按 910B3 同规格历史参考价 ¥29.552/小时计约 ¥27.09。[历史单价](18-head-origins.md#贵阳规格实测2026-11-30)

静态官方 EMA 在新容器上得到 32.07353762 dB／0.9005994313，八张图的 PSNR 和 SSIM 均与第 21 轮官方基线逐值相同。整套 8 步验收及官方八图评测的墙钟为 7 分 16 秒。[历史逐图数据](../verification/stage5/21-full-finetune-learning-rate/comparison.csv)
