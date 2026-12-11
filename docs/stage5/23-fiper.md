# 第 23 轮 · DRCT-L 与 FIPER

从官方 DRCT-L ×4 EMA 出发，用拼接头和分解头这组配对实验，检验系数与周期基相乘能否改善直接重建。入口投影局部解冻后，从第 9000 步分叉验证训练目标。第 10000 步，继续蒸馏的两头 EMA 均逐图领先真实 HR 对照，最佳为 31.73087 dB，距历史八图的官方基线 0.34267 dB。

万步后三步已完成。分条解码通过八图诊断，旧分解头降学习率续训提高 0.03027 dB。官方热启动周期臂在第 2000 步相对同预算官方续训提高 0.000050 dB，未达到晋级门槛。[三步执行结论](23-fiper/post-10000-plan.md#三步执行结论)

## 实验记录

| 文档 | 内容 |
| --- | --- |
| [旧残差头首筛](23-fiper/residual-screen.md) | 约 23K 参数残差头的零步、容量和千步试验 |
| [直接重建设计](23-fiper/direct-design.md) | 论文与源码、E0/E1/E2 架构、A/B/C/D 方案和判据 |
| [工程验收与复跑入口](23-fiper/direct-validation.md) | 跨框架对齐、坐标、容量、0879 整图、初始预算 |
| [Stage A 蒸馏预热](23-fiper/stage-a-warmup.md) | 第 256 至 5000 步、Notebook 迁移和续训记录 |
| [冻结骨干监督对照](23-fiper/frozen-supervision.md) | 第 5000 步分叉的教师与真实 HR 对照，追踪至第 8000 步 |
| [Stage C 入口投影局部解冻](23-fiper/stage-c-projection.md) | 第 8000 步分叉的冻结与局部解冻对照，追踪至第 9000 步 |
| [Stage C 教师与真实 HR 对照](23-fiper/stage-c-supervision.md) | 第 9000 步分叉，两路各新增 1000 步 |
| [第 10000 步后实验计划与结论](23-fiper/post-10000-plan.md) | 0892 无训练诊断、直接头降学习率观察、官方 HR 特征周期调制与同预算对照 |
| [0892 整图与尺度诊断](23-fiper/post-10000-diagnostics.md) | 历史八图的分条、局部基图和切图对照及第二步预算 |
| [Stage C 分解头降学习率续训](23-fiper/stage-c-low-lr.md) | 仅教师路分解头续至第 11000 步，达到预算内 EMA 收益判据 |
| [第 11000 步 Set14 冻结补测](23-fiper/final-set14-11000.md) | 14 图单次前向为 29.14358 dB / 0.792181，含展示图组 D 和加载审计 |
| [官方热启动的周期调制](23-fiper/official-periodic-modulation.md) | 零步八图对齐与两臂各 2000 步正式训练，周期臂未达到晋级门槛 |

## 工程证据

- [原始单卡性能基准](23-fiper-training-benchmark.md) · [性能优化与正式入口验收](23-fiper-training-performance-followup.md)
- [数值、逐图和训练审计目录](../verification/stage5/23-fiper/)
- [项目进度](../progress.md) · [结构路线图](dat-hat-fiper-roadmap.md)

每轮规程、验收与结果写入对应的实验记录。新分叉和新阶段在本目录新增独立文档，并在此页及项目进度中更新入口。
