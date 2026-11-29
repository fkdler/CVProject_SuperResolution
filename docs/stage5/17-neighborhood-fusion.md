# 17 · 等预算的邻域权重融合替换

第 14 轮的官方四起点归一化取得 Set14 最高 PSNR，叠加普通 HR 微调权重取得最高 SSIM。第 16 轮的真实邻域权重单独做 D4 已接近这一 SSIM。本轮检查它与官方四起点是否互补。 [第 14 轮](14-multi-origin-fusion.md) · [第 16 轮](16-real-neighborhood.md)

## 固定设计

| 配置 | 预测 | 独立前向次数 |
|---|---|---:|
| PSNR 参照 | 第 14 轮官方四起点归一化 `A` | 32 |
| 旧融合 | `(A + 第 12 轮 HR EMA 的 D4) / 2` | 40 |
| 新融合 | `(A + 第 16 轮真实邻域 EMA 的 D4) / 2` | 40 |

新旧融合复用同一次 `A`。每张图共跑 48 次前向，同时保留三个权重各自的原点 D4，核对历史对照。仅替换第二份 EMA。窗口起点、渐变规格、等权融合和 FP32 `matmul_chunked` 沿用第 14 轮，先融合再量化。测试指标采用 uint8、BT.601 Y、HR 每边裁 4 像素。

先完成固定 DIV2K 八张全图的配对验证，再冻结公式、代码、权重和验证报告哈希，复核 Set14 十四张全图。候选和融合系数已在运行前固定。报告逐图增减，并与同预算旧融合和第 14 轮两项最高值比较。

## 复跑

在 ModelArts 的持久工作卷新建运行目录，并放入第 14 轮两份全图报告，命名为 `round14_div2k-valid.json` 和 `round14_set14.json`。同时放入第 16 轮真实邻域的逐图报告，命名为 `round16_real_div2k-valid.json` 和 `round16_real_set14.json`。通过 `python -m tools.study_neighborhood_fusion` 指定 `--run`、两份 EMA 的路径和 SHA-256，依次运行 `--split div2k-valid` 和 `--split set14`。中断后可用 `--resume` 续跑同一报告。入口核对数据和权重身份，逐图复核五个历史对照。

## DIV2K 八图验证

| 配置 | 前向次数 | PSNR（dB） | SSIM |
|---|---:|---:|---:|
| 官方 D4 | 8 | 32.14138189 | 0.90130508 |
| 普通 HR EMA D4 | 8 | 32.14118717 | 0.90142465 |
| 真实邻域 EMA D4 | 8 | 32.14110399 | 0.90146076 |
| 官方四起点 | 32 | **32.15569912** | 0.90144883 |
| 旧融合 | 40 | 32.15329130 | 0.90148470 |
| 新融合 | 40 | 32.15336815 | **0.90150293** |

相对旧融合，新融合平均提高 0.00007684 dB 和 0.00001823 SSIM。PSNR 在 4/8 图提高，SSIM 在 8/8 图提高。与官方四起点相比，PSNR 低 0.00233097 dB。五个历史对照均逐图精确复现。验证报告与新旧配方一同冻结。 [DIV2K 报告](../verification/stage5/17-neighborhood-fusion/div2k-valid.json) · [逐图](../verification/stage5/17-neighborhood-fusion/div2k-valid_per_image.csv) · [冻结记录](../verification/stage5/17-neighborhood-fusion/freeze.json)

## Set14 十四图冻结测试

| 配置 | 前向次数 | PSNR（dB） | SSIM |
|---|---:|---:|---:|
| 官方 D4 | 8 | 29.64014 | 0.80178910 |
| 普通 HR EMA D4 | 8 | 29.63758 | 0.80198607 |
| 真实邻域 EMA D4 | 8 | 29.63789 | 0.80204000 |
| 官方四起点 | 32 | **29.65427** | 0.80201529 |
| 旧融合 | 40 | 29.65050 | 0.80206552 |
| 新融合 | 40 | 29.65079 | **0.80209489** |

相对同预算旧融合，新融合平均提高 0.00029978 dB 和 0.00002937 SSIM，PSNR 在 7/14 图提高，SSIM 在 14/14 图提高。新融合刷新项目 Set14 最高 SSIM。官方四起点仍保持最高 PSNR，比新融合高 0.00347679 dB。Set14 中的五个历史对照也均逐图精确复现。 [Set14 报告](../verification/stage5/17-neighborhood-fusion/set14.json) · [Set14 逐图](../verification/stage5/17-neighborhood-fusion/set14_per_image.csv)

## 归档

使用 Ascend 910B4、MindSpore 2.7.2、CANN 8.5.2 和 PYNATIVE FP32，关闭 HF32。共跑流程中 DIV2K 和 Set14 的逐图累计用时分别为 1,376.39 秒和 272.58 秒。云端执行时间为北京时间 2026-11-29 18:03:35 至 18:33:08。 [运行环境](../verification/stage5/17-neighborhood-fusion/environment.json)

源码包 SHA-256 为 `f475695d41177d56d40ca7de71e1d574774fdb0bc9087f09274443ff7b064d39`。完整记录保存在 `experiments/17-neighborhood-fusion/run01/records_run01.tar.gz`，本地与云端 SHA-256 均为 `bab3cff561a2181b34775ea1a2c5e7256b71fa400345ab8016c22ef45fc8da9a`。 [退出时 NPU 状态](../verification/stage5/17-neighborhood-fusion/after_npu.log)

归档下载并校验后，通过 Computer Use 提前关停 Notebook。ModelArts 控制台在北京时间约 18:34 显示「停止」。
