# 14 · 正交窗口起点与按轴渐变

第 13 轮在官方权重的原点 D4 上加入对角半窗起点 `(8,8)`，Set14 达到 29.65057 dB。此次补齐 `(0,8)` 和 `(8,0)`，检验沿单轴平移能否提供互补预测，以及按平移轴处理边缘能否保留这些收益。 [第 13 轮记录](13-region-fusion.md)

## 固定对照

`O`、`D`、`X`、`Y` 分别是官方 EMA 在 LR `(0,0)`、`(8,8)`、`(0,8)`、`(8,0)` 起点的 D4 预测，`H` 为第 12 轮 HR 微调 EMA 的原点 D4。复跑 `O`、`H` 和第 13 轮两个渐变方案。候选共享每图 40 次前向，所有融合在 MindSpore FP32 中完成后统一量化。

根据像素到左右边缘和上下边缘的最近距离分别计算 `wx`、`wy`，沿用第 13 轮的 16 像素边距与 48 像素渐变长度，距离单位为 HR 像素。令 `w=min(wx,wy)`，`A=wx(X−O)+wy(Y−O)+w(D−O)`。表中的前向次数对应单独运行该方案所需视角数。

| 候选 | 融合 | 前向次数 |
|---|---|---:|
| `horizontal_taper` | `O+wx(X−O)/2` | 16 |
| `vertical_taper` | `O+wy(Y−O)/2` | 16 |
| `four_equal` | `(O+D+X+Y)/4` | 32 |
| `four_common` | `O+w(X−O+Y−O+D−O)/4` | 32 |
| `four_axes` | `O+A/4` | 32 |
| `four_normalized` | `O+A/(1+wx+wy+w)` | 32 |
| `hr_four_common`、`hr_four_axes`、`hr_four_normalized` | 对应的四起点预测与 `H` 等权平均 | 40 |

在 DIV2K 固定八张全图上，分别按绝对 PSNR 和 SSIM 在九个新配置中取最高值。冻结这两个候选及四个对照后，按同一协议测试 Set14 14 图。两套数据均采用 uint8 量化、BT.601 Y、HR 每边裁 4 像素。

## 复跑

在 ModelArts 上依次用 `tools.study_multi_origin_fusion` 运行 `--split div2k-valid` 和 `--split set14`，两次都传入同一个 `--run`、第 12 轮 HR EMA 的 `--hr-checkpoint` 及其 `--hr-sha256`。逐图保存指标与数据哈希。Set14 入口校验 DIV2K 报告哈希与冻结时的代码、权重和环境。中断后可通过 `--resume` 从身份一致的已保存逐图报告继续。

## DIV2K 验证与冻结

| 配置 | PSNR（dB） | SSIM | 相对第 13 轮 PSNR 最佳（dB） | PSNR 提高 |
|---|---:|---:|---:|---:|
| 官方 D4 | 32.14138 | 0.90130508 | −0.00856 | 1/8 |
| HR 微调 D4 | 32.14119 | 0.90142465 | −0.00876 | 0/8 |
| 第 13 轮官方渐变 | 32.14994 | 0.90140420 | — | — |
| 第 13 轮双权重渐变 | 32.14876 | 0.90144591 | −0.00119 | 2/8 |
| `horizontal_taper` | 32.15130 | 0.90138739 | +0.00136 | 6/8 |
| `vertical_taper` | 32.15046 | 0.90140837 | +0.00052 | 7/8 |
| `four_equal` | 32.15516 | 0.90142439 | +0.00522 | 8/8 |
| `four_common` | 32.15509 | 0.90145005 | +0.00515 | 8/8 |
| `four_axes` | 32.15554 | 0.90145124 | +0.00560 | 8/8 |
| `four_normalized` | **32.15570** | 0.90144883 | **+0.00576** | 8/8 |
| `hr_four_common` | 32.15279 | 0.90148323 | +0.00285 | 7/8 |
| `hr_four_axes` | 32.15307 | 0.90148460 | +0.00313 | 7/8 |
| `hr_four_normalized` | 32.15329 | **0.90148470** | +0.00335 | 7/8 |

四起点等权比第 13 轮的 PSNR 最佳方案高 0.00522 dB，按轴归一化将差值提高到 0.00576 dB。两种单轴偏移各自的增量均低于四起点，说明在这八张图上，收益主要体现在合用多个窗口起点。按预定规则冻结 `four_normalized` 和 `hr_four_normalized`。 [验证报告](../verification/stage5/14-multi-origin-fusion/div2k-valid.json) · [验证逐图](../verification/stage5/14-multi-origin-fusion/div2k-valid_per_image.csv) · [冻结记录](../verification/stage5/14-multi-origin-fusion/freeze.json)

## Set14 冻结测试

| 配置 | 前向次数 | PSNR（dB） | SSIM | ΔPSNR | ΔSSIM |
|---|---:|---:|---:|---:|---:|
| 官方 D4 | 8 | 29.64014 | 0.80178910 | −0.01043 | −0.00020392 |
| HR 微调 D4 | 8 | 29.63758 | 0.80198607 | −0.01299 | −0.00000695 |
| 第 13 轮官方渐变 | 16 | 29.65057 | 0.80192885 | — | −0.00006417 |
| 第 13 轮双权重渐变 | 24 | 29.64665 | 0.80199302 | −0.00391 | — |
| `four_normalized` | 32 | **29.65427** | 0.80201529 | **+0.00370** | +0.00002226 |
| `hr_four_normalized` | 40 | 29.65050 | **0.80206552** | −0.00007 | **+0.00007250** |

两列增量分别与第 13 轮的 PSNR 和 SSIM 最佳值比较。`four_normalized` 的 PSNR 在 10/14 图提高，逐图差值为 −0.02542 至 +0.02304 dB。它的 SSIM 同时超过第 13 轮最高值。`hr_four_normalized` 在 13/14 图上提高 SSIM，逐图差值为 −0.00005766 至 +0.00019693。每次去掉任意一张 Set14 图再计算差值，两个新方案各自的主指标增量仍为正，最小分别为 +0.00222 dB 和 +0.00006292。四个对照在 DIV2K 与 Set14 上均完全复现第 13 轮的逐图指标。 [Set14 报告](../verification/stage5/14-multi-origin-fusion/set14.json) · [逐图结果](../verification/stage5/14-multi-origin-fusion/set14_per_image.csv) · [对照审计](../verification/stage5/14-multi-origin-fusion/audit.json)

以 PSNR 为主时，32 次前向的四起点归一化同时提高两项指标。以 SSIM 为主时，40 次前向的双权重方案达到最高值。增加起点仍有收益，幅度已缩小到约 0.004 dB。同一进程为所有候选共享 40 次前向，DIV2K 和 Set14 逐图累计用时分别为 1,260.51 秒和 233.71 秒。推理独立稳态用时仍待实测。 [运行环境](../verification/stage5/14-multi-origin-fusion/environment.json)

## 归档

云端执行时间为北京时间 2026-11-29 00:11:09 至 00:37:59。源码包 SHA-256 为 `452f548be91f44bca69218d347a24d3e7f096ee9c08f4e403e4b38c70bf3563a`。完整记录保存在 `experiments/14-multi-origin-fusion/run01/records_run01.tar.gz`，已比对云端与本地 SHA-256，均为 `9d90313e83ad40b627e82c5861c3e904707ff440702650ab7d25dea7fe2fdee6`。第 14 轮退出后确认 NPU 空闲，再启动第 15 轮。 [退出时 NPU 状态](../verification/stage5/14-multi-origin-fusion/after_npu.log)
