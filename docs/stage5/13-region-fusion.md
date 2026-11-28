# 13 · 内区窗口融合与双权重预测融合

## 固定设计

第 05 轮在 DIV2K 上发现，增加半窗偏移的八个视角可以提高内区 PSNR。第 12 轮的 HR 微调加 D4 则提高了 SSIM。本轮使用既有官方 EMA 和 HR 微调 EMA，验证两种信号能否提高绝对画质。 [窗口起点实验](05-window-phase-ensemble.md) · [HR 微调结果](12-d4-distillation.md)

每图统一执行 24 次前向，包括官方权重的原点和 LR `(8,8)` 起点各八次，以及 HR 微调权重的原点八次。原点官方 D4 记为 `O`，半窗偏移后还原坐标的八视角为 `S`，HR 权重原点 D4 为 `H`。比较两个锚点 `O` 和 `H`、原点预测均值 `(O+H)/2`、双起点均值 `J=(O+S)/2`，以及两个层次的边缘渐变融合。

令 `d` 为输出像素到最近边缘的距离，单位为 HR 像素。渐变权重为 `w=clip((d-margin)/ramp,0,1)`，两个预设规格为 `(margin=16,ramp=48)` 和 `(margin=32,ramp=64)`。分别测试 `O+w(J-O)` 和 `(O+H)/2+w(J-O)/2`。所有融合在 MindSpore FP32 中完成，然后统一量化。

先在 DIV2K 的固定八图上对八种设置按绝对 PSNR 和 SSIM 各选一个最高值。冻结结果、源码和权重哈希后，在 Set14 测两份基线和入选设置。两项指标均使用发布配置的 uint8 量化、BT.601 Y 与 HR 裁 4 像素。Set14 只报告冻结配置的绝对分数和差值。

## 复跑

在 ModelArts 同一持久工作目录下依次运行 `tools.study_region_fusion` 的 `div2k-valid` 和 `set14`。两次命令都提供同一个 `--run`、第 12 轮 HR EMA 的 `--hr-checkpoint` 和审计中的 `--hr-sha256`。首轮生成 `freeze.json`，测试入口会校验冻结身份。

## DIV2K 验证

| 配置 | PSNR（dB） | SSIM | 相对官方 D4（dB） |
|---|---:|---:|---:|
| 官方 D4 | 32.14138 | 0.90130508 | — |
| HR 微调 D4 | 32.14119 | 0.90142465 | −0.00019 |
| 双权重均值 | 32.14183 | 0.90136914 | +0.00045 |
| 双起点等权 | 32.14957 | 0.90137646 | +0.00819 |
| 官方渐变 16／48 | **32.14994** | 0.90140420 | +0.00856 |
| 双权重渐变 16／48 | 32.14876 | **0.90144591** | +0.00737 |
| 官方渐变 32／64 | 32.14970 | 0.90140328 | +0.00832 |
| 双权重渐变 32／64 | 32.14854 | 0.90144458 | +0.00716 |

按预定规则冻结官方渐变 16／48 和双权重渐变 16／48。两组分别在 7/8 和 8/8 张验证图上超过官方 D4 的 PSNR。

## Set14 冻结测试

| 配置 | PSNR（dB） | SSIM | 相对官方 D4（dB） | PSNR 提高 |
|---|---:|---:|---:|---:|
| 官方 D4 | 29.64014 | 0.80178910 | — | — |
| HR 微调 D4 | 29.63758 | 0.80198607 | −0.00256 | 5/14 |
| 官方渐变 16／48 | **29.65057** | 0.80192885 | **+0.01043** | 11/14 |
| 双权重渐变 16／48 | 29.64665 | **0.80199302** | +0.00652 | 11/14 |

官方渐变将项目实测最高 Set14 PSNR 提高到 29.65057 dB，同时比官方 D4 多 0.00013975 SSIM。单图 PSNR 差值从 −0.00454 到 +0.03997 dB。双权重渐变的 SSIM 比此前 HR 微调 D4 高约 0.00000695，同时 PSNR 比官方 D4 高 0.00652 dB。两个配置分别需要 16 次和 24 次模型前向。评测共享 24 次前向，Set14 循环耗时 152.16 秒。 [Set14 逐图](../verification/stage5/13-region-fusion/set14_per_image.csv) · [完整测试报告](../verification/stage5/13-region-fusion/set14.json)

官方 D4 和 HR 微调 D4 在 DIV2K、Set14 两边均与第 12 轮逐图完全一致。运行使用 Ascend 910B4、MindSpore 2.7.2 和 FP32 `matmul_chunked`。 [基线复核](../verification/stage5/13-region-fusion/audit.json) · [DIV2K 报告](../verification/stage5/13-region-fusion/div2k-valid.json) · [冻结记录](../verification/stage5/13-region-fusion/freeze.json) · [运行环境](../verification/stage5/13-region-fusion/environment.json)

## 归档

实验执行窗口为 2026-11-28 18:56:05 至 19:13:13（北京时间）。源码包 SHA-256 为 `1d5654951dc24bc43efcc7952b10e88b1454671e3487150301473e9fca4208f4`。完整记录已归档到 `experiments/13-region-fusion/run01/records_run01.tar.gz`，本地与云端 SHA-256 均为 `94f2053481ac5638057053ffd675f66d9b85b233d39a3cdcbe2e4fd141271842`。确认 NPU 任务退出、归档下载完成后，通过 Computer Use 关停 Notebook，控制台显示「停止」。 [NPU 状态](../verification/stage5/13-region-fusion/after_npu.log)
