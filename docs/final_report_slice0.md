# 结题补测片 0 验收

2026-12-11 在新账号 `notebook-89ee-910B3` 完成资产迁移、数据锁定和评测入口验收。云端目录为 `/home/ma-user/work/drct-final-r01`。验收范围为片 0，DRCT-L 前向次数为 0。

## 已锁定的输入

| 数据 | 图对 | 云端数据目录 |
|---|---:|---|
| Set5 | 5 | `datasets/Set5` |
| Set14 | 14 | `datasets/Set14` |
| BSD100 | 100 | `datasets/BSD100` |
| Urban100 | 100 | `datasets/Urban100` |
| DIV2K-24 | 24 | `datasets/DIV2K-24` |

四套标准基准统一使用 SelfExSR 固定提交 `8f6dd8c1d20cb7e8792a7177b4f6fd677633f598` 发布的 `image_SRF_4` 配对 PNG。Set14 复用 Stage3 已锁定的原文件。DIV2K 使用 FIPER 原冻结清单，在评测读入时按官方 LR 尺寸做右下 modcrop。本次 24 对的 HR 尺寸已与 ×4 LR 对齐，裁切像素数为 0。全部 LR 原始字节保持不变。[SelfExSR 数据](https://github.com/jbhuang0604/SelfExSR/tree/8f6dd8c1d20cb7e8792a7177b4f6fd677633f598/data) · [DIV2K 预留清单](verification/stage5/23-fiper/holdout-manifest.json)

已逐个核对 243 对图、486 个 PNG 的 SHA-256、字节数、8-bit PNG 头、解码尺寸和 ×4 配对比例。五份逐文件清单随数据上传，摘要固定于 [`final_benchmarks_x4.json`](../configs/final_benchmarks_x4.json)。官权 EMA 与第 26 轮第 512 步 A/B `model` 权重置于 `drct_ms/weights`，均按归档摘要验收并在 Ascend 上严格加载各 916 个参数张量。两个实时分支的侧车绑定原 α=1.0 评测摘要。[片 0 机器可读证据](verification/final-benchmarks/slice0-preflight.json)

数据包、权重、侧车与实测源码包合计约 636 MB。云端保留传输包与校验单，本地保留复核后的源文件和传输日志。[上传 SHA-256](verification/final-benchmarks/upload.sha256) · [本地传输证据](../experiments/final-benchmark-r01/)

## 补测入口

`tools.evaluate_final_benchmarks` 使用预置 MindSpore 2.7.2 和 PYNATIVE FP32。指标沿用 `matmul_chunked`、全图、uint8 量化、BT.601 Y、HR 每边裁 4。片 1 每张图的官方模型仅计算 8 个 D4 视角，复用输出得到固定 1×、2×、3×、4× 和 8× 指标。固定三视角使用历史顺序 `[0,3,6]`。片 2 和可选片 3 使用第 14 轮 `four_normalized` 的 16 HR 像素边距和 48 HR 像素渐变。[第 11 轮冻结记录](verification/stage5/11-d4-early-exit/set14_report.json) · [第 14 轮冻结记录](verification/stage5/14-multi-origin-fusion/freeze.json)

片 1 默认运行官方各档及 A/B 单次前向。单独加 `--soup` 可评估固定 0.5A+0.5B。片 2 对 Set5、BSD100 和 DIV2K-24 做完整 32× 评测，并补齐三张 Set14 展示图的 32× SR。片 3 评测 Urban100 32×。出图白名单预先固定为 Set14 的 `img_001/005/014` 和 Urban100 的 `img_001/010/076`。展示 ROI 按图像中心固定，放大用整数倍最近邻。Bicubic 展示图使用 OpenCV `INTER_CUBIC` 对锁定 LR 做上采样。

正式开始片 1 时沿用以下路径。逐图报告原子保存，重复执行会检查相同身份和断点前缀。

```bash
cd /home/ma-user/work/drct-final-r01/drct_ms
source /usr/local/Ascend/ascend-toolkit/set_env.sh
/home/ma-user/anaconda3/envs/MindSpore/bin/python -u -m tools.evaluate_final_benchmarks \
  --slice 1 --data ../datasets --output ../results
```

片 0 的报告保存在 `results/slice0-preflight.json`。真实图像的模型前向、运行耗时、指标和峰值显存留待片 1–3 实测。

目标环境为 Python 3.11.10、MindSpore 2.7.2、CANN 8.5.2 和单张 64 GiB 910B3。共享视角、四起点渐变和 300 DPI 出图的合成检查通过。预置镜像导入时出现 te 7.8 版本提示，保留原环境。北京时间 12:30 快照显示 NPU 无运行进程。[环境快照](verification/final-benchmarks/slice0-environment.log) · [合成检查](verification/final-benchmarks/slice0-components.txt)
