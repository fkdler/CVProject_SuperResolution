# 02 · 几何自集成的画质对照

## 思考与假设

本轮的目标是在单张 Ascend 910B4 上提高 DRCT-L ×4 重建的 PSNR、SSIM。历史 [64 步短微调](../experiment_baseline.md)的 DIV2K 验证集 PSNR 和 SSIM 与官方 EMA 很接近，适合确认训练入口和搭建后续训练对照。直接看推理端，DRCT 的注意力窗口、相对位置偏置和卷积都会随图像方向改变重建结果。把来自不同方向的重建恢复到同一坐标再平均，有机会抵消某些方向上的误差，也可能平滑真实高频细节。本轮使用固定权重的推理自集成研究这种画质变化。

固定同一官方转换 EMA、FP32 PYNATIVE、HF32 关闭、同一个 `matmul_chunked` 卷积后端。对照是单视角，消融是原图和水平翻转两视角，候选是含转置和水平／垂直翻转组合的八视角 D4。各视角串行执行以限制同时在设备上的激活量。主协议使用 uint8 量化、BT.601 Y 与 HR 四边裁 4。各组比较同一批完整图像、同一执行顺序及同一权重。

在固定的 8 张 DIV2K 验证图上，候选须同时达到平均 PSNR 增益至少 0.05 dB、平均 SSIM 持平或提高、超过半数图像的 PSNR 提高。达到门槛后冻结同一份代码、D4 视角及平均规则，再在 Set14 对照单视角与 D4，复用上述三个判据。两视角只用于 DIV2K 消融。记录逐图变化、评测推理耗时和分配器峰值。

## 实现

首先将原坐标的 LR 图像按发布路径向右和底部做反射补齐。每个视角按先转置、后翻转的顺序变换 LR，运行完整网络后依相反顺序恢复 SR 坐标。各个 SR 在设备上以 FP32 累加并等权平均，去除同一份 padding 后再量化。用非方形输入和独立的 ×4 重复参考检查翻转、转置、逆变换及平均。 [MindSpore 2.7.2 的 flip 接口](https://www.mindspore.cn/docs/en/r2.7.2/api_python/ops/mindspore.ops.flip.html)

复跑时将源码解包到 ModelArts 的独立项目目录，链接已有官方转换 EMA、DIV2K 验证数据及 Set14。核对预置环境后执行以下命令。`run` 使用新的运行编号。

```bash
set -e
. /usr/local/Ascend/cann-8.5.2/set_env.sh
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
run="$PWD/experiments/02-geometric-self-ensemble/run01"
mkdir -p "$run"
python -m tools.probe_cloud --run-check --output "$run/environment.json"
python -m pytest tests/test_self_ensemble.py --ms-mode pynative -q -ra
for mode in single hflip d4; do
  python -m tools.experiment evaluate --split div2k-valid --conv-backend matmul_chunked \
    --self-ensemble "$mode" --output "$run/div2k-valid_$mode"
done
python -m tools.audit_self_ensemble "$run" --split div2k-valid
for mode in single d4; do
  python -m tools.experiment evaluate --split set14 --conv-backend matmul_chunked \
    --self-ensemble "$mode" --output "$run/set14_$mode"
done
python -m tools.audit_self_ensemble "$run" --split set14
```

## 结果

`run01` 使用 ModelArts 预置的 MindSpore 2.7.2、Python 3.11.10、CANN 8.5.2 和 Ascend 910B4。环境自检完成。PYNATIVE 下三种视角模式的变换测试均通过，确认非方形输入的 ×4 输出坐标、不同视角的数量及 FP32 等权平均。

| 数据与模式 | 平均 PSNR（dB） | 相对单视角（dB） | 平均 SSIM | PSNR 提高的图像 |
|---|---:|---:|---:|---:|
| DIV2K 单视角 | 32.07354 | — | 0.900599 | — |
| DIV2K 水平翻转两视角 | 32.10758 | +0.03404 | 0.900944 | 8/8 |
| DIV2K 八视角 D4 | 32.14138 | +0.06784 | 0.901305 | 8/8 |
| Set14 单视角 | 29.57983 | — | 0.800882 | — |
| Set14 八视角 D4 | 29.64014 | +0.06031 | 0.801789 | 13/14 |

DIV2K 的三项门槛通过后原样运行 Set14，测试集三项门槛也通过。DIV2K 上 D4 最小单图增益为 `0866` 的 +0.00981 dB。Set14 中 `img_004` 的 PSNR 下降 0.01471 dB，其余 13 图提高。数据清单、官方权重哈希、视角顺序和逐图差异见两份验收摘要。 [DIV2K 验收](../verification/stage5/02-geometric-self-ensemble/div2k-valid_acceptance.json) · [Set14 验收](../verification/stage5/02-geometric-self-ensemble/set14_acceptance.json)

| 数据与模式 | 推理累计耗时（s） | MindSpore 张量分配峰值（GB） |
|---|---:|---:|
| DIV2K 单视角 | 37.05 | 5.47 |
| DIV2K 水平翻转两视角 | 63.66 | 5.53 |
| DIV2K 八视角 D4 | 220.67 | 5.58 |
| Set14 单视角 | 16.36 | 1.43 |
| Set14 八视角 D4 | 51.67 | 1.44 |

累计耗时从输入张量构造到 FP32 输出回传，包含各形状首跑，图像解码和指标计算在该计时窗之外。内存为评测窗口的分配器峰值，GB 按十进制计。DIV2K 三组内存池保留峰值均为 8.22 GB，Set14 两组均为 2.21 GB。 [DIV2K 单视角](../verification/stage5/02-geometric-self-ensemble/div2k-valid_single.csv) · [DIV2K 两视角](../verification/stage5/02-geometric-self-ensemble/div2k-valid_hflip.csv) · [DIV2K D4](../verification/stage5/02-geometric-self-ensemble/div2k-valid_d4.csv) · [Set14 单视角](../verification/stage5/02-geometric-self-ensemble/set14_single.csv) · [Set14 D4](../verification/stage5/02-geometric-self-ensemble/set14_d4.csv)

云端运行窗口为 2026-11-25 22:54 至 23:05（北京时间），退出后确认 NPU 无运行进程。本地纯文本静态检查覆盖 43 个 Python 文件。完整日志和报告备份在 `experiments/02-geometric-self-ensemble/run01/records_run01.tar.gz`，SHA-256 为 `d00ab66e7176704f62e17e83f7aa2a19e2913497f50f75fab5cc5c3c3aec8e96`。同目录源码包 `source.tar` 的 SHA-256 为 `a295b0699a439dfbb85ba9be115be02fd0bce50ed854a9dac940f83ffc45fc05`。 [环境快照](../verification/stage5/02-geometric-self-ensemble/environment.json)

## 分析

两视角在 DIV2K 上拿到了约一半的八视角 PSNR 增益，以更少的前向次数改善了多数图像。它的平均增益低于预设门槛，因此冻结的测试方案采用 D4。Set14 的退化样本说明平均质量收益仍有逐图差异。

串行自集成复用每个视角的推理空间，主要代价来自重复前向。累计耗时也包含形状初始化和回传，适合说明本轮评测的开销。这里的收益来自使用官方 EMA 的多视角推理。评测入口可用 `--self-ensemble d4 --conv-backend matmul_chunked` 复现本轮设置。

## 结题补测片 1

官权 EMA 在五个固定基准上共用每张图的八视角前向。水平翻转 2× 为原图与水平翻转的等权融合，D4 8× 为全组等权融合。表内每组数值为 Y-PSNR（dB）／Y-SSIM，增量相对该行官单。

| 基准 | 官方 1× | 水平翻转 2× | 2× ΔdB | D4 8× | D4 ΔdB |
| --- | --- | --- | --- | --- | --- |
| Set5 | 33.26335 / 0.9066951 | 33.31115 / 0.9071210 | +0.04780 | 33.34187 / 0.9075655 | +0.07852 |
| Set14 | 29.57983 / 0.8008820 | 29.61840 / 0.8012646 | +0.03858 | 29.64014 / 0.8017891 | +0.06031 |
| BSD100 | 28.11281 / 0.7537268 | 28.12961 / 0.7540775 | +0.01680 | 28.15369 / 0.7546071 | +0.04088 |
| Urban100 | 28.78197 / 0.8493335 | 28.88379 / 0.8508186 | +0.10182 | 28.99033 / 0.8522246 | +0.20836 |
| DIV2K-24 | 30.48787 / 0.8329574 | 30.51008 / 0.8333673 | +0.02221 | 30.53988 / 0.8338547 | +0.05201 |

[结题五基准汇总](../Presentation&Report/final_report.md#表-22-五大基准推理帕累托前沿与正交四起点旗舰全量实测官方-ema) · [验收与逐图路径](../verification/final-benchmarks/slice1-audit.json)
