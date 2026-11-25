# 06 · 末层亮度残差校准

## 思考与假设

第 04 轮显示，DRCT-L 的输出已能很好地解释实际 LR，强制降低观测误差没有提升 HR 画质。这一轮转而用真实 HR 监督，检验冻结的重建特征里是否还有末层可以利用的信息。局部滤波学习在超分中已有先例。这里把监督信号放在现有输出卷积的输入上，学习 BT.601 亮度残差，并将校准折叠进原卷积。 [RAISR](https://arxiv.org/abs/1606.01299) · [EDSR 的超分损失讨论](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w12/papers/Lim_Enhanced_Deep_Residual_CVPR_2017_paper.pdf)

冻结官方转换 EMA。比较原版单视角、只读当前 HR 位置的 `point` 校准、读 `3×3` HR 邻域的 `spatial` 校准。两组消融共用同一批充分统计量。固定 DIV2K 32 张训练图、64 个 LR64 裁剪、每裁剪 2,048 个 HR 位置，输入输出均按 RGB FP32，排除裁剪外侧 8 HR 像素。回归计算 BT.601 归一权重下的亮度残差，两种解均使用中心化岭回归，正则系数为相应中心化 Gram 矩阵平均对角元的 0.02 倍。

在固定 8 张 DIV2K 验证图中，候选须比官方平均 PSNR 高至少 0.02 dB、平均 SSIM 持平或提高，并在超过半数图像上提高 PSNR。只将满足门槛的最高 PSNR 候选冻结到 Set14。画质统一用 uint8、BT.601 Y、HR 裁 4，并使用同一 910B4 上的 `matmul_chunked`、PYNATIVE FP32 和一次前向。

## 实现

训练时读取 PixelShuffle 之后、原始末卷积之前的 64 通道 HR 特征。按 OIHW 次序收集 9 个偏移，组成每位置 576 列的设计矩阵。先用实际原版权重核对采样读出，再在 Ascend 上累计每块的矩阵乘与统计量，由云端 CPU 以 FP64 求解小型线性系统。`point` 只取中心的 64 列，`spatial` 取全部 576 列。将得到的亮度残差参数等量加到原 RGB 三路卷积，保留裁剪和量化前的色度差。计算图和部署所需前向次数保持同一规格，附加校准文件用原始权重与数据哈希绑定。

```bash
set -e
. /usr/local/Ascend/cann-8.5.2/set_env.sh
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=2
run="$PWD/experiments/06-luminance-readout-calibration/run01"
mkdir -p "$run"
python -m tools.probe_cloud --run-check --output "$run/environment.json"
python -m tools.fit_readout_calibration --output "$run/fit"
python -m tools.experiment evaluate --conv-backend matmul_chunked --output "$run/div2k-valid_baseline"
for mode in point spatial; do
  python -m tools.experiment evaluate --conv-backend matmul_chunked \
    --readout "$mode" "$run/fit/calibration.json" --output "$run/div2k-valid_$mode"
done
selected=$(python -m tools.audit_readout_calibration "$run" --split div2k-valid)
if [ -n "$selected" ]; then
  python -m tools.experiment evaluate --conv-backend matmul_chunked --split set14 --output "$run/set14_baseline"
  python -m tools.experiment evaluate --conv-backend matmul_chunked --split set14 \
    --readout "$selected" "$run/fit/calibration.json" --output "$run/set14_$selected"
  python -m tools.audit_readout_calibration "$run" --split set14
fi
```

## 结果

在 910B4 上完成 64 个训练裁剪的 131,072 个 HR 样本。采样读出与原版末卷积的最大绝对差为 `3.2783×10⁻⁷`。统计和求解循环用时 34.50 秒。训练样本上的原版亮度残差 MSE 为 0.00299639，`point` 闭式解为 0.00299456，`spatial` 为 0.00298302。 [拟合报告](../verification/stage5/06-luminance-readout-calibration/fit.json) · [运行环境](../verification/stage5/06-luminance-readout-calibration/environment.json)

| DIV2K 验证 8 图 | 平均 PSNR（dB） | 相对原版（dB） | 平均 SSIM | PSNR 提高的图像 | 累计推理（s） |
|---|---:|---:|---:|---:|---:|
| 原版 EMA | 32.07354 | — | 0.900599 | — | 37.09 |
| `point` | 32.07111 | −0.00243 | 0.900525 | 0/8 | 36.72 |
| `spatial` | 32.05324 | −0.02030 | 0.900222 | 0/8 | 36.85 |

两组候选均未通过门槛，本轮在 DIV2K 阶段结束。三组张量分配峰值均约 5.47 GB，累计推理耗时包含首跑和输出回传。 [验收与逐图差异](../verification/stage5/06-luminance-readout-calibration/div2k-valid_acceptance.json) · [原版逐图](../verification/stage5/06-luminance-readout-calibration/baseline.csv) · [point 逐图](../verification/stage5/06-luminance-readout-calibration/point.csv) · [spatial 逐图](../verification/stage5/06-luminance-readout-calibration/spatial.csv)

云端窗口为 2026-11-26 00:58 至 01:04（北京时间），退出后确认 NPU 无任务。完整报告、训练样本记录及 `fit/calibration.json` 备份到 `experiments/06-luminance-readout-calibration/run01/records_run01.tar.gz`，SHA-256 为 `5ff505c89753f9f50b2b97964843461d41a4d52daa566473573af66d4fb10d73`。校准文件 SHA-256 `bf65fd0b8f1fa7defbc7c3a93d4f22689576b85af86635b137c41bf3156eefe4` 与拟合和评测报告一致。源码包 SHA-256 为 `8fcf5328c3e60c67a63bdd221b69bbc981a78b17df3e69dc30da97151a39d85c`。

## 分析

更多邻域特征让回归更容易拟合训练残差，但这批裁剪上得到的修正在八张全图上全部退化，且空间分支的下降更大。训练 MSE 在裁剪内部按像素聚合，验证 PSNR 在量化后按图等权，模型看到的空间上下文也不同。这些因素可能影响校准的泛化，本轮没有逐项分离。证据限定在冻结特征、这批训练裁剪和固定岭正则下的末层亮度校准。
