# 01 · 按行分块展开 3×3 卷积

## 思考与假设

[原版 Ascend 对照](../experiment_baseline.md)首次按图像 ID 顺序评测 DIV2K 时，`0879` 的 `Stack-op0` 申请 9,059,696,640 B 失败。该图的 LR 补齐为 480×512，×4 重建末层在 1920×2048 的特征图上展开 64 通道的 3×3 窗口。先处理最大图的策略让全量评测通过，因此以这个顺序作为两组共同条件。若按输出行生成窗口，每块仍使用全图零填充后的邻域，GEMM 的归约顺序也仍为 OIHW 展平顺序。预期降低大图的分配器峰值，代价可能是重复的算子调度和分块输出拼接。

先固定 512 MiB 的单个 FP32 展开张量目标。若单输出行超过目标，仍按最少一行处理。该值约束一次展开的尺寸，总峰值还受切片、转置、中间输出、注意力和分配器影响。比较用同一官方转换 EMA、同一 Ascend 910B4、PYNATIVE FP32、HF32 关闭。LR 64×64、256×256 与 480×512 的每个后端各开新进程，batch 1，首跑单列，预热 5 次后同步计时 20 次。DIV2K 使用已固定的 8 张验证图和 uint8 / BT.601 Y / 裁 4 协议。

事先设定三个验收条件。

1. 三档固定输入的原始输出全部通过 `atol=rtol=1e-4`。小型卷积回归另外检查非方形、batch 2、跨块末行与输入梯度。
2. DIV2K 8 图逐图 PSNR 差绝对值在 0.001 dB 内，SSIM 差绝对值在 0.00001 内。
3. 最大档的 MindSpore 分配器峰值下降至少 10%，稳态 p50 增幅至多 25%。

## 实现

`matmul_chunked` 为实验评测与测速入口的显式卷积选项，加载原版的同名 OIHW 参数。分块时先在整张特征图上做一次零填充，再从同一个张量切出各块所需的邻域。按输出高拼接后恢复 NCHW。1×1 projection、窗口注意力、PixelShuffle 和训练入口均使用已有路径。模型默认后端为已验收的 `matmul`。

在既有 ModelArts 环境将源码解包到单独的项目目录，并链接已有官方转换权重及 DIV2K 数据。按[云端操作单](../cloud_validation.md)核对环境和加载 CANN 后，在项目根目录执行以下命令。`run` 使用新的运行编号。

```bash
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
run="$PWD/experiments/01-matmul-row-chunks/run01"
mkdir -p "$run"
python -m tools.probe_cloud --run-check --output "$run/environment.json"
for mode in pynative graph; do
  python -m pytest tests/test_mindspore_network.py --ms-mode "$mode" -q -ra -k equivalent_convolution
done
python -m tools.verify_alignment --conv-backend matmul_chunked \
  --checkpoint weights/drct_l_x4_params_ema.ckpt --bundle /home/ma-user/work/drct_ms/experiments/reference_bundle \
  --trace --report "$run/reference_pynative.json"
for size in 64x64 256x256 480x512; do
  for backend in matmul matmul_chunked; do
    python -m tools.experiment benchmark --plan configs/stage5_01_matmul_row_chunks.json \
      --conv-backend "$backend" --shape "${size%x*}" "${size#*x}" --save-raw --output "$run/${backend}_${size}"
  done
done
for backend in matmul matmul_chunked; do
  python -m tools.experiment evaluate --conv-backend "$backend" --output "$run/${backend}_div2k"
done
python -m tools.audit_row_chunks "$run"
```

## 结果

`run01` 使用 ModelArts 预置 Python 3.11.10、MindSpore 2.7.2、CANN 8.5.2 和 Ascend 910B4。PYNATIVE 和 GRAPH O0 的卷积输出及输入梯度测试各通过 3 项。小块测试按 2+2+1 行处理两张非方形输入。完整模型使用官方 EMA，在 32×48 和 64×64 上与官方 PyTorch 参考分别达到 3.16e-6 和 2.92e-6 的输出最大绝对误差，首组 RDG 等关键节点也通过原容差。这两种整网尺寸的卷积展开低于分块目标，真正跨块的整网输出由大尺寸成对测试验证。

| LR 尺寸 | p50 原版 / 分块（ms） | p95 原版 / 分块（ms） | 张量分配峰值原版 / 分块（GB） |
|---|---:|---:|---:|
| 64×64 | 224.41 / 222.32 | 238.82 / 236.42 | 0.56 / 0.56 |
| 256×256 | 1,234.41 / 1,231.76 | 1,254.67 / 1,241.18 | 5.51 / 1.76 |
| 480×512 | 4,236.64 / 4,223.33 | 4,242.87 / 4,231.34 | 20.33 / 5.48 |

GB 按十进制计。测速统计包含 Python 调用与设备同步，图像解码、模型输出回传及指标计算在计时窗之外。

三档原始输出均通过 `atol=rtol=1e-4`，最大绝对误差依次为 0、1.25e-6、2.26e-6。DIV2K 两组各完成 8 张全图，原版与分块均值分别为 32.07353679 / 32.07353762 dB、0.9005994267 / 0.9005994313 SSIM。逐图最大绝对差为 1.16e-5 dB（`0853`）和 1.09e-7 SSIM（`0827`）。权重哈希、数据清单哈希、内存池峰值和逐图差异见[验收摘要](../verification/stage5/01-matmul-row-chunks/acceptance.json)。[环境快照](../verification/stage5/01-matmul-row-chunks/environment.json) · [官方参考对齐](../verification/stage5/01-matmul-row-chunks/reference_pynative.json) · [原版逐图 CSV](../verification/stage5/01-matmul-row-chunks/matmul_div2k.csv) · [分块逐图 CSV](../verification/stage5/01-matmul-row-chunks/matmul_chunked_div2k.csv)

云端窗口为 2026-11-25 22:22 至 22:38（北京时间），结束后确认 NPU 无运行进程。预置环境的 `te` 7.8 版本提示和 GRAPH 编译弃用警告已保留在日志中，Ascend 自检和对应测试均完成。本地 `python -S tools/static_check.py` 通过，覆盖 40 个 Python 文件。

完整报告、采样值及日志已备份到 `experiments/01-matmul-row-chunks/run01/records_run01.tar.gz`，SHA-256 为 `2eeec9bdb03b457f87dcdfffbbe6d4a78d4ba98ff0bd5ebf8dbdfe0ec7940d2a`。同目录保存云端源码包及其清单，实际执行的源码包 SHA-256 为 `0030ddb0ea02fb759fb504a883a3031391fb4b4e30aa8af87a521a3a94b74e54`。原始 `.npy` 留在云端 `/home/ma-user/work/stage5_20261125_01/drct_ms/experiments/01-matmul-row-chunks/run01/`，六份测速报告各自记录原始输出哈希。

## 分析

两档触发分块的输入把张量分配峰值降低了 **68.05%** 和 **73.04%**，稳态 p50 的组间差均在 0.32% 内。最大档的内存池保留峰值也从 25.22 GB 降至 8.22 GB。内存数据来自 MindSpore 分配器与内存池，物理 HBM 仅有 `npu-smi` 时点取样。64×64 未触发分块，两个原始输出逐元素相同，张量峰值也相同。

按行展开减少了大卷积在同一时刻持有的窗口数据量。分块改变了矩阵乘法输出行数，测得微小 FP32 舍入差，量化后的图像指标仍在预先设定的容差内。单次会话的测量支持将这项改动用于降低推理内存，延迟变化在本次采样中的幅度很小。

本轮通过全部预设门槛，评测和测速可用 `--conv-backend matmul_chunked` 显式启用。正式对照采用最大图优先，历史失败时的图像顺序仍待复测。整网验证范围为 PYNATIVE FP32，GRAPH O0 证据覆盖卷积组件与输入梯度。这轮结论适用于同权重的推理，训练峰值及更大输入仍待测量。
