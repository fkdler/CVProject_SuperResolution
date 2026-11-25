# 04 · 退化一致性回投影

## 思考与假设

DRCT-L 的超分输出可以通过同一降采样过程生成一张模拟 LR。若模拟图与实际输入不同，回投影可以把这个低分辨率误差用于修正 SR。它使用已知退化模型，像素修正发生在原坐标。经典迭代回投影给出了误差反馈思路。DBPN 则通过训练实现多级投影误差反馈。本轮在单次 DRCT-L 前向后施加固定的线性修正。 [Irani 与 Peleg 1991](https://www.cse.unr.edu/~bebis/CS791E/FinalPresPapers/ResolutionIrani.pdf) · [DBPN](https://openaccess.thecvf.com/content_cvpr_2018/html/Haris_Deep_Back-Projection_Networks_CVPR_2018_paper.html)

设 `D` 为抗混叠 bicubic ×4，更新为 `SR ← SR + 8 Dᵀ(LR − D(SR))`。比较不修正、一轮、四轮及四轮量化区间版本。最后一种只修正超出观测 uint8 量化区间的部分。低分辨率误差减少属于数据一致性的诊断，画质仍以 HR 的发布指标判断。同步测量 `D(HR)` 与实测 LR 的差异以检查退化匹配条件。

固定官方 EMA、`matmul_chunked`、PYNATIVE FP32 和单次前向。DIV2K 验证 8 图中，候选须提高平均 PSNR 至少 0.02 dB、平均 SSIM 持平或提高，且超过半数图像的 PSNR 提高。以满足门槛者中的最高平均 PSNR 冻结候选，然后仅在 Set14 对比候选和原版。

## 实现

`BicubicX4` 将 BasicSR 的半像素坐标、16 个抗混叠 taps 和对称边界写成两轴矩阵。降采样和伴随均在设备上用可分离 GEMM 完成。参考进程从项目锁定的 BasicSR 源码生成非方形小图，Ascend 进程验证边界、伴随内积和回投影误差。修正在去除 DRCT 窗口 padding 后、输出量化前应用。

```bash
set -e
. /usr/local/Ascend/cann-8.5.2/set_env.sh
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
run="$PWD/experiments/04-bicubic-back-projection/run01"
mkdir -p "$run"
python -m tools.probe_cloud --run-check --output "$run/environment.json"
python -m tools.verify_back_projection reference "$run/bicubic_fixture.npz"
python -m tools.verify_back_projection ascend "$run/bicubic_fixture.npz"
for mode in baseline center1 center4 interval4; do
  python -m tools.experiment evaluate --conv-backend matmul_chunked \
    --bicubic-projection "$mode" --output "$run/div2k-valid_$mode"
done
selected=$(python -m tools.audit_back_projection "$run" --split div2k-valid)
if [ -n "$selected" ]; then
  for mode in baseline "$selected"; do
    python -m tools.experiment evaluate --conv-backend matmul_chunked --split set14 \
      --bicubic-projection "$mode" --output "$run/set14_$mode"
  done
  python -m tools.audit_back_projection "$run" --split set14
fi
```

## 结果

Ascend 910B4 上，降采样相对固定 BasicSR 源码的最大绝对误差为 `1.1921×10⁻⁷`，伴随内积差为 `9.5367×10⁻⁷`。模拟误差按预期下降，量化区间端点测试通过。 [算子核验日志](../verification/stage5/04-bicubic-back-projection/operator.log) · [运行环境](../verification/stage5/04-bicubic-back-projection/environment.json)

| DIV2K 验证 8 图 | 平均 PSNR（dB） | 相对原版（dB） | 平均 SSIM | 平均 LR RMSE（码值） |
|---|---:|---:|---:|---:|
| 原版单视角 | 32.073538 | — | 0.90059943 | 0.16540 |
| 中心回投影一轮 | 32.073526 | −0.000012 | 0.90059877 | 0.11241 |
| 中心回投影四轮 | 32.073100 | −0.000437 | 0.90058444 | 0.04614 |
| 区间回投影四轮 | 32.073502 | −0.000036 | 0.90059930 | 0.14529 |

三组候选均未通过画质门槛，本轮在 DIV2K 阶段结束。每个 LR RMSE 先逐图在 RGB 上计算，再对 8 图等权平均。对真实 HR 施加同一降采样所得误差为 0.31878 码值，其中既含 LR 量化，也可能含原数据的边界差异。原版的区间外误差仅 0.06202 码值，四轮区间投影降至 0.00775。 [验收与逐图差异](../verification/stage5/04-bicubic-back-projection/div2k-valid_acceptance.json) · [原版逐图](../verification/stage5/04-bicubic-back-projection/baseline.csv) · [一轮中心逐图](../verification/stage5/04-bicubic-back-projection/center1.csv) · [四轮中心逐图](../verification/stage5/04-bicubic-back-projection/center4.csv) · [四轮区间逐图](../verification/stage5/04-bicubic-back-projection/interval4.csv)

云端窗口为 2026-11-26 00:31 至 00:38（北京时间）。完整报告和参考小图备份至 `experiments/04-bicubic-back-projection/run01/records_run01.tar.gz`，SHA-256 为 `f6706586f362c6b9f99a7754d4713586892efe30d6975fdc8f738cf5f1cc6773`。本轮执行源码包 SHA-256 为 `a855e5c72244d511094d1419988074f856b5d509b32a8ff44884ea2a59ad3a9b`。

## 分析

官方输出的再降采样结果已经很接近输入。继续压低 LR 误差，把输出拉向某个量化码值或量化区间，只改动退化算子能观测到的分量。HR 指标表明这部分误差并未限制当前模型在这批图上的重建。区间版对 HR 指标的影响较小，与它在量化区间内保留原预测的设计一致。结论适用于固定权重和匹配的 bicubic ×4 设定。
