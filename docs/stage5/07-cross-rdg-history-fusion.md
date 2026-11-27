# 07 · 跨 RDG 的同位置特征融合

## 思考与假设

DRCT-L 的组内密集连接可以重复利用较早的 Swin 特征。它在组间依次传递更新后的特征，最后把第 12 组交给重建端。本轮检验同一低分辨率坐标在第 3、6、9、12 组输出中的特征是否还含有互补的重建信息，以及让各坐标选择侧重的深度是否比全图共享权重更有效。灵感来自 Graphene 的历史注意力。Graphene 的完整结果来自不同主干和训练预算。 [Graphene 预印本与组件消融](https://arxiv.org/html/2611.11139v2)

| 对照 | 同位置历史特征如何融合 |
|---|---|
| 原版 | 官方转换 EMA 单视角推理 |
| 静态 `static` | 四个可学习的深度分数，全图共享 |
| 动态 `dynamic` | 共享深度分数加上由该位置特征预测的分数 |

两组都使用 384 个确定性 LR64 裁剪、batch 1、RGB L1、ReferenceAdam、学习率 1e-4 和 EMA 0.95。主干冻结、关闭随机层，每个样本只算一次主干。两组共享初始化和相同的训练样本顺序。初始深度分数统一为零，初始残差投影为零。

静态组需比原版平均 PSNR 至少高 0.05 dB、平均 SSIM 持平或提高、至少 5/8 张图的 PSNR 提高。动态组另需比静态组高至少 0.01 dB。通过门槛后只冻结合格组中平均 PSNR 最高的一份 EMA 到 Set14。单种子、固定小样本的结果用于筛选结构。

## 实现

在低分辨率特征上读取四个 RDG 的原始 token。各深度使用同一 LayerNorm 和线性投影压缩到 32 通道。将深度分数沿四个 tap 做 softmax，同坐标的投影特征加权后经零初始化输出投影和 PixelShuffle ×4，生成加到原版 RGB 输出的残差。动态组额外使用一个 32 参数的评分向量。融合按 LR 位置分块，全图预测沿用原有填充、裁剪和评测入口。

每次在云端独立源码目录中运行，链接已有的转换权重和数据。执行前核对 CANN、预置环境及数据身份，重跑递增产物目录中的运行编号。

```bash
set -e
. /usr/local/Ascend/cann-8.5.2/set_env.sh
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
run="$PWD/experiments/07-cross-rdg-history-fusion/run01"
plan=configs/stage5_07_cross_rdg_history_fusion.json
mkdir -p "$run"
python -m tools.probe_cloud --run-check --output "$run/environment.json"
python -m pytest tests/test_history_fusion.py --ms-mode pynative -q -ra
python -m tools.verify_alignment --checkpoint weights/drct_l_x4_params_ema.ckpt \
  --bundle /home/ma-user/work/drct_ms/experiments/reference_bundle --mode pynative \
  --conv-backend matmul_chunked --report "$run/official_alignment.json"
python -u -m tools.feature_adapter train --plan "$plan" --output "$run/training"
python -u -m tools.experiment evaluate --plan "$plan" --conv-backend matmul_chunked \
  --output "$run/div2k-valid_official"
for variant in static dynamic; do
  python -u -m tools.experiment evaluate --plan "$plan" --conv-backend matmul_chunked \
    --feature-adapter "$run/training/${variant}_ema.ckpt" --output "$run/div2k-valid_$variant"
done
python -m tools.feature_adapter audit "$run" --plan "$plan" --split div2k-valid
selected=$(python -S -c 'import json, sys; print(json.load(open(sys.argv[1]))["selected"] or "")' \
  "$run/div2k-valid_acceptance.json")
if [ -n "$selected" ]; then
  python -m tools.experiment evaluate --plan "$plan" --split set14 --conv-backend matmul_chunked \
    --output "$run/set14_official"
  python -m tools.experiment evaluate --plan "$plan" --split set14 --conv-backend matmul_chunked \
    --feature-adapter "$run/training/${selected}_ema.ckpt" --output "$run/set14_$selected"
  python -m tools.feature_adapter audit "$run" --plan "$plan" --split set14
fi
```

## 结果

`run01` 使用 910B4、MindSpore 2.7.2 和 CANN 8.5.2。两项组件测试通过，原版的 32×48 和 64×64 LR 整网输出相对官方 PyTorch 参考的最大绝对误差分别为 `3.16e-6` 和 `2.92e-6`。读取历史后的原版预测和两组零初值的输出都与原版逐元素相同。静态和动态分支分别有 7,740 和 7,772 个参数，两组各完成 384 步，全部梯度有限，动态评分向量有更新。冻结主干参数哈希前后一致，两份 EMA 严格回读通过。配对训练循环耗时 221.33 秒，含首次编译。 [运行环境](../verification/stage5/07-cross-rdg-history-fusion/environment.json) · [组件测试](../verification/stage5/07-cross-rdg-history-fusion/component.log) · [原版输出对齐](../verification/stage5/07-cross-rdg-history-fusion/official_alignment.json) · [训练报告](../verification/stage5/07-cross-rdg-history-fusion/training.json)

| DIV2K 验证 8 图 | 平均 PSNR（dB） | 相对原版（dB） | 平均 SSIM | PSNR 提高的图像 | 累计推理（s） |
|---|---:|---:|---:|---:|---:|
| 官方 EMA | 32.07353762 | — | 0.90059943 | — | 36.71 |
| 静态历史融合 | 32.07095562 | −0.00258200 | 0.90064036 | 0/8 | 37.66 |
| 动态历史融合 | 32.07096540 | −0.00257222 | 0.90063997 | 0/8 | 37.59 |

动态组比静态组高 0.00000978 dB。两组候选均未达到门槛。官方组的 MindSpore 张量分配峰值为 5.47 GB，两组历史融合均为 6.00 GB。累计推理时间包含形状首跑和输出回传。 [DIV2K 验收与逐图差异](../verification/stage5/07-cross-rdg-history-fusion/div2k-valid_acceptance.json) · [原版逐图](../verification/stage5/07-cross-rdg-history-fusion/official.csv) · [静态逐图](../verification/stage5/07-cross-rdg-history-fusion/static.csv) · [动态逐图](../verification/stage5/07-cross-rdg-history-fusion/dynamic.csv)

首跑驱动将标准输出与标准错误合并后误读环境警告，触发了官方 EMA 的 Set14 复跑。发现后终止进程，部分报告状态为 `complete=false`、逐图结果为 0 条，两个候选均未运行 Set14。上面的复跑命令改为直接读取 DIV2K 验收 JSON 的 `selected` 字段，第 08 轮驱动也使用这一读法。

云端执行窗口为 2026-11-27 11:01:11 至 11:12:36（北京时间）。退出后确认无 NPU 任务。完整日志、部分报告、逐步样本记录及两份分支 EMA 均备份到 `experiments/07-cross-rdg-history-fusion/run01/records_run01.tar.gz`，SHA-256 为 `e22426373a3849116f7d9bc9998b2f6026e2fddb09536aff0c74ebd879299a31`，两份 EMA 文件按各自元数据核对通过。源码包 SHA-256 为 `3acf861766a3a160fae1caee4bda73af6523fa8b2959371f714194e40144e1e7`，该源码版本通过本地 59 个 Python 文件的静态检查。 [退出时 NPU 状态](../verification/stage5/07-cross-rdg-history-fusion/after_npu.log)

## 分析

两组的平均 SSIM 各提高约 0.000041，同时八张图的 PSNR 全部小幅下降。动态与静态的平均 PSNR 几乎重合。这两项观察分别说明了增加历史残差分支的净效果，以及在相同样本与步数下增加动态评分的额外效果。

在用于诊断的末次训练裁剪上，动态 EMA 分给四个深度的平均权重约为 24.63%、24.70%、25.28% 和 25.39%，逐位置标准差为 0.00029–0.00041。动态评分虽然更新，实际混合仍接近全图共享的均匀权重。这限制了本轮对大幅动态重加权的检验。结论适用于冻结主干、输出端残差和固定短训预算。
