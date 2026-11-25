# 03 · ViT 式 patch token 重建分支

## 思考与假设

DRCT-L 的移位窗口逐层扩展信息传播范围。一条直接的跨图块路径可能让模型在重建时更容易利用远处的重复纹理或边缘。ViT 将图像划分为 patch token，再对整个序列做自注意力。本轮把这个思路用于低分辨率重建特征，让全局 token 为已有空间特征提供上下文。 [ViT 原论文](https://arxiv.org/abs/2010.11929)

比较三组单视角结果。第一组为冻结的官方转换 EMA。第二、三组在同一主干上加等结构、等参数的局部和全局 patch token 残差分支。局部组通过 mask 将注意力限制在不重叠的 2×2 token 小组，全局组容许全部图块交互。两组共享数据、随机初值和主干输出，分别用 ReferenceAdam 更新 128 步，比较第 128 步的分支 EMA。官方权重用于衡量新增分支的净收益，局部分支用于衡量扩大注意力范围的净收益。

DIV2K 固定 32 张训练图、8 张验证图，训练为 batch 1、LR 64×64、RGB L1、学习率 1e-4，EMA 0.95。评测采用同一个 `matmul_chunked` 后端、PYNATIVE FP32 及发布协议 uint8 / BT.601 Y / HR 裁 4。预设门槛为全局分支的平均 PSNR 比官方高至少 0.05 dB、比局部分支高至少 0.01 dB，且全局比官方平均 SSIM 持平或提高并在超过半数图像上提高 PSNR。全部通过才冻结候选并测 Set14。

## 实现

分支读取原重建器进入上采样前的 64 通道 LR 特征。先逐点投影为 32 通道，每个 16×16 网格平均成一个 token。一次四头自注意力和一层 FFN 混合 token，双线性插值后的上下文经 `tanh` 调制保留逐点空间细节的局部特征。48 个亚像素通道经 PixelShuffle ×4 生成 RGB 残差。输出投影零初始化，两种分支在开始训练时与官方输出完全一致。主干每个样本仅算一次，得到两组共同使用的特征和监督目标 `HR − SR_baseline`。 [MindSpore 2.7.2 插值接口](https://www.mindspore.cn/docs/en/r2.7.2/api_python/ops/mindspore.ops.interpolate.html)

云端在独立项目目录中使用已有的官方转换权重、DIV2K 和 Set14。小型测试覆盖非方形网格的零初值与 ×4 输出，另构造已知远处 token 变化验证两种注意力的作用范围。复跑使用新运行编号。

```bash
set -e
. /usr/local/Ascend/cann-8.5.2/set_env.sh
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
run="$PWD/experiments/03-vit-patch-adapter/run01"
plan=configs/stage5_03_vit_patch_adapter.json
mkdir -p "$run"
python -m tools.probe_cloud --run-check --output "$run/environment.json"
python -m pytest tests/test_patch_adapter.py --ms-mode pynative -q -ra
python -m tools.verify_alignment --checkpoint weights/drct_l_x4_params_ema.ckpt \
  --bundle /home/ma-user/work/drct_ms/experiments/reference_bundle --mode pynative \
  --report "$run/official_alignment.json"
python -m tools.train_patch_adapter --output "$run/training"
python -m tools.experiment evaluate --plan "$plan" --conv-backend matmul_chunked \
  --output "$run/div2k-valid_official"
for group in local global; do
  python -m tools.experiment evaluate --plan "$plan" --conv-backend matmul_chunked \
    --patch-adapter "$run/training/${group}_ema.ckpt" --output "$run/div2k-valid_$group"
done
# 返回 3 表示实验已完成，候选未达画质门槛。
python -m tools.audit_patch_adapter "$run" --split div2k-valid
python -m tools.experiment evaluate --plan "$plan" --split set14 --conv-backend matmul_chunked \
  --output "$run/set14_official"
python -m tools.experiment evaluate --plan "$plan" --split set14 --conv-backend matmul_chunked \
  --patch-adapter "$run/training/global_ema.ckpt" --output "$run/set14_global"
python -m tools.audit_patch_adapter "$run" --split set14
```

## 结果

`run01` 使用 Ascend 910B4、MindSpore 2.7.2、CANN 8.5.2 和 PYNATIVE FP32。三项分支组件测试通过。原版整网在 32×48 和 64×64 上均通过官方 PyTorch 参考对齐。两组各新增 12,208 个参数，初始输出均与原版逐元素相同。两组完成 128 步，每步 16 个梯度张量全部有限，注意力权重均有更新。主干参数哈希跨训练一致，两份 EMA 严格回读后逐参数一致。共享训练循环用时 134.16 秒，MindSpore 张量分配峰值为 569,351,168 B。 [运行环境](../verification/stage5/03-vit-patch-adapter/environment.json) · [原版输出对齐](../verification/stage5/03-vit-patch-adapter/official_alignment.json) · [训练报告](../verification/stage5/03-vit-patch-adapter/training.json)

| DIV2K 验证 8 图 | 平均 PSNR（dB） | 相对原版（dB） | 平均 SSIM | PSNR 提高的图像 | 累计推理（s） |
|---|---:|---:|---:|---:|---:|
| 官方 EMA | 32.07353762 | — | 0.90059943 | — | 36.62 |
| 局部 patch token 分支 | 32.07346922 | −0.00006840 | 0.90060726 | 2/8 | 37.62 |
| 全局 patch token 分支 | 32.07345946 | −0.00007815 | 0.90060471 | 1/8 | 37.53 |

全局组仅通过 SSIM 持平或提高这一项门槛，按预设规则在 DIV2K 结束，本轮 Set14 未运行。三组 MindSpore 张量分配峰值均为 5,473,725,440 B，内存池保留峰值均为 8,220,835,840 B。累计推理耗时包含形状首跑和输出回传。 [DIV2K 验收与逐图差异](../verification/stage5/03-vit-patch-adapter/div2k-valid_acceptance.json) · [官方 EMA](../verification/stage5/03-vit-patch-adapter/div2k-valid_official.csv) · [局部分支](../verification/stage5/03-vit-patch-adapter/div2k-valid_local.csv) · [全局分支](../verification/stage5/03-vit-patch-adapter/div2k-valid_global.csv)

云端运行窗口为 2026-11-25 23:21 至 23:30（北京时间），退出后确认 NPU 无运行进程。日志、训练逐步记录、完整评测报告及两份分支 EMA 已备份到 `experiments/03-vit-patch-adapter/run01/records_run01.tar.gz`，SHA-256 为 `790ba2fe77f16e0d0bc6b674be75ac8bc474698a23d68111a827c97e687ec780`，分支权重哈希另行核对通过。同目录 `source.tar` 的 SHA-256 为 `f4324d157484ddba568185f1c801cb47ae67df44a2d6515e43bbe002e54e3904`。本地静态检查覆盖 47 个 Python 文件。

## 分析

在相同初始化、样本和参数量下，把注意力从 2×2 token 小组扩大到全图，平均 PSNR 仍与局部组和原版几乎重合。组件测试确认了跨图块信息能传到远处，但这条路径经过短训后未转化为画质增益。

这个分支用 16×16 区域的平均特征生成 token，再以通道调制影响局部重建，能传递的主要是区域级上下文。训练裁剪中只有 16 个 token，最大验证图则有 960 个，注意力看到的序列规模和内容分布相差较大。粗粒度上下文、序列规模差异以及冻结主干后的短训都是解释这一结果的可能因素，本轮未逐项分离。结论限定在此结构和训练预算下。
