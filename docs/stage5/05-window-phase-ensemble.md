# 05 · Swin 窗口起点自集成

## 思考与假设

DRCT 的 `16×16` 窗口按固定网格分区。不同起点会改变同一批像素的窗口邻居，因此输出在恢复坐标后仍可能有差异。Swin 原论文描述了移位窗口的跨窗机制。已有对视觉 Transformer 空间等变性的研究也指出，窗口分区会引入对平移的敏感性。本轮把不同分区视为不同的重建视角，检验合并它们能否减少误差。 [Swin Transformer](https://openaccess.thecvf.com/content/ICCV2021/html/Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.html) · [Making Vision Transformers Truly Shift-Equivariant](https://openaccess.thecvf.com/content/CVPR2024/html/Rojas-Gomez_Making_Vision_Transformers_Truly_Shift-Equivariant_CVPR_2024_paper.html)

固定官方 EMA、`matmul_chunked`、PYNATIVE FP32 和发布评测协议。比较以下全图等权平均方案。起点用 LR 的顶部、左侧补齐量表示。

| 方案 | 前向次数 | 起点和几何变换 |
|---|---:|---|
| 单视角 | 1 | 原点及原图方向 |
| D4 | 8 | 原点及八种几何变换，复用第 02 轮 |
| `phase4` | 4 | `(0,0)`、`(0,8)`、`(8,0)`、`(8,8)`，均为原图方向 |
| `phase8` | 8 | 四起点各做原图方向及水平翻转，与 D4 同前向预算 |
| `joint16` | 16 | `(0,0)` 和 `(8,8)` 各做完整 D4 |

以 DIV2K 验证集的 D4 为对照，入选方案须额外提高平均 PSNR 至少 0.02 dB、平均 SSIM 持平或提高，且超过半数样本的 PSNR 优于 D4。从合格方案中按平均 PSNR 冻结最高者，再测 Set14。主要检查发布的 Y/裁 4 结果。另用 Y/裁 32 观察去掉更宽外缘后收益的方向。

## 实现

每个起点先在 LR 图加相应量的上、左反射像素，再沿下、右补齐到窗口倍数。按已有 D4 顺序变换输入、推理并逆变换。去掉 SR 中对应的 `4×` 偏移和边缘后，在同一坐标系以 FP32 平均。这个方法同时改变窗口起点和边界上下文。裁 32 诊断可以削弱外缘像素对指标的直接影响。

验证集组合共 20 个不同前向。每图只计算这些视角各一次，重复视角在各方法之间共享。设备保留每个方法的累计和。计时记录方法所用视角的同步前向之和，包含首跑，来自同一个共享进程。复跑时先按既有操作单核对云环境，再用新运行编号。

```bash
. /usr/local/Ascend/cann-8.5.2/set_env.sh
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
run="$PWD/experiments/05-window-phase-ensemble/run01"
python -m pytest tests/test_phase_ensemble.py tests/test_self_ensemble.py --ms-mode pynative -q -ra
python -m tools.phase_study "$run" --split div2k-valid
if python -S -c 'import json, sys; sys.exit(not json.load(open(sys.argv[1]))["accepted"])' "$run/div2k-valid/summary.json"; then
  python -m tools.phase_study "$run" --split set14
fi
```

## 结果

`run01` 首图计算后在日志写入处因缺少 `json` 导入中断。补充导入后重开 `run02`，原视角、数据、评价和门槛均沿用预先设定。Ascend PYNATIVE FP32 下 4 项几何测试通过，覆盖奇数非方形图像、窗口起点复位、D4 逆变换和 20 个独立前向的计数。 [几何测试](../verification/stage5/05-window-phase-ensemble/geometry.log) · [运行环境](../verification/stage5/05-window-phase-ensemble/environment.json)

| DIV2K 验证 8 图 | 平均 PSNR（dB） | 相对 D4（dB） | 平均 SSIM | Y/裁 32 PSNR（dB） | 视角前向总和（s） |
|---|---:|---:|---:|---:|---:|
| 单视角 | 32.07354 | −0.06784 | 0.900599 | 31.98714 | 36.38 |
| D4 | 32.14138 | — | 0.901305 | 32.05489 | 220.78 |
| `phase4` | 32.11330 | −0.02808 | 0.900960 | 32.02725 | 116.86 |
| `phase8` | 32.13492 | −0.00646 | 0.901191 | 32.04872 | 223.57 |
| `joint16` | 32.14957 | +0.00819 | 0.901376 | 32.06351 | 438.85 |

D4 均值与第 02 轮在同一批图上的实测一致。`joint16` 的 8 张图均优于 D4，平均增益低于预设 0.02 dB，本轮在验证集结束。20 个共享视角的全量评测循环用时 672.15 秒，共享进程 MindSpore 张量分配峰值 5.93 GB、内存池保留峰值 11.34 GB。这个峰值适用于共跑流程。 [五组汇总](../verification/stage5/05-window-phase-ensemble/div2k-valid_summary.json) · [单视角](../verification/stage5/05-window-phase-ensemble/single.csv) · [D4](../verification/stage5/05-window-phase-ensemble/d4.csv) · [phase4](../verification/stage5/05-window-phase-ensemble/phase4.csv) · [phase8](../verification/stage5/05-window-phase-ensemble/phase8.csv) · [joint16](../verification/stage5/05-window-phase-ensemble/joint16.csv)

正式 `run02` 云端窗口为 2026-11-26 00:44 至 00:57（北京时间）。日志、各视角摘要、完整逐图结果和首次中断记录归档于 `experiments/05-window-phase-ensemble/run02/records_run02.tar.gz`，SHA-256 为 `e3154396c173824da2c6f314caea16286f79e1d858a8d342f91c812b53a3e68a`。原源码包 SHA-256 为 `379969488f55b5785b9815a7e229758c66a0e45fd92ab56545de8f7d45531c8e`，复跑替换的 `tools/phase_study.py` SHA-256 为 `a53ca0c850b281a40a05ee5b8b2d16c5bb615c1f3c712eae36055c151486e7cc`。

## 分析

原点网格之外的重建确实提供了可用于平均的差异。四个窗口起点相对单视角约提高 0.04 dB。同为八次前向时，完整几何变换在这批图上的平均结果略高于四起点加水平翻转。把第二个起点的完整 D4 加入后，逐图收益一致，但为它多做八次前向得到的边际增益很小。

`joint16` 相对 D4 在 Y/裁 32 上仍提高 0.00862 dB，说明收益发生在去掉更宽外缘后的区域。窗口起点和反射上下文同时变化，现有结果能定位到这类视角的合并效果，无法分别估计窗口分区与边界上下文的贡献。
