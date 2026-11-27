# 09 · 按亚像素相位融合 D4 预测

## 思考与假设

第 02 轮在 Set14 得到 +0.06031 dB，第 05 轮把 D4 前向数翻倍只在 DIV2K 多得 0.00819 dB。本轮固定八个几何视角，检验同一 HR 像素在各视角的原生亚像素位置能否预测可跨图复用的误差差异。

几何自集成已有 EDSR 先例，亚像素卷积已有周期性位置与通道的对应关系，图像恢复中也已有自适应集成。这里提出的课程项目贡献是用 DRCT-L ×4 的相位坐标约束融合权重，并直接检验这种坐标信息的额外价值。已有末层卷积会混合邻域，相位与误差之间的关系需要测量。 [EDSR](https://arxiv.org/abs/1707.02921) · [亚像素卷积](https://arxiv.org/abs/1609.05158) · [自适应集成先例](https://openaccess.thecvf.com/content_CVPRW_2019/papers/NTIRE/Li_Adapting_Image_Super-Resolution_State-Of-The-Arts_and_Learning_Multi-Model_Ensemble_for_Video_CVPRW_2019_paper.pdf)

## 实现

HR 坐标按行列模 4 得到相位。例如水平翻转把列相位 0 映到 3。八个预测先逆变换到同一 HR 坐标，再按各自前向时的原生相位分组。同组平均，每组权重非负，同一输出位置的组权重和为 1。旋转与翻转将 16 种相位划分为角、边、内侧三个集合，分别有 4、8、4 个成员。每个集合共享一张权重表，共有 13 个自由度。权重通过训练图上成对预测的亮度残差二阶矩估计，保留不同视角同时出错的相关性。

沿用既有云端环境和官方 EMA。固定 32 张 DIV2K 训练图，每图 4 个 LR64 裁剪，按排序后的图像 ID 交替分为 16 张拟合和 16 张留出。三个方案共享全部 1,024 次前向，比较等权 D4、全图固定的八视角权重和相位权重。留出图的 HR 只用于打分。用非方形像素标记验证八个视角的相位复位，再对全部 32 图检查两种表示下等权 D4 的亮度 MSE 一致性。每次复跑递增运行编号。

```bash
. /usr/local/Ascend/cann-8.5.2/set_env.sh
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=2
python -m tools.probe_cloud --run-check --output experiments/09-subpixel-phase-fusion/run03/environment.json
python -u -m tools.probe_subpixel_fusion --output experiments/09-subpixel-phase-fusion/run03/pilot
```

预实验按连续亮度、HR 裁 4 打分，同图四块合计 MSE 后计算 dB。相位组相对等权平均提高至少 0.01 dB、优于全局权重且至少 9/16 图改善，才将拟合权重原样冻结到全图验证。正式 DIV2K 八图沿用 uint8 / BT.601 Y / 裁 4，要求相对等权 D4 平均提高至少 0.02 dB、平均 SSIM 持平或提高、至少 5/8 图改善并超过全局权重。通过后才测 Set14，同时记录逐图与推理代价。

## 结果

`run01` 在完成 128 个裁剪后写报告时中断。相位分组键中保留了 NumPy 整数，JSON 写入器拒绝了该类型。`run02` 改用 Python 整数生成分组键，复用同一拟合规则和门槛。两次运行的样本清单逐字节一致，128 个批次哈希各不相同。 [首跑失败日志](../verification/stage5/09-subpixel-phase-fusion/run01_serialization_failure.log)

`run02` 在 Ascend 910B4、MindSpore 2.7.2、CANN 8.5.2 上使用 PYNATIVE FP32、HF32 关闭及 `matmul_chunked`。官方 EMA 通过严格加载，八个相位映射通过矩形像素标记对照，拟合器通过内点和边界两个解析测试。1,024 次前向及拟合统计循环耗时 270.70 秒，MindSpore 张量分配峰值为 0.570 GB，内存池保留峰值为 0.688 GB。 [运行环境](../verification/stage5/09-subpixel-phase-fusion/environment.json) · [逐图指标、权重与哈希](../verification/stage5/09-subpixel-phase-fusion/pilot_report.json)

| 方案 | 拟合 16 图平均 PSNR（dB） | 拟合相对 D4（dB） | 留出 16 图平均 PSNR（dB） | 留出相对 D4（dB） | 留出 PSNR 提高 |
|---|---:|---:|---:|---:|---:|
| 等权 D4 | 30.821102 | — | 29.865712 | — | — |
| 全局视角权重 | 30.821319 | +0.000217 | 29.865301 | −0.000411 | 5/16 |
| 亚像素相位权重 | 30.821166 | +0.000064 | 29.865469 | −0.000243 | 3/16 |

以上为训练拆分裁剪上的连续 BT.601 Y / HR 裁 4 指标。相位组在留出图上比全局权重高 0.000168 dB，只有这一项通过。相对等权 D4 的增益和改善图数均低于门槛，本轮结束于预实验，DIV2K 全图和 Set14 均未评测。 [门槛检查与逐图差异汇总](../verification/stage5/09-subpixel-phase-fusion/pilot_summary.json)

两次运行的云端窗口分别为 2026-11-27 19:12:02 至 19:18:27、19:19:38 至 19:25:12（北京时间）。日志、完整样本清单和报告归档于 `experiments/09-subpixel-phase-fusion/runNN/records_runNN.tar.gz`，校验值见下表。运行结束后确认 NPU 无活动进程。 [NPU 状态](../verification/stage5/09-subpixel-phase-fusion/after_npu.log)

| 运行 | 源码包 SHA-256 | 结果归档 SHA-256 |
|---|---|---|
| `run01` | `5bbd3c2e94d88e80fde69053cd9f2ea5f3874c67d819a5a42e12064c20b15553` | `3a1e825b37920a4215652894d496a4ece87952b143ac50049e73096e75a88b09` |
| `run02` | `10599e66f179abf57b08da7a4c2044e1649607eeaccb2723aa2980198f04b029` | `7d201d1b588f632451f555991d41c895295822bbe43e3b4fff9bffd6e3a3a82c` |

## 分析

拟合得到的边缘相位权重分布在 6.89% 至 17.70%，覆盖等权值 12.5% 两侧。使用这张相位表在拟合图上的平均 PSNR 只提高 0.000064 dB。在留出图上，相位组最大的逐图收益为 0.000087 dB。每次剔除一张留出图再取均值，增益仍介于 −0.000265 至 −0.000203 dB。结果显示，在当前样本和固定凸融合设定下，原生亚像素位置提供的误差信息不足以改善等权 D4 的画质。
