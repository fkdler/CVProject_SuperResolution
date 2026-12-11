# 结题补测片 2 与片 3 四卡评测

两片使用第 14 轮冻结的 `four_normalized`。任务池为 Set5 5 张、BSD100 100 张、DIV2K-24 24 张、Set14 展示图 3 张和 Urban100 100 张，共 232 张。所有任务按原始 LR 面积降序排列，面积相同时保留数据清单顺序。第 `i` 项分配给第 `i % N` 个进程。

每个进程在绑定的 `ASCEND_RT_VISIBLE_DEVICES` 上独立加载一次官方 EMA，依次评测本分片的整图。PYNATIVE FP32、`matmul_chunked`、单图 batch 1、四起点和 D4 累加顺序沿用单卡入口。分片目录和工作目录独立，使用各自的文件锁。每张图的记录和白名单预测完整落盘后更新断点。

| NPU | 图数 | 累计 LR 像素 |
|---|---:|---:|
| 0 | 58 | 2,601,572 |
| 1 | 58 | 2,545,670 |
| 2 | 58 | 2,522,360 |
| 3 | 58 | 2,491,716 |

## 运行与合并

本次在 `notebook-89ee-910B3` 上确认四张 64 GiB 910B3，复用原 `/home/ma-user/work/drct-final-r01`。同卷复用输入数据、官权 EMA、已验收的片 1 基线与展示素材。若在新卷部署，`tools.build_cloud_bundle --slice1-results` 可将合并所需的五份官方报告、片 1 成员清单和代表图源素材随源码打包。

```bash
root=/home/ma-user/work/drct-final-r01
cd "$root/slice23-code/drct_ms"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
py=/home/ma-user/anaconda3/envs/MindSpore/bin/python
"$py" -u -m tools.evaluate_final_benchmarks --slice 23 --num-shards 4 --launch-shards \
  --data "$root/datasets" --output "$root/results"
"$py" -u -m tools.evaluate_final_benchmarks --slice 23 --num-shards 4 --merge-shards \
  --data "$root/datasets" --output "$root/results"
```

重试单个分片时用 `--shard-index k` 和 `ASCEND_RT_VISIBLE_DEVICES=k`，保留原 `--num-shards` 和输出根路径。新卷可在启动和合并时分别用 `--baseline` 指定源码包展开的 `slice1-reference`。

合并按各数据集原始清单顺序写出 `report.json` 与 `per_image.csv`，逐图关联已验收的官方单视角。Set14 三张展示图使用 `four_normalized-visuals` 路径。写回前复核三个 Set14 锚点与历史四起点评测记录的 PSNR 和 SSIM。展示 A/B 的排版、ROI 定位和两种热力图在合并时由同一入口生成。覆盖和成品 SHA-256 记录在 `slice23-merge.json`。


## 片 2 与片 3 实测

北京时间 14:50:26 至 15:11:49 完成，总墙钟 21 分 23 秒，四个 worker 全部结束用时 21 分 10 秒。四卡各完成 58 张，合计 7,424 次前向，四个进程均正常退出。

逐图审计验证 232 条合并记录与各分片原始记录相等，顺序与各自清单一致。与片 1 配对时核对 HR/LR 文件哈希，逐行复算 PSNR 和 SSIM 的差值。Set14 三张展示图的四起点 PSNR 与 SSIM 均与第 14 轮全量记录逐项完全一致。本批 Set14 数值仅描述三张展示图，结题总表使用历史全 14 图结果。

| 基准 | 图数 | 32× PSNR / SSIM | ΔPSNR 对官单 | ΔPSNR 对 D4 | ΔSSIM 对 D4 | 对 D4 PSNR 涨图 |
| --- | --- | --- | --- | --- | --- | --- |
| Set5 | 5 | 33.35979 / 0.9076509 | +0.09644 | +0.01792 | +0.00009 | 5/5 |
| Set14 | 3 | 25.50354 / 0.7121219 | +0.07179 | +0.01051 | +0.00040 | 3/3 |
| BSD100 | 100 | 28.16204 / 0.7548256 | +0.04923 | +0.00835 | +0.00022 | 85/100 |
| Urban100 | 100 | 29.02746 / 0.8527118 | +0.24549 | +0.03713 | +0.00049 | 96/100 |
| DIV2K-24 | 24 | 30.55078 / 0.8340419 | +0.06291 | +0.01090 | +0.00019 | 24/24 |

四个完整基准的 32× 平均 PSNR 和 SSIM 均高于等权 D4。Urban100 增益最大，平均 PSNR 再提高 0.03713 dB、96/100 张提高，SSIM 在 97/100 张提高。DIV2K-24 的 24 张图两项均提高。

ΔPSNR 单位为 dB。六张代表图已补齐 32× SR、双热力图、定位框与六列 ROI 对比，各自的原始 PNG 均已核验。四张 NPU 退出后均无运行进程。[逐图报告](../experiments/final-benchmark-r01/slice23/evidence/reports/) · [展示 A/B](../experiments/final_visuals/slice23/) · [机器可读验收](verification/final-benchmarks/slice23-audit.json) · [归档校验](verification/final-benchmarks/slice23-records.sha256)
