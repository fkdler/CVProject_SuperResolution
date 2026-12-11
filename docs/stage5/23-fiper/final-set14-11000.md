# DRCT-L-F-Small 第 11,000 步 Set14 冻结补测

[FIPER 研究索引](../23-fiper.md) · [第 11,000 步续训记录](stage-c-low-lr.md) · [结题实测总汇](../../Presentation&Report/final_report.md#模块四面向-drct-l-的轻量化隐式周期重建头重构探索drct-l-f-small)

2026-12-11 在单张 64 GiB 910B3 上完成片 4 O4。固定教师路第 11,000 步权重。官方 916 个 EMA 张量中，910 个逐张量核对后装入去掉原重建尾的主干，其中入口投影使用另外加载的 2 个 EMA 张量，新重建头加载 72 个 EMA 张量。两份 EMA 都通过归档 SHA-256、严格匹配与字节回读核对。使用与 Stage C 相同的每 64 HR 行条带解码，以 PYNATIVE FP32、`matmul_chunked` 单次整图前向。Y-PSNR 和 Y-SSIM 遵循 uint8、BT.601 Y、每边裁 4 个 HR 像素。

| 固定权重，Set14 全 14 图 | 平均 Y-PSNR（dB） | 平均 Y-SSIM |
| --- | ---: | ---: |
| 片 1 官方单视角 | 29.57983 | 0.800882 |
| DRCT-L-F-Small 11k | 29.14358 | 0.792181 |
| 逐图配对差值均值 | −0.43625 | −0.008701 |

展示图组 D 冻结使用 `img_001`、`img_005`、`img_014`。横排顺序为 Bicubic ×4、DRCT-L-F-Small 第 11,000 步、官方 DRCT-L 单视角和 GT。每组附含 ROI 定位框的全图、2 倍整数像素放大和各重建图的 Y-PSNR / Y-SSIM。原始 `fiper_11000.png` 与展示图均已校验并保存在本地 `experiments/final_visuals/slice4/Set14/`。全 14 图 JSON、CSV、权重审计和日志位于 `experiments/final-benchmark-r01/closeout/slice4-evidence/o4/`。[结题片 4 审计](../../verification/final-benchmarks/slice4-audit.json)
