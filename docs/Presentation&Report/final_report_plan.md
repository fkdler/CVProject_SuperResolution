# DRCT-L ×4 结题补测执行计划与云端迁移交接（存档）

> 归档日期：2026-12-11。本文件由原 `docs/final_report_plan.md`（计划部分）、`docs/final_report_cloud_migration.md`、`docs/final_report_slice0.md` 及各切片执行规程精简合并而成，用于**存档最终补测的设计方案、数据/权重锁定与云端复跑入口**。
>
> **全部最终实测成绩、消融汇总、结论与素材索引已统一收归至核心主文档：[结题实测总汇（`final_report.md`）](final_report.md)**；汇报规划见 [PPT 制作内容参考](PPT制作内容参考.md)。

---

## 一、结题补测目标与学术红线

为将 Stage1–Stage5（含 26 轮优化与消融）收束为面向课程论文与答辩的四大核心领域，并补齐此前仅覆盖 Set14（14 图）与 DIV2K 验证子集（8 图）的评测广度，制定一套**零新训练（注：后期另行追加了一项独立预注册的第 26 轮臂 A 续训）、严格冻结模型、一次性多基准评测**的结题补跑方案。

### 1. 统一评测协议与学术红线

- **评测主协议**：全图 PYNATIVE FP32 推理（`matmul_chunked` 后端，关闭 HF32）→ `clamp [0,1]` / `×255` / `round` / `uint8` → BT.601 Y 通道 → 每边裁 4 HR 像素 → 逐图 PSNR / SSIM 算术平均。
- **防泄漏原则**：Set5、Set14、BSD100、Urban100 与 DIV2K 预留 24 图仅用于已锁定模型的一次性最终评测，绝不依据测试集结果回调采样比例、`α`、学习率或融合权重。
- **统一参照口径**：所有 `ΔPSNR` / `ΔSSIM` 严格相对本仓库实测官方 EMA 单视角或 D4 基线计算，不混用论文表 1 参考值（如 `29.54 / 0.8025`）。
- **本地与云端边界**：本地仅执行纯文本源码编辑、静态检查与文件哈希校验；全部模型前向、像素解码、指标计算与图像渲染均在华为云 ModelArts 昇腾实例完成。

### 2. 目标测试集清单（排除 Manga109）

全部 243 对图（486 个 PNG）在补测片 0 逐文件完成 SHA-256、字节数、8-bit PNG 头、解码尺寸与 ×4 比例锁定，摘要固定于 [`configs/final_benchmarks_x4.json`](../../configs/final_benchmarks_x4.json)，上传校验单见 [`upload.sha256`](../verification/final-benchmarks/upload.sha256)。

| 测试集 | 图像数 | 评测定位 | 来源与锁定状态 |
|---|---:|---|---|
| **Set5** | 5 | 经典基准标配，与论文表 1 对齐 | SelfExSR 固定提交 `8f6dd8c1d20cb7e8792a7177b4f6fd677633f598` 的 `image_SRF_4` 配对 PNG（已验收） |
| **Set14** | 14 | 复用 Stage3 基线；补测第 26 轮单次前向、O3 边界诊断与 O4 FIPER 11k | 同上，复用 [`configs/set14_source.json`](../../configs/set14_source.json) 原文件（已验收） |
| **BSD100** | 100 | 自然场景跨图泛化（LR 约 120×80） | SelfExSR 同固定提交 `image_SRF_4`（已验收） |
| **Urban100** | 100 | 核心高频试金石（密集建筑直线与周期栅格） | SelfExSR 同固定提交 `image_SRF_4`（已验收） |
| **DIV2K-24** | 24 | 消除历史 8 图样本小 / 被 `0892` 主导的质疑 | FIPER 预留冻结清单 [`holdout-manifest.json`](../verification/stage5/23-fiper/holdout-manifest.json)，24 对 HR 与 ×4 LR 精确对齐，modcrop 为 0 |

---

## 二、待补测方法与权重资产核查

| 编号 | 方法 / 任务 | 归属模块 | 计划级别 | 所需权重与来源 | 执行状态 |
|---|---|---|---|---|---|
| **M1** | 官方 EMA 单视角（1×）+ `matmul_chunked` | 模块一 / 总基线 | 必跑 | 官方 EMA `drct_l_x4_params_ema.ckpt`（110.37 MB） | ✅ 片 1 完成 |
| **M2** | `2×` 水平翻转 / `3×` 固定三视角 `[0,3,6]` / `4×` 四旋转 / `8×` 等权 D4 | 模块二（帕累托前沿） | 必跑 | 复用 M1（共享 1 次 8 视角 D4 前向零重复计算） | ✅ 片 1 完成 |
| **M3 / M4** | 第 26 轮臂 A / 臂 B（第 512 步 α=1.0 实时权重，1×） | 模块三 | 必跑 | `step512_{A,B}_model.ckpt`（旧卷导出回读 916 张量） | ✅ 片 1 完成 |
| **M5** | 第 14 轮官方正交四窗口起点按轴渐变（`four_normalized`，32×） | 模块二（PSNR 旗舰） | 必跑 + Urban100 强推 | 复用 M1（16 HR 边距 + 48 HR 渐变） | ✅ 片 2/3 四卡完成 |
| **M6** | 代表图像可视化素材（Bicubic / 官单 / 26-B / D4 / 32× / GT） | 视觉展示（图组 A/B） | 必跑 | 复用 M1–M5；白名单 Set14 `img_001/005/014` 与 Urban100 `img_001/010/076` | ✅ 片 1–3 完成 |
| **O1** | 第 26 轮 `0.5A + 0.5B` Model Soup（1×） | 模块三 | 可选 | 内存平均 M3 + M4 | ⏸️ 未执行（改执行臂 A 单臂扩训） |
| **O2** | 第 14 / 17 轮双权重融合（40×，SSIM 旗舰） | 模块二 | 可选 | 第 12 轮 EMA 本地已有；第 16 轮 EMA 在旧 910B3 卷未找到 | ⏸️ 未执行（保留 Set14 / DIV2K-8 历史实测） |
| **O3** | 第 19 轮窗口边界误差跨集诊断（Set14 / Urban100） | 模块二（机理验证） | 可选 | 复用 M1（原相位 + 水平/垂直右移下移 4 LR 像素） | ✅ 片 4 完成 |
| **O4** | 第 23 轮 `DRCT-L-F-Small`（第 11,000 步）Set14 补测与图组 D | 模块四 | 可选 | 官方主干 910 张量 + 第 11,000 步入口投影 2 张量 + 分解头 72 张量 | ✅ 片 4 完成 |
| **E1** | 第 26 轮臂 A 单臂续训（512→1536 步）与五基准冻结 1× 补测 | 模块三（追加收官） | 追加完成 | 从 A-512 完整状态恢复 3,667 张量续训，按历史八图预注册规则锁定 1536 步 EMA | ✅ 独立阶段完成 |

---

## 三、旧工作卷迁移与切片化执行总览

### 1. 旧卷资产迁移（`notebook-7d75-910B3` → `notebook-89ee-910B3`）

- **旧卷归档验收**：2026-12-11 从旧账号 49 GiB 工作卷完成第 24、25、26 轮轻量证据、第 26 轮 A/B 第 512 步完整状态（各 441.5 MB）及 4 份纯推理权重（各 110.37 MB）迁移，双端 SHA-256 共通过 **2,879 项**（净拉取约 1.24 GiB）；本地另从官方 DIV2K 验证 ZIP 整理并核验 100 对图与 24 对预留包。详见 [`experiments/cloud-migration-backup-manifest.json`](../../experiments/cloud-migration-backup-manifest.json)。
- **第 26 轮第 512 步完整状态 SHA-256**：
  - 臂 A：`9d91da655a95c8041891f691775da3c4853188fdbdf1f0194f1d74c9fe6533ab`
  - 臂 B：`b6bee6a878021b6da46e424ee42c5e2d02a1c6ad36156d96041db2d6eeda1862`
- **新账号环境锁定**：`notebook-89ee-910B3`，Python 3.11.10、MindSpore 2.7.2、CANN 8.5.2、Ascend 910B3（64 GiB，片 2/3 使用 4 卡并行），云端工作根目录 `/home/ma-user/work/drct-final-r01`。环境与合成组件检查证据见 [`slice0-environment.log`](../verification/final-benchmarks/slice0-environment.log) 与 [`slice0-components.txt`](../verification/final-benchmarks/slice0-components.txt)。

### 2. 分切片执行记录与复跑入口

| 切片 | 执行硬件与墙钟 | 执行内容与核心入口 | 机器可读验收证据 |
|---|---|---|---|
| **补测片 0**<br>数据锁定与预检 | 单卡 910B3<br>DRCT-L 前向 0 次 | 核验 243 对图（486 PNG）及 3 份权重严格加载 916 参数，完成共享 D4、四起点渐变与 300 DPI 出图合成检查；入口 `tools.evaluate_final_benchmarks` | [`slice0-preflight.json`](../verification/final-benchmarks/slice0-preflight.json) |
| **补测片 1**<br>五基准 1×–8× + R26 A/B | 单卡 910B3<br>37 分 15 秒（2,235 s） | 243 图 ×（官方 8 视角共享 + A/B 各 1×），共 2,430 次前向、1,701 行逐图指标；输出 36 张原始视觉图与帕累托图；命令 `python -u -m tools.evaluate_final_benchmarks --slice 1` | [`slice1-audit.json`](../verification/final-benchmarks/slice1-audit.json) · [`slice1-scores.csv`](../verification/final-benchmarks/slice1-scores.csv) |
| **补测片 2 & 3**<br>四卡 32× 旗舰与展示 A/B | 四卡 910B3 并行<br>21 分 23 秒（1,283 s） | 232 图（Set5/BSD100/DIV2K-24/Urban100 全量 + Set14 3 张展示图）按 LR 面积降序轮询均分 4 卡（每卡 58 图、面积极差 4.41%），合计 7,424 次前向；命令 `--slice 23 --num-shards 4 --launch-shards` / `--merge-shards` | [`slice23-audit.json`](../verification/final-benchmarks/slice23-audit.json) · [`slice23-records.sha256`](../verification/final-benchmarks/slice23-records.sha256) |
| **补测片 4**<br>精选 O3 + O4 | 单卡 910B3<br>6 分 01 秒 | O3（Set14 42 前向 + Urban100 300 前向移窗边界诊断）+ O4（FIPER 11k 分解头 Set14 14 图单次前向 + 3 组展示图组 D）；入口 `tools.evaluate_final_slice4` | [`slice4-audit.json`](../verification/final-benchmarks/slice4-audit.json) |
| **收官追加**<br>R26 臂 A 512→1536 步扩训 | 单卡 910B3<br>1 小时 09 分 43 秒 | 恢复 A-512 共 3,667 张量续训两段至 1536 步（学习率余弦 `1.5e-6 → 3e-7`），仅凭历史 DIV2K-8 预注册规则锁定 1536 步 EMA，一次性评测五基准 243 图 1× 并输出 6 组代表图与热力图；入口 `tools.train_stage5_26_extension` / `tools.evaluate_stage5_26_extension` | [`r26-a-ext-audit.json`](../verification/final-benchmarks/r26-a-ext-audit.json) |

---

## 四、汇报展示图组与核心表格设计规格（原始设计留档）

1. **图组 A（核心画质横向对比，必出）**：Set14（`img_001 / 005 / 014`）与 Urban100（`img_001 / 010 / 076`）全图红框定位 + 6 列整数倍最近邻无损 ROI 放大（`Bicubic ×4 | 官方 1× | R26 B 1× | D4 8× | 四起点 32× | GT`，另附独立 `R26 A-1536` 原图）。
2. **图组 B（误差改善热力图，必出）**：绝对亮度误差改善图 $\Delta E = |Y_{\text{官单}} - Y_{\text{GT}}| - |Y_{\text{改进}} - Y_{\text{GT}}|$，含 B1（四起点 32× 叠加 64×64 HR 窗口网格线）与 B2（第 26 轮 B 及 A-1536 改善热力图）。
3. **图组 C（定量机理与性能图表，必出，4 张）**：C1（`matmul` vs `matmul_chunked` 显存/延迟双轴图）、C2（推理延迟 vs PSNR 帕累托曲线，含 `1×–32×` 与 Oracle 上界）、C3（DIV2K vs LSDIR 残差 Y-MSE 分布 + WiSE-FT / 扩训演进曲线）、C4（`DRCT-L-F-Small` 0→11,000 步分阶段演进曲线）。
4. **图组 D（重建头定性对比，可选已出）**：Set14 `img_001 / 005 / 014` 横排 `Bicubic ×4 | DRCT-L-F-Small 11k | 官方 1× | GT` 局部放大。
5. **核心表格蓝图**：表 1（复现审计与系统性能）、表 2（五基准核心总成绩单）、表 3（单次微调机理消融）、表 4（`DRCT-L-F-Small` 分阶段演进）。具体实测数据与逐项来源均已汇入 [结题实测总汇（`final_report.md`）](final_report.md)。
