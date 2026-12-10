# Stage5 第 26 轮 LSDIR 样本外高清数据与大视野精修计划

## 研究问题与动机

此前第 03–25 轮的所有权重训练实验均只在 `DIV2K 0001–0800` 上采样更新。据 [官方源码分析](../source_analysis.md#6-数据训练配置与论文差异)，公开权重 `DRCT-L_X4.pth` 的二阶段训练在 `DF2K`（`DIV2K 800 图 + Flickr2K 2,650 图`）上开启翻转与旋转增强运行了 250,000 步，`DIV2K 0001–0800` 属于该模型已高度拟合的**样本内训练集（In-Sample Split）**。这带来两项结构性制约：

1. **样本内残差枯竭**：冻结主干在 `DIV2K 0001–0800` 上的预测残差已被充分压缩，不能代表模型在未见图像上的真实泛化误差与窗口边界伪影，限制了外挂残差支路（第 03、07、08、19、20、22、23 轮）的可学信号。
2. **子集分布收窄**：仅在 `DF2K` 的 23.2% 子集上继续全网微调，未引入任何新视觉模式，容易导致分布微偏（表现为多轮中 `0892` 单独上升、其余 5–7 张验证图微降）。

DRCT 原作者团队在 NTIRE 2024 超分竞赛方案（[官方源码分析 §6](../source_analysis.md#作者团队的卡数与软件记录)）中强化 `DRCT-L` 的核心手段，正是引入公开基准权重未曾见过的 **`LSDIR`（Large Scale Dataset for Image Restoration, CVPRW 2023）** 无损高清纹理数据并配合第二阶段 **MSE** 优化。本轮在不改变主评测协议（理想 `bicubic ×4`、uint8、BT.601 Y、HR 裁 4、单次前向）的前提下，检验 **样本外 `LSDIR` 高频数据 + `LR96` 大视野 + `RGB MSE` + `WiSE-FT` 权重插值** 能否带来跨图一致的单次前向画质提升。[阶段性机理复盘](synthesis-and-next-directions.md) · [第 24 轮 MSE 短筛](24-l2-finishing-probe.md)

---

## 数据来源、退化核对齐与采样规范

1. **样本外图像子集固定**：
   - 从官方首分片读取原始 HR PNG，校验 PNG 结构与分块 CRC，滤除最小边小于 512 HR 像素的图像并按文件 SHA-256 去重。按 `file_size / (H × W)` 去掉最低 30%，将剩余图片按面积等分四档，每档按 `SHA256("stage5-26-v1/" + 文件名)` 取 300 张。四档交替排列，首批 200 张与诊断的 64 张均各档等额。
   - 本地数据目录保留原分片及按字节原样打包的 HR 子集。配对 LR 与梯度索引在云端持久卷 `/home/ma-user/work` 生成。清单记录每张 HR/LR 的尺寸与 SHA-256。本地打包覆盖 DIV2K 训练 800 对、验证 100 对和 Set14 共 14 对。Set5、BSD100、Urban100 的哈希比对随对应数据集准备完成后补齐。
2. **MATLAB 兼容抗混叠 `bicubic ×4` 退化严格对齐（关键约束）**：
   - 经典超分评测对下采样核高度敏感，**严禁使用 OpenCV 默认 `cv2.resize`**。
   - 先对 HR 做 `modcrop 4`，再用第 04 轮验证过的 [`BicubicX4.downsample`](../../src/drct_ms/back_projection.py) 先纵向、再横向降采样。第 26 轮在两轴各执行一次 `clamp(0, 1) → ×255 → round-half-up → uint8`，纵向量化结果重新归一化后输入横向。距离半码值不超过 `1/1024` 时，用同一轴系数的定点累加确定舍入方向，分别记录两轴的精确平局和修正计数。
   - 先对面积四档各 4 张官方 DIV2K 训练图运行同一生成函数，与官方 `DIV2K_train_LR_bicubic/X4` 逐码值比较。16 图全部一致后才开始 LSDIR 配对准备。
3. **高频难块优先采样（Hard-Patch Mining）与分布锚点**：
   - 对每张配对训练图按 16 LR 像素步长预扫描合法 `LR96 / HR384` 窗口，计算中心 `HR256` 在 BT.601 Y 通道上的一阶梯度均方能量 $E_p = \text{mean}(|\nabla_x Y|^2 + |\nabla_y Y|^2)$，写入离线轻量索引 JSON。
   - 每图去掉能量最低的 25% 候选块（向下取整），保留 LR 左上坐标、能量与权重 $w_p \propto \sqrt{E_p + 10^{-6}}$。采样时按权重确定性抽样。
   - 默认采用 **`80% LSDIR 高频块 + 20% DIV2K 训练锚点块`** 混合批次，兼顾新增样本外高频信息与原分布稳定性。

---

## 时间切片化执行计划

继续复用单张 `64 GiB 910B3`（或同环境实例），所有脚本支持断点续跑与逐文件哈希校验，每片控制在 **15–35 分钟** 内，单片结束即汇报并等待放行。

| 切片 | 执行内容 | 预计墙钟 / 历史参考费 | 交付物与门控条件 |
|---|---|---:|---|
| **第一片**<br>退化核核验与样本外残差诊断 | 1. 核验 `BicubicX4` + uint8 量化对 16 张 DIV2K 官方 LR 的精确复现；<br>2. 生成首批 200 张 `LSDIR` 配对缓存与梯度能量索引；<br>3. **零训练残差诊断**：对官方 EMA 比较 64 张 `DIV2K train`（样本内）与 64 张 `LSDIR`（样本外）的中心裁块 Y-MSE、窗口边界/内区误差比及四旋转增益；<br>4. 验收 `LR96 batch 2`（及 `batch 4`）的 4+4 步恢复与步时 | 约 15–20 分钟<br>约 ¥7.5–10 | 退化核复现通过；量化证实样本外残差高于样本内；给出后续精确步时报价 |
| **第二片**<br>补齐 1,200 图缓存 | 断点续跑将 `LSDIR` 配对 HR/LR 与高频块索引扩展至 **1,200 张**，逐图原子落盘并复核 SHA-256 清单 | 约 15–25 分钟<br>约 ¥7.5–12 | 1,200 图完整配对缓存与能量分布摘要 |
| **第三片上半**<br>两臂各 1–256 步 | 锁定 `LR96 batch 4`。臂 A 取 DIV2K 训练图，臂 B 取 80% LSDIR 高频块与 20% DIV2K 锚点。两臂各保存第 256 步完整状态，并在历史 DIV2K 8 图评测实时权重与 EMA。 | 暖步约 24 分 16 秒<br>含启动和评测目标 25–30 分钟 | 第 256 步双臂检查点、下一批输入指纹、历史八图中间评测 |
| **第三片下半**<br>两臂各 257–512 步 | 分别跨进程恢复第 256 步，核验完整状态与第 257 步输入，再各续 256 步。末点对两臂实时权重扫描 `α ∈ {0, 0.2, 0.4, 0.6, 0.8, 1.0}` WiSE-FT 插值，在历史 DIV2K 8 图判定晋级。 | 暖步约 24 分 16 秒<br>恢复和六档扫描耗时据实记录 | 历史八图逐图差值表（`B−官方`、`B−A`、各 `α` 曲线） |
| **第四片**<br>（达标才开启）<br>扩训与多基准解封 | 若臂 B 达标：按需续至 1,024–1,500 步锁定唯一 `(权重, α*)`，一次性解封 **24 张 DIV2K 预留图**，并在固定协议下评测 **Set14、Set5、BSD100、Urban100** 单次前向（样本外结构增强另立 [第 27 轮计划](27-two-stage-cab-injection-plan.md) 独立对照） | 按首片实测单价现算 | 24 预留图独立确认报告与四大标准测试集单次前向成绩单 |

## 首片准备记录（2026-12-10）

标准库脚本 [`pack_lsdir_stage5_26.py`](../../tools/pack_lsdir_stage5_26.py) 流式扫描了 5,000 张 PNG。全部通过 IHDR、分块边界、CRC 与最小边检查。对 1,828 个参考 PNG 做文件级 SHA-256 比对，命中 0 张，分片内部重复 0 张。去掉 1,500 张低信息量图后，四档各选 300 张。重新读回 tar 核验了所有入选图的原始字节哈希。入选图均为 8-bit RGB PNG，最小边 540 像素。PNG 压缩数据未做像素解码。

| 本地文件 | 字节数 |
|---|---:|
| `data/LSDIR_raw/shard-00.tar.gz` | 8,979,223,633 |
| `data/LSDIR_raw/lsdir-1200-hr.tar` | 2,392,248,320 |
| 首批 200 张原始 HR PNG 合计 | 389,860,677 |

瘦身包 SHA-256 为 `834ab4cd2141dfaa6c838af18c95c8e7ec69300af06871854595a2206c2d186a`。tar 内附完整清单，本地另有同名 `.manifest.json` 与 `.tar.sha256` 文件。上传后，首片工作目录还需约 4.4 GiB 可用空间，其中 4 GiB 用于四份短测状态、配对缓存及临时文件。若一并计算上传文件，按 7 GiB 可用空间准备。DIV2K 数据与官权沿用现有云端归档。

Notebook 获准启动后，确认预置 MindSpore 环境、CANN、NPU 显存和上述文件路径，再从最新项目根目录启动。下列 `--device-memory-gib 64` 对应 64 GiB Notebook，实际 32 GiB 设备传 `32`。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
/home/ma-user/anaconda3/envs/MindSpore/bin/python -u -m tools.run_stage5_26_first_slice \
  --run /home/ma-user/work/stage5-26-lsdir-r01 \
  --div2k /home/ma-user/work/stage5-l2-probe-r01/div2k \
  --archive /home/ma-user/work/lsdir-1200-hr.tar \
  --archive-sha256 834ab4cd2141dfaa6c838af18c95c8e7ec69300af06871854595a2206c2d186a \
  --device-memory-gib 64
```

入口依次汇总 `bicubic-16.json`、`pairs-200.json`、`residual-64-vs-64.json` 和 `slice1-summary.json`。残差诊断对两组各取 64 张，每张推理四次，只在中心裁块上计算量化 BT.601 Y 误差。窗口边界取 LR16 网格两侧各 4 HR 像素，指标统一裁 4。容量短测采用中心 HR256 RGB MSE，每五个裁块安排四个 LSDIR 高频块和一个 DIV2K 锚点，分别在 batch 2 与显存估算允许的 batch 4 上做 4+4 步。跨进程恢复检查 3,667 个状态张量并比对第 5 步输入哈希。

### 官方 DIV2K 的轴间量化复核

在 `notebook-7d75-910B3` 上完成瘦身包上传及 SHA-256 核对。第一次运行在 16 图门控停止。仅在两轴完成后量化时，16 图均与官方 LR 有差异，每图相差 48,572–79,734 个通道码值，最大差 6。复核 `0579`、`0378`、`0028` 时，Ascend 与相同系数的独立 FP64 参考逐码一致。给纵向结果加 uint8 裁剪、舍入后，三张复核图均与官方 LR 逐码一致。[原门控](../verification/stage5/26-lsdir-out-of-sample/bicubic-16-final-quantization-only.json) · [三图诊断](../verification/stage5/26-lsdir-out-of-sample/bicubic-three-image-diagnostic.json)

两轴量化通过第 26 轮专用参数启用，重跑后 16 图共 8,633,790 个通道码值全部与官方配对一致。[通过报告](../verification/stage5/26-lsdir-out-of-sample/bicubic-16.json)

### 第一片配对与残差实测

从每个面积档各取 50 张，生成 200 张配对 LR 与梯度索引。共扫描 22,780 个 LR96 块，保留 17,122 个。诊断对每组各取 64 张，每张使用相同的中心裁剪方法。下表 MSE 单位为 Y 码值平方，边界／内区为各图比值的算术平均，旋转增益为逐图 Y-PSNR 增益的算术平均。[逐图报告](../verification/stage5/26-lsdir-out-of-sample/residual-64-vs-64.json)

| 图像组 | 平均 Y-MSE | 中位 Y-MSE | 平均边界／内区 MSE | 平均四旋转增益 |
|---|---:|---:|---:|---:|
| DIV2K train | 111.29 | 48.68 | 0.978 | +0.0698 dB |
| LSDIR 首片所选图 | 192.04 | 144.79 | 0.967 | +0.0619 dB |

本批 LSDIR 图平均 Y-MSE 高 80.75，两组的平均边界／内区比均低于 1。LSDIR 组已按 PNG 信息量过滤，结果比较的是这两批固定样本的误差分布。

### LR96 容量与恢复实测

两档各完成 4+4 步。恢复段均逐项核对 3,667 个状态张量，第 5 步两组输入哈希分别与各自第 4 步保存的记录一致。表中暖步中位数取恢复后的第 6–8 步，分配峰值取本档两段的较大值。[首片汇总](../verification/stage5/26-lsdir-out-of-sample/slice1-summary.json)

| 批量 | 暖步中位数 | 峰值分配 | 峰值保留 | 跨进程恢复 |
|---|---:|---:|---:|---|
| 2 | 2.435 秒 | 23.44 GiB | 25.93 GiB | 3,667 个张量 |
| 4 | 2.844 秒 | 46.34 GiB | 49.99 GiB | 3,667 个张量 |

通过门控的首片重跑用时 13 分 44 秒。按 batch 4 的暖步中位数估算，后续两臂各 512 步的纯训练合计约 48 分 32 秒，冷启动、恢复、落盘和评测另计。按既有同规格历史参考价 ¥29.552/小时，暖步估算约 ¥23.91。[历史单价](18-head-origins.md#贵阳规格实测2026-11-30)

上传包保存在 `/home/ma-user/work/lsdir-1200-hr.tar`，配对缓存、索引、日志和四份完整状态保存在 `/home/ma-user/work/stage5-26-lsdir-r01`。首片退出时 NPU 空闲。[设备快照](../verification/stage5/26-lsdir-out-of-sample/npu-after.log)

## 第二片续跑入口

第二片复用首片通过的两轴量化、中心 HR256 梯度能量和每图低能量块过滤口径。入口先核对原 tar、首片退化报告与 200 对清单，再继续补齐。生成时原子落盘，重启时逐图复核已有 HR、LR 与索引，沿用通过核验的条目。完整审计通过后发布 `pairs-1200.json`，供第 26、27 轮锁定同一份清单与 SHA-256。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
/home/ma-user/anaconda3/envs/MindSpore/bin/python -u -m tools.run_stage5_26_second_slice \
  --run /home/ma-user/work/stage5-26-lsdir-r01 \
  --archive /home/ma-user/work/lsdir-1200-hr.tar \
  --archive-sha256 834ab4cd2141dfaa6c838af18c95c8e7ec69300af06871854595a2206c2d186a
```

### 第二片实测

在 `notebook-7d75-910B3` 复用 200 对，新增 1,000 对，四个面积档各 300 对。逐文件回读核对 3,600 个 HR、LR 与索引文件的 SHA-256，并核对配对尺寸、LR16 网格坐标和梯度权重。全量清单的首 200 条与首片清单逐条相同，1,200 个 HR 哈希与本地打包清单逐条匹配。

共扫描 140,940 个候选裁块，保留 105,940 个，保留块的梯度能量中位数为 0.009679。第二片实测 6 分 19 秒，按既有同规格历史参考价约 ¥3.11，退出时 NPU 空闲。[第二片汇总](../verification/stage5/26-lsdir-out-of-sample/slice2-summary.json) · [设备快照](../verification/stage5/26-lsdir-out-of-sample/slice2-npu-after.log)

第 26、27 轮共用 `/home/ma-user/work/stage5-26-lsdir-r01/pairs-1200.json`，SHA-256 为 `c3666239109fa7209aa2de5514b64ff1151a13dd2ef063697517163e187ca6cf`。清单的 HR、LR 与索引路径均相对于同一云端运行目录。

## 第三片训练锁定

两臂均从官方 EMA 起步，在单卡 64 GiB 910B3 上使用 `LR96 batch 4`、中心 `HR256 RGB MSE`、`ReferenceAdam`、`EMA 0.99`，训练时关闭 DropPath。各臂每半片更新 256 步、使用 1,024 个裁块，两半片共 512 步、2,048 个裁块。学习率按全程 512 步的 `3e-6 → 6e-7` 余弦曲线推进。第 256 步评测用于记录中间结果，末点继续按既定晋级门槛判定。

按首片 batch 4 的恢复段实测，两个半片各需约 24 分 16 秒暖步，合计约 48 分 32 秒、约 ¥23.91。下半片还需恢复与末点 WiSE-FT 扫描，实际墙钟以日志计。[历史单价](18-head-origins.md#贵阳规格实测2026-11-30)

正式入口在每五个裁块中共用一处 DIV2K 锚点槽位，两臂逐项核对该槽位的图像、坐标和 LR／HR 裁块哈希。A 臂按确定性顺序遍历 DIV2K 训练图。B 臂的其余槽位均匀选择 LSDIR 图，再按该图索引权重抽取高频块。第 128、384 步各保留一份故障恢复状态。训练及评测报告位于运行目录的 `slice3/` 下。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
/home/ma-user/anaconda3/envs/MindSpore/bin/python -u -m tools.run_stage5_26_third_slice \
  --run /home/ma-user/work/stage5-26-lsdir-r01 \
  --dataset /home/ma-user/work/stage5-l2-probe-r01/div2k \
  --history /home/ma-user/work/stage5-l2-probe-r01/official/report.json
```

### 第 256 步中间评测

两臂各完成 1,024 个裁块。A 臂全部来自 DIV2K，B 臂包含 820 个 LSDIR 高频块和 204 个 DIV2K 锚点。204 个锚点的图像、坐标及裁块 SHA-256 与 A 臂对应槽位逐项相同。两个第 256 步状态各含 3,667 个张量。历史 DIV2K 八图按发布协议整图单次前向，复现官方基线 32.07353762 dB／0.90059943。

| 权重 | 平均 Y-PSNR | 相对官方 | 改善图数 | 平均 SSIM |
|---|---:|---:|---:|---:|
| A 实时 | 32.07685 | +0.00331 dB | 7/8 | 0.90057209 |
| A EMA | 32.07577 | +0.00223 dB | 7/8 | 0.90057379 |
| B 实时 | 32.07830 | +0.00476 dB | 4/8 | 0.90060141 |
| B EMA | 32.07686 | +0.00332 dB | 7/8 | 0.90058333 |

[第 256 步报告](../verification/stage5/26-lsdir-out-of-sample/step256-evaluation.json) · [逐图指标](../verification/stage5/26-lsdir-out-of-sample/step256-per-image.csv)

### 第 512 步末点评测

两臂各完成 512 步、2,048 个裁块，B 臂含 1,639 个 LSDIR 高频块与 409 个 DIV2K 锚点。409 个锚点与 A 臂对应槽位的图像、坐标、裁块 SHA-256 逐项一致。两臂均跨进程逐项恢复 3,667 个状态张量，第 257 步首批输入与第 256 步记录一致。从正式启动到末点评测落盘共 1 小时 7 分 42 秒，含冷启动、存档、恢复和两次评测，按历史同规格价约 ¥33.35。A／B 下半段暖步中位数为 2.940／2.810 秒，峰值分配均为 46.34 GiB。[末点报告](../verification/stage5/26-lsdir-out-of-sample/step512-evaluation.json) · [运行状态](../verification/stage5/26-lsdir-out-of-sample/slice3-status.json)

| WiSE-FT α | A 平均 Y-PSNR | B 平均 Y-PSNR | B−A |
|---:|---:|---:|---:|
| 0.0 | 32.07354 | 32.07354 | +0.00000 dB |
| 0.2 | 32.07464 | 32.07507 | +0.00043 dB |
| 0.4 | 32.07562 | 32.07645 | +0.00082 dB |
| 0.6 | 32.07654 | 32.07772 | +0.00117 dB |
| 0.8 | 32.07739 | 32.07881 | +0.00141 dB |
| 1.0 | 32.07813 | 32.07972 | +0.00159 dB |

两臂最佳点均为 α=1.0。B 相对官方 **+0.00618 dB**、改善 **7/8**，相对 A **+0.00159 dB**、改善 **3/8**。B 对 A 的最大增益来自 0892（+0.01928 dB），剔除后均值为 **−0.00094 dB**。B 的平均 SSIM 为 0.900602，高于官方的 0.900599。按预设门槛收尾于第 512 步，24 张预留图与标准测试集继续封存。[末点逐图指标](../verification/stage5/26-lsdir-out-of-sample/step512-per-image.csv)

训练状态和逐步采样日志保存在 `/home/ma-user/work/stage5-26-lsdir-r01/slice3/{A,B}`。NPU 退出后空闲。[末点设备快照](../verification/stage5/26-lsdir-out-of-sample/slice3-npu-after.log)

---

## 结果判据与止损规则

1. **首筛晋级门槛（第三片结束后在历史 DIV2K 8 图上判定）**：
   - 臂 B 的最优插值点 `θ_B(α*)` 在单次前向 Y-PSNR 上须**同时高于静态官方 EMA 至少 `+0.01 dB`**、**高于同预算样本内对照臂 A 的最优插值点至少 `+0.005 dB`**；
   - 相对静态官方与臂 A 均至少改善 **`5/8` 张图**；
   - 剔除涨幅最大的一张图（以及单独剔除 `0892`）后，两项平均增益仍为正，且平均 SSIM 不低于静态官方。
2. **预留图与测试集保护**：
   - 第三片未达上述门槛时，本轮即停在 512 步并归档负结果或临界分析，**不打开 24 张 DIV2K 预留图、Set14 或 Urban100**，不在测试集上回调采样比例、`α` 或学习率。
   - 通过首筛并锁定唯一模型与 `α*` 后，预留 24 图与各标准测试集均只执行一次固定协议单次前向评测。
