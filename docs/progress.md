# 开发进度

更新日期为 2026-11-27。Stage5 围绕现有硬件上的超分画质，继续做固定权重和轻量训练的实证对照。

## Stage5 第 10 轮 D4 视角预算

- 在与第 09 轮一致的 128 个 DIV2K 裁剪上共享 1,024 次前向，拟合两、四视角子集，使用独立的八张验证图评测全部组合。
- 四旋转在 DIV2K 全图平均提高 0.06221 dB，保留 92% 的 D4 增益，通过预先设定的画质和耗时门槛。方案冻结后在 Set14 平均提高 0.05495 dB，保留约 91% 的 D4 增益，13/14 图提高。 [第 10 轮记录](stage5/10-d4-view-budget.md)
- 单、双、四、八视角在两档 LR 尺寸均完成独立进程测速。LR 256×256 四旋转的稳态 p50 为 4.93 秒，D4 为 9.86 秒，两组张量峰值均约 1.88 GB。 [测速与分析](stage5/10-d4-view-budget.md#独立进程测速)

## Stage5 已有方案 Set14 补测

- 原版短训基线与第 01–09 轮共 21 个固定条件在同一套 Set14 14 图上完成全图评测。单视角和等权 D4 与第 02 轮逐图结果一致。
- 水平翻转两视角达到 29.61840 dB，较单视角提高 0.03858 dB。等权 D4 在这批方案中平均 PSNR 最高，达到 29.64014 dB。双起点 D4 较它低 0.00538 dB，固定亚像素相位权重较它低 0.000129 dB。
- 第 03、07、08 轮的六个结构分支均低于原版的平均 PSNR，回投影和末层校准亦如此。逐图数据、对照与运行口径见 [Set14 补测](stage5/set14-frozen-comparison.md)。

## Stage5 第 09 轮亚像素相位融合

- 用 16 张 DIV2K 训练图拟合、另 16 张留出，三种融合共享 128 个 LR64 裁剪的 1,024 次前向。八个视角的相位几何、等权 D4 的 MSE 一致性和两种解析拟合样例均通过。
- 留出图上，全局视角权重和相位权重相对等权 D4 分别降低 0.000411 dB 和 0.000243 dB。相位组只有 3/16 图提高，实验按预设门槛结束于裁剪预实验。
- 首跑的 NumPy 整数序列化问题已修复，复跑样本与首跑逐字节一致。日志、逐图指标、权重哈希和分析见[第 09 轮记录](stage5/09-subpixel-phase-fusion.md)。

## Stage5 两轮结构实验

- 已按顺序完成 [第 07 轮跨 RDG 历史融合](stage5/07-cross-rdg-history-fusion.md) 和 [第 08 轮逐位置纹理检索](stage5/08-pointwise-texture-retrieval.md)。两轮从同一官方转换 EMA 独立起跑，384 个训练批次哈希逐一相同，使用相同八张 DIV2K 验证图和指标。
- 四个分支的平均 PSNR 均低于原版，候选均未达到预设画质门槛。执行顺序和文档命名见[轮次索引](stage5/README.md)。

## Stage5 第 08 轮逐位置纹理检索

- 在相同参数量和候选预算下比较局部与跨窗检索。四项 Ascend 组件测试、原版对齐及两组各 384 步有限梯度训练完成。
- 固定诊断裁剪上，跨窗组有 76.46% 的查询使用锚点邻域，候选加权读取距离由局部组的 1.27 个 LR 像素增至 4.16。跨窗路径实际参与重建。
- DIV2K 八图平均 PSNR 相对原版下降 0.00184 dB 和 0.00181 dB，跨窗组比局部组高 0.000032 dB，两组均为 0/8 图改善。验收按 JSON 决策结束于 DIV2K，数据和分析见[第 08 轮记录](stage5/08-pointwise-texture-retrieval.md)。

## Stage5 第 07 轮跨 RDG 历史融合

- 对照第 3、6、9、12 个 RDG 特征的静态和逐位置动态融合。冻结官方主干，两组分别训练 384 步，全部梯度有限。零初值输出与原版逐元素相同，分支 EMA 严格回读通过。
- DIV2K 全图原版 PSNR 为 32.07354 dB，静态和动态组分别下降 0.00258 和 0.00257 dB，8 图均未改善。动态组在诊断裁剪上的深度权重仍接近均匀。
- 两组均未通过画质门槛。驱动读取混合日志误触发官方基线 Set14，终止时为零条结果，候选均未运行。复跑改为读取验收 JSON。实现、证据与分析见[第 07 轮记录](stage5/07-cross-rdg-history-fusion.md)。

## Stage5 第 06 轮末层亮度校准

- 冻结官方权重，使用 64 个训练裁剪和 131,072 个 HR 位置，按 BT.601 亮度残差进行逐点及 3×3 邻域岭回归。两组校准均折叠至原末卷积，采用单次前向。
- 邻域校准的训练 MSE 降低，但 DIV2K 全图平均 PSNR 降低 0.02030 dB，逐点校准降低 0.00243 dB，两组 8 图均未改善。候选未通过预设门槛，完整对照见[第 06 轮记录](stage5/06-luminance-readout-calibration.md)。

## Stage5 第 05 轮窗口起点自集成

- 用相同的 20 个全图前向视角构成单视角、D4、四起点、四起点加翻转和双起点 D4 五组。同为八次前向时，D4 高 0.00646 dB。
- 双起点 D4 在 DIV2K 的 8 张图上均好于 D4，平均增量只有 0.00819 dB。裁 32 后增量为 0.00862 dB，前向总时长约为 D4 的两倍。本轮按预设门槛结束于 DIV2K。 [第 05 轮对照](stage5/05-window-phase-ensemble.md)

## Stage5 第 04 轮退化一致性

- 用 BasicSR 固定源码核对 bicubic ×4 降采样，并验证 MindSpore 伴随算子和 uint8 区间逻辑。
- DIV2K 上四轮中心回投影将 SR 再降采样误差从 0.16540 降至 0.04614 码值，HR 平均 PSNR 变化为 −0.000437 dB。三种回投影均未通过画质门槛，结果保留在[第 04 轮记录](stage5/04-bicubic-back-projection.md)。

## Stage5 第 03 轮 ViT 式 patch token 分支

- 在冻结的官方 DRCT-L 主干后加入 12,208 参数的亚像素重建残差分支。局部和全局 token 自注意力从同一初值出发，共享 DIV2K 裁剪和主干特征，各训练 128 步。
- 三项组件测试、原版输出对齐、全部训练步的有限梯度检查及两份 EMA 严格回读均通过。共享训练循环为 134.16 秒。
- DIV2K 验证 8 图，原版、局部分支、全局分支平均 PSNR 分别为 32.07353762、32.07346922、32.07345946 dB。全局分支未达到预设画质门槛，本轮在 DIV2K 阶段结束，Set14 继续保留为测试集。
- 掩码对照、逐图结果、训练与验证 token 规模差异见[第 03 轮记录](stage5/03-vit-patch-adapter.md)。

## Stage5 第 02 轮画质实验

- 使用同一官方转换 EMA，在 Ascend 910B4 上对照单视角、水平翻转两视角和八视角 D4 自集成。输出在设备上逆变换并做 FP32 平均，沿用 uint8 / BT.601 Y / 裁 4 口径。
- DIV2K 验证 8 图上，D4 的平均 PSNR 提高 0.06784 dB，SSIM 提高 0.000706，8 图的 PSNR 均提高。两视角的平均 PSNR 提高 0.03404 dB。
- 冻结后 Set14 的平均 PSNR 从 29.57983 提高至 29.64014 dB，SSIM 从 0.800882 提高至 0.801789，13/14 图的 PSNR 提高。
- DIV2K 八图累计推理耗时从 37.05 秒增至 220.67 秒，张量分配峰值从 5.47 GB 增至 5.58 GB。方案和适用范围见[第 02 轮记录](stage5/02-geometric-self-ensemble.md)。

## Stage5 第 01 轮工程性能实验

- 增加 3×3 等价卷积按输出行分块的 `matmul_chunked` 选项，可用原版官方 EMA 显式评测和测速。
- Ascend 910B4 上，LR 256×256 和 480×512 的 MindSpore 张量分配峰值分别减少 68.05% 和 73.04%。两档稳态 p50 差均在 0.32% 内。
- 三档整网输出通过原 FP32 容差，DIV2K 验证 8 张图的最大逐图 PSNR 差为 1.16e-5 dB，SSIM 差为 1.09e-7。卷积输出和输入梯度在 PYNATIVE、GRAPH O0 各通过 3 项组件测试。
- 本轮整网运行采用 PYNATIVE FP32 和最大图优先，完整 GRAPH 与训练内存仍待验证。命名与存放规则见[轮次索引](stage5/README.md)，思考、实现、结果及分析见[第 01 轮记录](stage5/01-matmul-row-chunks.md)。

## Stage5 对照基线

- 已实现并验收原版短微调、完整状态恢复、独立 EMA 导出、全图评测和固定形状重复测速入口。
- 在 DIV2K 32 张训练图上完成 32+32 步。916 个梯度张量全部有限，恢复后的批次哈希与保存前一致。
- DIV2K 验证 8 图使用官方及第 64 步 EMA，PSNR 分别为 32.07354 和 32.07348 dB，SSIM 为 0.900599 和 0.900612。
- ASCEND/PYNATIVE/FP32 下，LR64×64 与 LR256×256 的稳态 p50 为 265.24 ms 和 1,233.42 ms。每种尺寸记录 20 次前向。
- DIV2K 全图曾发生大张量分配失败，改用最大补齐形状优先后两组均完成。新入口的官方 EMA Set14 回归与 Stage3 一致。
- 已制定同初始化、同数据、同步数、同设备的比较规则。验证和复跑命令见[对照实验操作单](experiment_baseline.md)。
- 端到端 8 项验收全部通过，报告与检查点已备份。本次用于固定短跑参照，后续架构收益需单独测量。

## Stage4 训练能力验收

- 新增DIV2K独立训练/验证子集下载、确定性配对裁剪/增强、完整L网络的L1/Adam/EMA训练。
- 新增完整训练状态保存/严格恢复、固定验证块逐图指标和JSONL训练日志。
- 本地仅标准库下载原始PNG字节、源码编辑与AST/配置静态检查，未导入框架或处理图像像素。
- 用户确认Notebook就绪后，已在预置MS2.7.2/CANN8.5.2/910B4执行6项组件测试和完整L网络2+1步训练。
- 补充微小梯度检查发现原生Adam epsilon语义差异，已加入ReferenceAdam适配并重跑全部验收；原始失败证据单列保留。
- 全部916参数梯度finite，三步均有参数更新；3667状态张量严格回读，跨进程恢复验证输出及下一batch完全一致。
- 单次热身后更新1.53446秒；MS张量峰值约5.85GiB，池约6.27GiB；物理HBM仅取样、不冒充连续峰值。
- 检查点/报告已备份；只做有限smoke，没有启动长微调，也不以三个随机crop的loss宣称收敛。
- 根据用户2026-11-16最新要求，后续不再要求手工核验SSH指纹；使用任务专用记录自动接纳新密钥。
- 证据、费用粗估和未验证范围见[Stage4验收](verification/stage4.md)，命令见[训练操作单](stage4_training.md)。

## Stage3 完成情况

- 已固定SelfExSR作者仓库commit及14对原始HR/LR PNG，记录文件哈希与尺寸头信息，不重采样。
- 完整推理评测、BasicSR指标/量化/padding对照、逐图浮点输出和指标比较工具均已在云端验证。
- 主协议EMA/Y4：MindSpore **29.57982569dB / 0.8008819660**；官方PT **29.57982653 / 0.8008818045**。
- 全部14图raw输出通过原atol=rtol=1e-4；最大绝对误差1.03414e-5，平均PSNR差−8.4271e-7dB。
- RGB8诊断单列；论文表格29.54/0.8025与发布checkpoint结果有小差异，未宣称逐项完全一致。
- 官方`params`分支也作了固定协议诊断（29.54578749/0.8001310172），未替换事先固定的EMA主基线。
- 本地仅文件准备/传输与31个Python文件静态检查；所有框架导入、图片解码、数值工作都在云端。
- 新SSH指纹已由用户控制台核验；沿用预置环境，无框架安装/升级，无训练。
- 实际窗口约23分钟（标称约8元，非账单），结束时验证进程和NPU进程已退出，已通知可停止Notebook。
- 逐图指标、报告、哈希和原始输出已备份。方案见`docs/stage3_evaluation.md`，结果见`docs/verification/stage3.md`。

## Stage2 历史记录（2026-11-14）

- 用户明确要求所有模型与数值计算只在云端运行；本地仅源码编辑、纯文本静态检查和文件整理/传输。
- 不再使用第一阶段的本地参考环境；本轮未安装、导入、运行任何本地推理框架，也未运行本地pytest。
- 已补齐WindowAttention、SwinTransformerBlock、RDG、Upsample和完整12组DRCT-L。
- 已补齐DropPath，保留五层宽度/heads/MLP ratio、adjust5无激活、残差0.2及重建slope0.01。
- slice/concat实现循环移位；动态mask用设备张量生成，construct内不调用NumPy。
- 已写云端PyTorch参考导出、MindSpore严格转换、序列化回读、完整输出和首个RDG逐层对齐工具。
- 模型模块、数值工具和pytest收集入口均增加Linux ARM64及work目录检查，防止误在本地执行。
- 云端执行前固定FP32策略，禁用HF32；PYNATIVE与GRAPH分开验证。
- PYNATIVE首轮14项测试通过；修复梯度测试内联lambda的GRAPH解析问题后，GRAPH O0的16项测试通过。
- 官方EMA权重转换覆盖916个参数张量、27,580,719元素；84个几何buffer核对通过，ckpt严格回读通过。
- 原生Ascend卷积即使禁用HF32仍有首层约3.23e-4偏差，完整输出最大误差约1.20e-3，未通过原门槛。
- 增加同一OIHW权重与零padding的slice/stack/GEMM等价卷积作为默认，保留native用于诊断。
  两种输入完整PYNATIVE对齐通过，最大绝对误差3.16e-6/2.92e-6；首个RDG等关键层也通过原门槛。
- 完整GRAPH O0对齐通过，两种输入最大绝对误差均3.43e-6，未放宽1e-4的原allclose门槛。
- 转换后ckpt与小型证据已备份本地（只做文件传输，未在本地加载）。本轮没有安装框架或运行训练。
- 验证窗口约18:02—18:32，约30分钟；标称实例费约10.4元，非实际账单。
- 本项目验证进程已退出，npu-smi确认无NPU运行进程；Notebook是否停止由用户控制。
- 已通知用户需要启动已有Notebook并SSH连接；首次计划约30分钟/标称10.41元，不启动训练。
- 用户通过ModelArts控制台核验了新指纹；使用项目忽略目录内的专用known_hosts恢复严格SSH，未改全局记录。
- 非交互会话通过加载现有CANN8.5.2环境并保留原PYTHONPATH修复库路径；预置框架与依赖均未安装/升级。
- 操作顺序、命令与依赖隔离见 [云端操作单](cloud_validation.md)。

## 已完成

- [x] 检查工作目录，初始为空；初始化本项目 Git 仓库。
- [x] 克隆官方 DRCT 并锁定 `c0a8b51e69241cf7f8ae598053235ff498517935`。
- [x] 克隆对应 BasicSR `v1.3.4.9`，锁定 `5668ba75eb8a77e8d2dd46746a36fee0fbb0fdcd`。
- [x] 阅读论文 v5、README、模型、训练/测试配置、数据及评测实现。
- [x] 核对 L/Base 实际结构、参数量与官方权重链接；记录论文/代码/推理脚本差异。
- [x] 下载官方DRCT-L_X4.pth（约463MiB），记录SHA-256，两个参数分支均严格加载通过。
- [x] 建立独立参考源码、MS代码、配置、工具、测试、实验与文档目录；忽略大文件与凭据。
- [x] 编写 `README.md`、`AGENTS.md`、源码分析、迁移风险及本进度文件。
- [x] 本地独立 CPU PyTorch 环境实例化两种官方网络，保存完整参数形状审计。
- [x] 首批 MS Cells：PatchEmbed/UnEmbed、MLP（erf GELU）、PixelShuffle；窗口划分/合并。
- [x] 生成可离线用于目标 MS 环境的官方 PyTorch 基础模块参考输出及 MLP 输入梯度。
- [x] NumPy 几何与官方 PyTorch 索引/mask 对照测试通过。

## 实际验证

| 验证 | 结果 | 证据 |
|---|---|---|
| 官方源码版本与规范化哈希 | 通过 | `reference/manifest.json`、`tools.fetch_reference` |
| DRCT Base 参数 | 14,139,579；6 RDG / 30 Swin | `verification/reference_audit.json` |
| DRCT-L 参数 | 27,580,719；12 RDG / 60 Swin | 同上 |
| 官方checkpoint | params/params_ema各1000项；strict load通过，finite，buffer一致 | `verification/checkpoint_audit.json` |
| Ascend PYNATIVE模块测试 | 初版14项通过 | `verification/ascend_stage2/pytest_pynative.log` |
| Ascend GRAPH O0模块测试 | 最终16项通过，含等价卷积输出/梯度 | `verification/ascend_stage2/pytest_graph.log` |
| MindSpore转换 | 916张量/27,580,719元素100%映射，84buffer一致，保存回读通过 | `verification/ascend_stage2/drct_l_x4_params_ema.json` |
| PYNATIVE完整网络对齐 | 32×48与64×64通过，max_abs≤3.16e-6 | `verification/ascend_stage2/alignment_pynative_matmul.json` |
| GRAPH O0完整网络对齐 | 同两输入通过，max_abs≤3.43e-6 | `verification/ascend_stage2/alignment_graph_matmul.json` |
| Python 语法检查 | 通过 | `python -m compileall -q src tools tests` |
| 第一阶段历史本地测试 | 14 passed / 1 module skipped，本轮未重跑 | `verification/local_pytest.txt` |
| 第一阶段本地MindSpore测试 | 历史缺少运行时而skip；本轮云端结果见上 | 不将历史skip计为通过 |
| Set14推理/指标/14图对齐 | 已完成；MS主协议29.57982569 / 0.8008819660 | `verification/stage3.md`及`verification/stage3/comparison.json` |

官方权重SHA-256和原始来源已固定在manifest，主分支选择params_ema。
仅结构审计不能替代跨框架数值对齐。完整阶段记录见
[stage1](verification/stage1.md)。

## 关键发现

1. depths 的6不等于组内6层；每组固定5层，L共60层Swin。
2. 五层通道180/212/244/276/308，heads=6/4/2/6/4，最后两层MLP ratio=1。
3. adjust5后无LeakyReLU，RDG残差系数0.2；重建端LeakyReLU slope=0.01。
4. 测试 YAML 是Y/裁4，论文文本是RGB/裁8；官方standalone与BasicSR padding也不同。
5. 官方训练YAML与论文在步数、beta2和最终L2阶段说明上不完全一致，逐项保留证据。
6. 官方测试YAML请求params_ema，standalone读取params，必须核查真实checkpoint。

## 下一步

1. 测量 RDG、注意力与重建端的耗时和资源占用，选择一个结构假设和一个简单对照。
2. 原版与候选模型使用相同采样预算及验证口径，先做单因素消融，再根据结果决定是否扩大数据和步数。
3. 长训练的具体步数和费用待用户批准。Set14 保留为冻结方案后的测试集。
4. 后续若要求论文表格逐项精确追溯，需作者数据/最终快照证据；不改现有已冻结基线凑数。
5. 改进和消融安排在训练基线可用后，保持一致预算和协议。

## 算力与环境

本地：Windows，仅编辑、静态检查与文件整理；第一阶段已有本地参考环境不再使用。
目标MS2.7.2/Ascend910B4只在云端执行；已由用户授权SSH完成本轮小输入验证。
未使用其他项目的Conda环境执行本项目实验。云端预算约600元，标称20.828元/小时；
不对用户已有实例当前状态、已产生费用或预算余量作推断。
