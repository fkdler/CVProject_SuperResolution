# 项目与工作规范

- 本项目是课程大作业：用 MindSpore 2.7.2 在 Ascend 910B4 上复现 DRCT-L ×4。
- 优先级：结构正确 → 权重/数值对齐 → Set14 推理 → 训练 → 改进与消融。
- 开始工作时先读 `docs/progress.md`、`docs/source_analysis.md`、`docs/migration.md`。
- 官方参考源码独立存于 `reference/DRCT`、`reference/BasicSR`，版本由
  `reference/manifest.json` 固定。不要直接修改参考仓库；模型依据真实源码与 checkpoint。
- L 是 12 RDG、每组 5 Swin，主宽度 180，gc=32。不能按 depths 值误实现为 72 Swin。
- MindSpore 代码放 `src/drct_ms/`，不能用 PyTorch 或 NumPy 推理冒充 MindSpore。
- 先 FP32。API 名称相似不代表语义相同；先验证布局、LN epsilon、GELU、QKV、
  相对位置、shift/mask、残差缩放及 PixelShuffle，再优化。
- Ascend当前默认`conv_backend='matmul'`（slice/stack/GEMM等价卷积，OIHW参数不变）。
  native卷积即使禁用HF32仍未通过完整对齐，不能静默切回native。相关失败/通过证据见
  `docs/verification/ascend_stage2/`。GRAPH基线使用O0，精度设置用2.7.2的op_precision API。
- 评测主协议按发布 YAML：量化 uint8、BT.601 Y、每边裁 4 HR 像素。
  论文 v5 的 RGB/裁8 文本与代码冲突，单独记录诊断结果，不能混用或掩盖。
- Set14 是测试集，不作训练或改进方案的选参集。保存逐图指标、数据/权重哈希、环境与配置。
- Stage3已完成14图EMA基线：Y/裁4，29.57982569dB / 0.8008819660；与原始PT对齐通过。
  数据源与commit固定在`configs/set14_source.json`，证据见`docs/verification/stage3.md`。
  论文0.8025 SSIM未逐项完全对应，不替换数据/协议/分支凑数；`params`仅为独立诊断。
- Stage4已通过完整L网络PYNATIVE/batch1/LR64的2+1步训练与跨进程恢复；证据见`docs/verification/stage4.md`。
  长训练未启动，原batch4/GRAPH训练/完整收敛均未验证；不在四张smoke训练图上追加长训练。
  优化器必须使用`ReferenceAdam`的偏差校正epsilon适配；原生`nn.Adam`微小梯度语义不一致，不能静默替回。
- 本地与 ModelArts 环境分开。云端先核对 Conda、Python、MindSpore、CANN 和设备，
  保留预置环境，项目和输出存 `/home/ma-user/work`。
- 2026-11-14用户更新：所有模型/数值计算只在云端执行；本地仅源码编辑、静态检查、
  文件整理和传输。不要在本地安装、导入或运行PyTorch、MindSpore或其他推理框架，
  不使用本地CPU/GPU/NPU做实验。既有本地参考环境不再使用。
- 需要启动既有 Notebook 和 SSH 连接时先通知用户；用户明确授权自主启停时，按其指定的既有配置操作。
- 优化实验统一归入 Stage5，以官方 DRCT-L EMA 为起点。M2 全量微调更新全部参数。Stage5 的范围限于使用官方权重的优化。
- Stage5 可统筹用户与队友的华为云训练额度，按研究目标规划规模；此前约600元为早期预算。不开设额外付费实例；长时间或大规模训练先实测并估算费用，等待用户批准。
- 不读取、输出或提交 SSH 私钥；不在代码和日志中写凭据。
  2026-11-16用户更新：跳过人工核对SSH指纹，使用任务专用known_hosts和accept-new自动接纳新主机；不改全局SSH配置。
- 数据集、大权重、缓存及大日志不进 Git；小型审计摘要和约50KB的基础模块参考数据可跟踪。
- 本地只允许 `python -S tools/static_check.py` 等纯文本静态检查，不运行pytest。
  数值测试、参考生成、转换和推理入口均应有ModelArts Linux ARM64/work目录保护。
  云端验证命令见 `docs/cloud_validation.md`。静态通过不代表目标运行成功。
- 每个关键阶段更新 `docs/progress.md`，报告实际完成、验证证据、待办与不确定项。
- `docs/stage5/23-fiper.md` 是 FIPER 研究索引。方案、工程验收和各阶段实验写入 `docs/stage5/23-fiper/` 的对应文档。新阶段或新分叉单独建页，在索引与进度中更新链接。
- 每个阶段性任务完成且必要验证通过后，自动提交本阶段相关改动。用户明确要求先不提交时暂缓。
- 后续 Git 提交使用中文标题和正文。标题概括实际成果，正文用完整句子说明改动原因、关键内容、
  验证结果及仍待验证的事项，避免只有简短标题或笼统总结。
