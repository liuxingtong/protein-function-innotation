# Offline Qwen Megatron Migration Plan

用户已授权离线完成，范围为冻结 ESM/Qwen、只训练 Translator，TP=1/2、PP=1。
采用 writing-plans 与 test-driven-development 工作流，原地保留现有修改。

- [x] 转换器：验证 Qwen 架构，GQA 分组 QKV、SwiGLU gate/up、norm、embedding/tied head；CPU 拆分/重组与反向转换测试。
- [x] 适配器：显式 decoder_input，保留原共享模型/目标函数接口，冻结参数；禁止 TP 外再拼词表或重复聚合输入梯度。
- [x] GPU 检查：真实 HF vs TP1 vs TP2，loss/logits/提示梯度/Translator 梯度/一步更新/恢复，写可判读报告。
- [x] 共享目录脚本与文档：离线转换审计、真实模型 CPU 审计、完整 pytest、独立审查；GPU 结果留待 VPN 后执行。

约束：不连集群、不使用 curated 数据、不修改只读 reference，不将 CPU 测试称为 GPU 数值验收。优先 fp32 数值检查再测试 bf16；Transformer local，精度与版本显式记录。

## 验证记录
- 真实 Qwen2.5-0.5B：290 个源参数键，TP1/TP2 exact round trip；模型 SHA256 88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342。
- 完整测试：65 passed；转换 CPU 数学对齐包含非平凡 head_dim=4 RoPE、GQA、RMSNorm、SwiGLU 及输入梯度。
- 独立审查 review_offline_megatron：修复 tied head.weight=None；补 AdamW slot 故意破坏后恢复验证；均 RED→GREEN。
- shell 语法检查、CLI --help、git diff --check 通过。
- Ruling: 只接冻结生成基线的 adapter 与专用验收入口，保留 train.backend=megatron 完整训练未接通状态，不把 torch DDP 当成 TP。
- Ruling: 使用固定两条训练案例作一次更新诊断；不进行新的效果实验。HF、Core TP1/2 对齐参考包含模型/数据/精度 identity。
- GPU/NCCL/Core0.16.0rc0 未运行，无 VPN 不连接集群。尚未同步新代码到 pod。
