# 蛋白提示对照与 Megatron 最小适配

目标：执行用户确认的两项实验，分别回答蛋白条件是否有效、并行计算是否一致。

设计：独立实验模块复用已有案例与固定 ESM 特征，不改动生产训练入口。冻结 Qwen2.5-0.5B，仅更新 MLP 提示映射。使用上轮 train/validation 蛋白划分，三种训练条件 correct/shuffled/zero；每种三种随机种子、300 更新，并在相同验证案例评估三种提示干预。错配在各 split 内进行，避免验证标签泄漏；尽可能排除同蛋白与相同描述。记录 token 平均 NLL、配对差值与自由生成案例。无提示对照保留相同提示长度并将向量置零，以隔离内容影响。

Megatron：独立 GPU 脚本，随机微型 GPT、显式 decoder_input；先 TP1 再 TP2，PP1。固定完整权重并按 tensor_model_parallel/partition_dim/partition_stride 分片，比较 logits、loss、提示梯度与更新后参数。训练 checkpoint 保存恢复并复算；此项为 Core 接入验证，不声称 Qwen 权重转换或 Bridge 完整迁移。

约束：reference 只读；保存所有运行信息，已有改动保留。GPU image 使用仓库已有 slime:v0；先探测实际 Core 版本和本地模型。CPU 测试覆盖错配、目标移位、提示掩码和冻结梯度。

- [x] 准备生成输入与提示对照单元测试，先观察失败。
- [x] 实现生成实验、跑三组，保存日志与样例。
- [x] 实现 Core 并行数值检查，依序运行 TP1/TP2。
- [x] 汇总效果、误差、限制和后续方向，运行原测试。
