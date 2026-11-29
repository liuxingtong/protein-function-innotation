# Shared LLM Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans. 用户已选择共享 LLM、先冻结基线再 LoRA，并授权继续推进。

**Goal:** 把既有冻结 ESM/Qwen 生成配方接入 Trainer，扩展同一 LLM 的 region-query 定位，提供独立 LoRA 对照开关。
**Architecture:** 从旧实验读取固定 cases/split 和逐残基 ESM 缓存；使用 Qwen 自己的 tokenizer。共享 LLM 注释/定位，定位输入不含目标区域，三项损失可分别控制。基线保留旧抽样与优化器/恒定学习率。
**Tech Stack:** PyTorch, Transformers, PEFT, pytest.

## Constraints
- curated 数据继续待用；真实实验仅在共享 liuxingtong 目录运行。
- 不声称本地随机小模型测试复现了旧 Qwen 结果。SSH 不通时交付可运行入口并报告阻塞。
- 生成基线只训练 Translator；共享定位阶段增加 region-query 与残基投影；LoRA 另建配置，不能悄悄改基线。
- 不开启 cycle，不声称已完成 Megatron 训练迁移。

## Tasks
- [x] 1. 写失败测试：真实随机小 Qwen 的冻结梯度、标签偏移、定位无区域泄漏、同蛋白 hard negatives。
- [x] 2. 实现共享 LLM 模型与目标函数；安装已有 hf extra 中的 PEFT 依赖并测试 LoRA 梯度。
- [x] 3. 实现保留原 split/ESM缓存/tokenizer 的 DataBundle，校验 pid/序列泄漏与位置范围，保存内容指纹。
- [x] 4. 扩展 Trainer 的可注入 bundle、token 计数归约、恒定学习率/全参数 decay、replacement sampler；测试恢复。
- [x] 5. 接 CLI 配方和三个阶段 YAML，写共享目录启动脚本和结果对比工具。
- [x] 6. 全套测试、独立审查、记录实际结果与 GPU 未运行部分。

## Execution ledger — 2026-11-22
- 本地完整测试 54 passed（.venv/bin/python -m pytest -q）；shell 语法检查、git diff --check 通过。
- 只读真实缓存核验：ESM dim=320、train=118、validation=33、Qwen token width=35；fingerprint=a1d1ca00afd230c8eb0939691877ccb55db894bb526ac3e28949cffc97aba547。
- 独立审查 review_shared_llm 完成。修复：DDP 各卡 token 数不同的归一化（手算首次 Adam 动量 -.25 RED→GREEN）；HF 可选依赖测试收集；区域对比改为 LLM region Query hidden（RED→GREEN）。
- LoRA 适配器仅更新 q_proj/v_proj 新增参数，随机小 Qwen 梯度检查通过；没有运行真实 LoRA 效果实验。
- 训练/恢复、自由生成不读取参考答案、CLI 离线加载随机小 Qwen 和案例导出均完成软件测试。
- Ruling: 基线保持旧 correct 组配方；LoRA-only 与 grounding 分开配置，避免同时改结构和训练目标。
- Ruling: 联合阶段仍使用均值蛋白提示，当前普通随机微批不保证同蛋白多功能对照，正式局部对比训练还需 batch 组织实验；不把这版称为原文完整实现。
- Blocker: ssh pjlab 返回 Connection closed by 198.18.0.114 port 22。未同步新代码到 pod，未运行 GPU 复现、LoRA 效果对照或 Megatron 迁移；仅交付共享路径启动入口。
- 未使用 curated 数据，未覆盖既有实验记录，未提交/合并其他已有修改。
