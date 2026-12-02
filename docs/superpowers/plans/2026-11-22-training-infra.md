# Training Infra Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** 可切换后端的统一训练入口，先交付可运行的 torch/DDP。
**Architecture:** 复用现有模型/损失，抽出后端、数据、检查点与 Trainer；训练状态显式保存。
**Tech Stack:** Python, PyTorch, pytest, YAML.
**Spec:** docs/superpowers/specs/2026-11-22-training-infra-design.md

## Global Constraints
- 不使用 curated 数据；本地只运行软件测试；远程实验遵守 liuxingtong 路径。
- 保留当前分支的既有工作；无需另建框架或安装 Megatron 依赖。
- 中文注释解释函数作用和关键写法。

## Review Focus
- 数据不足一批时不能空转；空集合应报错。
- 相同蛋白或序列不能同时进训练与验证。
- 梯度累积不能缩短更新计划；评估不能改动训练随机状态。
- 恢复必须核验配置、数据和 world size，且不重复或漏掉训练批。
- DDP 验证不能重复补齐样本，不能因各卡验证次数不同死锁。

### Task 1: 数据与后端
Files: src/pfa/infra/data.py, backends.py, tests/test_infra.py, src/pfa/config.py.
Interfaces: build_loaders(dataset,cfg,rank,world)->DataBundle; TorchBackend.prepare(model); resolve_backend(name).
- [x] 测试分组切分、独立序列、固定 epoch 顺序、无重复验证采样、非法配置与后端。
- [x] 运行测试，确认失败后实现。
- [x] 再运行对应测试。

### Task 2: Trainer 与检查点
Files: src/pfa/infra/checkpoint.py, trainer.py; src/pfa/train.py; tests/test_infra.py.
Interfaces: Trainer(cfg,model=None,objective=None,dataset=None).fit(); train(cfg) 保持旧调用方式。
- [x] 测试真实线性模型多批累积、验证、原子检查点、恢复与连续训练一致、错误配置拒绝。
- [x] 运行测试，确认失败后实现。
- [x] 接回原 train 入口，运行全套 pytest。

### Task 3: CLI、DDP 验证与使用文档
Files: src/pfa/cli.py, configs/infra-tiny.yaml, docs/training-infra.md, tests/test_infra_ddp.py.
Interfaces: train --resume; backends; megatron-parity.
- [x] 增加 CLI 和双进程 Gloo 真实训练/恢复测试并先观察失败。
- [x] 实现入口、注释、示例与能力表，运行完整测试并独立复查。

## Execution ledger
Ruling: 原地继续当前 codex 分支，依赖既有未提交的模型与损失修复，避免另建 checkout 丢失依赖。用户已授权推荐方案直接推进，省略重复确认。
Ruling: 第一阶段完整交付 torch/DDP；FSDP2/完整 Megatron 保留明确能力边界，不声称已完成。

Task 1: complete — 分组、采样、非法后端均先见到失败再实现。
Task 2: complete — 参数更新计数、数据/配置恢复拒绝、连续与分段恢复逐项一致。
Task 3: complete — CLI 能力列表、真实 CPU/Gloo 双进程、真实蛋白模型 CE-only 多次更新通过。
Final review: independent read-only reviewer review_training_infra，发现尾批等权和 CPU 测试设备不明确两项，均已修复。
Final: fixed 尾批加权 — test_accumulation_weights_short_batch_by_actual_sample_count RED→GREEN，手算 Adam exp_avg=-0.2。
Final: fixed 测试设备选择 — test_cpu_device_choice_is_explicit RED→GREEN；DDP 统一设置 CPU。
Final: fixed 单 rank NaN 造成其他 rank 等待梯度 — 双进程 check_finite RED→GREEN，全体一致抛错。
Verification: 37 passed；命令 .venv/bin/python -m pytest -q，包含全部原有19项。
Ruling: 当前统一默认模型仅接受 tiny Decoder；HF/Qwen 继续用已有 prompt_experiment，避免旧字节数据管线被误用于 Qwen。完整预训练适配是下一阶段。
Ruling: 集群 SSH 连接关闭；未运行远程 GPU 实验，只完成本地软件测试，未使用 curated 数据。
Integration: 保留当前分支工作区，未合并、推送或提交其他已有研究修改。
