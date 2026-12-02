# 离线 Qwen → Megatron：完成了什么，连 VPN 后怎样验证

范围：ESM 使用现有冻结缓存，Qwen 全冻结，只训练 Translator；TP=1/2，PP=1。cycle 关闭，保留 `prompt_fp32`。沿用已在 H200 复现的 HF 配方，不改旧实验和数据。

## 文件与阅读顺序

1. `src/pfa/qwen_conversion.py`：纯 CPU 权重转换与反向转换，没有 Megatron 导入。
2. `src/pfa/megatron_qwen.py`：local GPT 构造、严格加载和 `MegatronQwenAdapter`。
3. `src/pfa/megatron_qwen_check.py`：真实权重的 HF→TP1→TP2 GPU 验收入口。
4. `src/pfa/qwen_convert_cli.py`：真实 safetensors 的 CPU 审计与可选分片导出。
5. `scripts/run_megatron_qwen_check.sh`：在已有双卡 GPU pod 中启动三阶段验收。

## 权重怎样拆

Qwen2.5-0.5B：hidden=896、24 层、14 个 query heads、2 个 KV groups，每个 head=64，FFN=4864，词表=151936，RoPE base=1e6，RMSNorm eps=1e-6。

| 张量 | TP1 | TP2 每卡 | 关键规则 |
|---|---|---|---|
| QKV weight | 1152×896 | 576×896 | 每组 7 个 Q heads，再跟 K、V；整组切分 |
| 注意力输出 weight | 896×896 | 896×448 | 按输入特征切列 |
| SwiGLU fc1 | 9728×896 | 4864×896 | 每卡持有自己的 gate2432 + up2432，不能直接把全矩阵对半切 |
| SwiGLU fc2 | 896×4864 | 896×2432 | 按输入特征切列 |
| embedding / 输出头 | 151936×896 | 75968×896 | 只按词表切一次；Qwen 使用 tied head |
| RMSNorm weight | 896 | 896 | 每卡复制，拼回时检查一致 |

优先使用 `add_bias_linear=False, add_qkv_bias=True`。若目标旧 Core 没有独立 QKV bias 开关，明确记录 fallback，并把 o_proj / MLP 多出的 bias 置零。未知参数或不匹配形状会报错，不会用随机权重悄悄补齐。

## 蛋白提示怎样进入 Core

```text
冻结 ESM 缓存 → 区域均值 → fp32 Translator → [B,K,D]
Qwen 词表 embedding                         → [B,T,D]
                         拼接并转成 [K+T,B,D]
                                      ↓
                          GPTModel(decoder_input=...)
```

适配器直接复用 `VocabParallelEmbedding`，让它内部完成词表分片归约。不会再次拼 embedding、不会额外求和提示梯度，也不使用 `_memory`、闭包或 embedding monkey patch。Core 输出设置 `parallel_output=False`，返回完整词表 logits。

接口兼容现有 `SharedProteinLLM.annotate()`：

```python
adapter, audit = build_megatron_qwen(hf_state, spec, tp, rank, dtype)
model = SharedProteinLLM(adapter, source_dim, tokens=4, seed=11, prompt_fp32=True)
```

调用 factory 前，必须按顺序初始化 NCCL → model parallel → Megatron RNG。构造和加载由验收入口示范。适配器当前只接冻结注释方向，不支持共享定位 hidden state、LoRA、KV cache 或自由生成；不将这些尚未验收的能力伪装成 HF 接口。

这轮没有把 `train.backend=megatron` 标成完整训练后端，也没有把普通 DDP 包到 TP 模型外面。先通过独立入口验收，再接通统一 Trainer 的 Megatron 调度与持久化生命周期。

## 已完成的离线验证

- 本地真实 0.5B safetensors 已审计：TP1/2 拆分再拼回逐元素完全一致，无 dtype 转换。
- 独立随机小 Qwen CPU 数学测试：直接使用转换后的 TP 分片计算 RMSNorm、GQA、RoPE、SwiGLU、embedding/head，对齐 HF logits 与输入梯度；不通过反向转换抵消错误。
- 适配器 CPU 边界测试：显式输入/位置/掩码、提示梯度、tied head 的 `weight=None` 情况、SharedProteinLLM 一步更新和恢复。
- 审计文件：`docs/experiments/2026-11-23-offline-megatron/conversion-audit.json`，包含全部分片形状和模型 SHA256；`gpu_verified: false`。

CPU 数学测试不运行 Core 内核。参考源码是 main 快照，目标镜像是 `0.16.0rc0`；factory 会核对配置字段，实际 local RMSNorm、GPU 通信与数值误差需上卡确认。

重复 CPU 审计：

```bash
PYTHONPATH=src .venv/bin/python -m pfa.qwen_convert_cli \
  --model runs/models/Qwen2.5-0.5B \
  --out docs/experiments/2026-11-23-offline-megatron
```

默认只写小报告，不复制大权重；加 `--export` 才写 TP1/2 rank 文件。GPU checker 直接读 HF 权重并转换，不依赖预先导出的分片文件。

## 连 VPN 后的执行顺序

先把本轮源码与脚本同步到共享项目目录，再在已经挂载 GPFS 的双 H200 pod（沿用 slime:v0）中运行：

```bash
cd /mnt/shared-storage-gpfs2/beam-gpfs02/gaozhangyang/liuxingtong/protein-function-innotation
bash scripts/run_megatron_qwen_check.sh fp32
# fp32 验收通过后，再单独验证 bf16；提示继续保持 fp32。
bash scripts/run_megatron_qwen_check.sh bf16
```

脚本默认使用旧 `experiment-2026-11-20/` 中的 Qwen、cases.json 和 features.pt。所有输出、源码快照、日志、临时目录均在指定 liuxingtong 项目共享目录。未挂载 GPFS 或不足双卡时停止，不自动申请或提交集群作业。

三阶段：

1. HF：使用真实 Qwen 和固定两条训练案例，记录参考 logits、loss、提示梯度、Translator 梯度和一次 AdamW 更新。
2. Core TP1：相同数据与参数初始化，对照 HF。
3. Core TP2：对照已通过的 TP1，同时检查两卡复制的 Translator 梯度一致；只检查、不再次归约梯度。

这是数值诊断，不是新一轮模型效果实验。默认 fp32 容差 atol=1e-4、rtol=1e-3；bf16 单列为 0.05/0.05。报告保留实际误差；失败时不自动放宽阈值。bf16 宽松检查不能替代 fp32 验收。

每阶段还保存 Translator/AdamW，故意破坏参数及 step/exp_avg/exp_avg_sq 后恢复，检查输出和优化器 slot 原样恢复。此检查点不是完整 Megatron 分布式重分片检查点。

模型 SHA256、数据指纹、案例索引、精度、种子和提示数量必须与参考文件相同；否则拒绝比较。只有 HF、TP1 和 TP2 两个 rank 均通过，才会写出 `summary.json` 的 `passed: true`。

**已连集群并完成 GPU 验收（2026-11-23）**：双 H200 上 HF → TP1 → TP2 全部通过，
`GPU_CHECK_PASSED`（作业 `pfa-mgstat-1123-14866673`）。权重加载误差 0.0，
logits 相对 L2 3.2e-06、余弦 0.999999999995，检查点与优化器恢复均为 0.0。
详细数据见 `docs/experiments/2026-11-23-megatron-gpu-acceptance/README.md`。

两处与本文档初稿不同，已按实测修正：

- 该镜像 Core 0.16.0rc0 的 `_preprocess` 为 `if decoder_input is not None: pass`，
  软提示走官方入口即可，无需包 embedding。
- Qwen2.5 的 QKV 带 bias 而 MLP 不带；本版本有独立 `add_qkv_bias`，`zero_bias_parameters` 为空。

判据说明：大张量（300 万元素）用整体 RMS 相对 L2 + 离群比例，而不是会被个别离群点主导的
`max_abs`/`allclose`。`max_abs` 仍完整记录在报告里。

LoRA、定位质量及完整 Megatron 训练调度仍按后续阶段单独验收。

本轮完整软件测试结果：`65 passed`（2026-11-23）；shell 语法及 CLI 帮助检查通过。真实权重 CPU 审计覆盖 290 个源参数键。新增源码尚未同步到 GPU pod，当前没有 Core GPU 通过报告。

## 2026-11-23：离线定位 GPU 数值超差

新增可复现工具 `scripts/diagnose_qwen_cpu.py` 与 `cpu-diagnosis.json`。这是同一真实 Qwen2.5-0.5B 权重和两条训练案例的 CPU 数值诊断，不是新的模型效果实验，也不执行实际 Megatron 内核。本地 Torch 2.8.0 / Transformers 4.57.3；GPU 报告环境为 Torch 2.9.1 / Transformers 5.3.0，不能把 CPU 数字当作 GPU 的逐值复现。

```bash
PYTHONPATH=src .venv/bin/python scripts/diagnose_qwen_cpu.py \
  --model runs/models/Qwen2.5-0.5B \
  --cases runs/stage1-grounding/selected-cases.json \
  --features runs/stage1-grounding/features-ec986935ab5eef5b.pt \
  --out docs/experiments/2026-11-23-offline-megatron/cpu-diagnosis.json
```

固定权重和输入，每次只改一个计算环节：

| CPU 对照 | 最终有效位置 logits 最大差 |
|---|---:|
| HF 形式的完整数学重建 vs HF SDPA | 0 |
| 仅把 QKV/gate/up 合并为转换布局 | 0 |
| 仅把 SDPA 换成显式 attention（也等于此环境中 HF eager 对照） | 0.001462 |
| 仅改成 Core 形式的 sequence-first matmul + 独立 bias add | 0.001833 |
| 仅改用 CPU native RMSNorm | 0 |
| 合并 Core 形式 linear + 显式 attention + native RMSNorm | 0.002839 |

第一层 QKV 中，融合 bias 的 `F.linear` 与 matmul 后独立加 bias，已产生最大 0.000381 的差异；QKV 排列本身误差为 0，sequence-first 重排在该 CPU 对照中也为 0。该舍入路径差异可以随 24 层传播，而不需要改错权重或 RoPE。

| 检查量 | CPU Core 形式重建 vs HF | 既有 GPU Core TP1 vs HF |
|---|---:|---:|
| logits 最大差 | 0.002839 | 0.003313 |
| loss 绝对差 | 0.00000477 | 0.000000954 |
| Translator 梯度最大差 | 0.000762 | 0.000867 |
| 一次 AdamW 后参数最大差 | 0.001112 | 0.001539 |

CPU 梯度的整体相对 L2 误差约 5.6e-5，cosine 约 0.99999999945。只有约 28/1003904 个 Translator 梯度分量发生符号翻转，翻转处参考梯度最大约 1.13e-5（裁剪前）。Adam 的归一化会放大这类很小梯度的变化；因此“更新后个别参数差 1e-3”不能直接推出转换布局错了。

这里确认的是：计算路径差异足以在 CPU 上产生与 GPU 同量级的前向、反向和更新差异。GPU 的唯一根因仍需实际 Core 的逐层/逐算子对照；GPU RMSNorm、GEMM 和 attention 内核尚未被该 CPU 重建覆盖。不能因为 loss 很接近就直接判定结构一定正确，也不能因为重复得到同一差值就排除确定性的浮点累计误差。

验收入口已增加相对 L2、RMS、失败元素比例及 fp64 统计的 cosine，原 allclose 判据不变；没有放宽容差或修改模型运算。TF32 模式加入输入 identity 和报告，防止不同精度条件的参考混用。旧参考需重新生成，现有启动脚本会为每轮新建目录并依次重跑 HF/TP1/TP2。

下一次 GPU 诊断优先比较第一层的输入归一化、QKV（RoPE 前/后）、attention 输出，再比较 MLP 与各 block 输出，并先做 HF SDPA/eager 自身对照。定位到具体算子前，不把 Core 迁移标记为已通过。
