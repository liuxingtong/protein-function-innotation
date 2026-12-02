# 共享 LLM：先复现冻结基线，再做独立对照

用户已确定：按原文使用共享 LLM；先冻结 ESM 和 Qwen，只训练 Translator，再单独加入 LoRA。cycle 保持关闭。本轮没有使用新的 protein_train_curated 数据。

## 当前代码结构

```mermaid
flowchart LR
  E[冻结 ESM 逐残基缓存] --> R[选中区域均值]
  R --> T[Translator]
  T --> A[同一 Qwen：功能生成]
  E --> P[完整蛋白提示]
  P --> L[同一 Qwen：功能文字＋region query]
  L --> H[region hidden × 残基投影]
  H --> S[各残基位置概率]
  A --> C[区域 query hidden 与文本 hidden 做局部对比]
  L --> C
```

- `src/pfa/modeling/shared.py`：当前主线的实现；先读 `SharedProteinLLM.forward()` 和 `SharedObjective.__call__()`。同一个 `self.llm` 完成两个方向，没有独立 TextTower。旧架构已归档到 `modeling/legacy.py`。
- `src/pfa/shared_llm.py`：保留旧导入路径，引用上述同一个类，不再放另一份实现。
- `src/pfa/shared_data.py`：读之前的案例和冻结 ESM 缓存；保留原 train/validation；正例/负例/unknown 分开处理。
- `src/pfa/shared_recipe.py`：只加载本地预训练权重，组装模型、损失与 DataBundle。
- `src/pfa/infra/trainer.py`：共用现有训练、验证与恢复，支持有效 token 加权；DDP 按全局 token 总量归一化。

定位分支接收完整蛋白提示和功能文字。目标区域不传给该分支；区域标签只用于监督定位。`<region>` 是可学习的连续 Query，不是对 Qwen 词表新增一个文字编号。其 LLM hidden state 与逐残基投影点积得到位置 logits。

联合阶段，已知区域提示后也加入该 Query，以其经过 LLM 的 hidden state 做区域对比表征；文本表征来自同一 LLM。hard negatives 只来自同蛋白不同功能文本。普通随机微批没有这类配对时，此项为 0；以后正式训练应增加同蛋白多区域的 batch 组织，并记录有效对照数量。当前版本保留均值压缩，不等于原文全部结构细节已经落地。

## 四份配置，各自回答一个问题

| 配置 | 更新什么 | 训练目标 | 用途 |
|---|---|---|---|
| `configs/shared-llm-frozen.yaml` | Translator | 生成 | 先对齐旧 correct 组 |
| `configs/shared-llm-lora.yaml` | Translator＋Qwen LoRA | 生成 | 与上一组只比较 LoRA 这一变化 |
| `configs/shared-llm-grounding.yaml` | Translator＋Query＋残基投影 | 生成＋定位＋局部对比 | 共享 LLM 的双向训练 |
| `configs/shared-llm-grounding-lora.yaml` | 上一组＋LoRA | 同上 | 联合模型的 LoRA 对照 |

联合阶段会新增 Query 位置和训练目标，其结果应与对应联合模型比较，不能把它当作只有 LoRA 变化的实验。LoRA 先采用 rank=8、alpha=16、q_proj/v_proj、dropout=0 的独立配置。

## 冻结复现保留的配方

沿用 `experiment-2026-11-20/` 的 `cases.json`、`features.pt` 和 Qwen2.5-0.5B：118 个训练案例、33 个验证案例，原 split 不重新随机切。ESM-2 8M 作为冻结缓存使用。

- 与旧实验相同的 4 个提示向量；MLP 为 LayerNorm → Linear(256) → GELU → Linear(4×896)。
- Qwen 自己的 tokenizer，原中文指令，指令/提示/padding 不计入答案监督，答案包含 EOS。
- 种子 11/22/33，每个 300 次更新，batch=8。
- `random.Random(seed+10000).choices` 的有放回抽样顺序；恒定学习率 1e-3。
- AdamW betas=(0.9,0.999)、weight_decay=0.01，包含一维参数的 decay，梯度裁剪 1。
- 冻结 Qwen 保持 eval；没有把随机小模型测试值当作预训练实验结果。

旧 correct 组三种子的正确提示验证 token NLL 均值为 2.2483。新配方需要在 GPU 上重跑后逐种子比较；浮点环境、库版本差异仍需结合模型/数据 SHA256 和日志调查。本轮尚未完成该数值复现。

## 在指定共享目录启动

把当前项目源码、配置、脚本及旧实验 generation-results.json 同步到已挂载 GPFS 的 pod，再运行：

```bash
bash scripts/run_shared_recipe.sh frozen
# 核对 frozen 的结果后再启动独立 LoRA 对照。
bash scripts/run_shared_recipe.sh lora
# 共享定位阶段和其 LoRA 对照分开运行。
bash scripts/run_shared_recipe.sh grounding
bash scripts/run_shared_recipe.sh grounding-lora
```

脚本首先确认 GPFS 真实挂载，然后把运行源码放到：
`/mnt/shared-storage-gpfs2/beam-gpfs02/gaozhangyang/liuxingtong/protein-function-innotation/infra-2026-11-22/`

模型、数据、输出和临时文件均在该项目共享目录。脚本不自动串行运行四个阶段，也不覆盖已有实验。中断后使用输出目录的 `resolved.yaml` 和 `--resume last.pt` 或实际已有的周期检查点；首次运行尚未写出检查点时需使用新的输出目录。

训练完每个 seed，自动导出原验证集全部问答案例到 `qa-cases.json`，自由生成只喂蛋白提示和指令，参考答案另存。`summary.json` 汇总最终验证 token NLL；只有完成的冻结生成组会计算相对旧 correct 组的差值。没有在这一轮扩充新的独立测试集。

本地测试使用 Transformers 4.57.3、PEFT 0.18.0、Torch 2.8.0；HF 是可选依赖，基础安装环境会跳过这些可选接口测试。集群沿用匹配 CUDA 的 Torch 镜像，HF 版本可参考 `requirements-shared-llm.txt`。检查点当前包含完整 Qwen 权重，因此需要预留每个 seed 约 1 GB 以上空间；尚未实现只存适配器的轻量检查点。

## 验证与当前阻塞

完整软件测试：54 项通过（2026-11-22）。已验证：随机小 Qwen 的冻结参数范围、原 teacher forcing NLL 对齐、定位不读取区域标签、Query hidden 对比表征、LoRA 梯度、固定 split/抽样、缓存指纹、统一入口与恢复、两进程全局 token 梯度归约。

集群 `ssh pjlab` 当前返回 `Connection closed`。因此本轮仅完成软件测试，真实 ESM/Qwen 的 GPU 复现、LoRA 效果对照、定位质量、NCCL 和 Megatron 迁移均尚未完成。不能据此报告效果提升。
