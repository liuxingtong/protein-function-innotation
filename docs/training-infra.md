# 统一训练底座：从这里读代码

训练控制从研究模型中抽出后，现已增加共享预训练 LLM 配方。`train.recipe: pfi` 保留原小模型；`shared_llm` 接入冻结 ESM 缓存、Qwen tokenizer、共享定位和独立 LoRA 开关。阶段入口见 [共享 LLM 实施说明](shared-llm.md)。PyTorch 单进程/DDP 已接通，完整 Megatron 训练与 FSDP2 是后续接入阶段。

```mermaid
flowchart LR
    C[CLI 与 YAML] --> T[Trainer]
    D[Data：切分与采样] --> T
    T --> M[Model：Encoder → Translator → Decoder]
    M --> O[Objective：选择损失]
    O --> B[Backend：梯度同步与参数更新]
    B --> T
    T --> E[验证与 metrics.jsonl]
    T <--> K[Checkpoint：参数与训练位置]
```

## 五层各管什么

| 层 | 当前文件 | 人话解释 |
|---|---|---|
| Data | `src/pfi/infra/data.py` | 哪些样本用来学习、哪些留着检验、每张卡读哪部分 |
| Model | `src/pfi/modeling/shared.py` | 蛋白向量怎样变成提示，再影响文字和位置预测 |
| Objective | `src/pfi/modeling/shared.py` | 默认生成、直接定位和局部对比三个目标；旧架构损失在 `modeling/losses.py` |
| Trainer / Backend | `src/pfi/infra/trainer.py`、`backends.py`、`optim.py` | 重复训练、何时更新、如何同步不同 GPU |
| Checkpoint | `src/pfi/infra/checkpoint.py` | 保存模型、优化器，以及已经读到哪一批 |

`Trainer(cfg, model=None, objective=None, dataset=None, data_builder=None)` 是统一入口：默认使用现有蛋白模型与损失；传入其他 `nn.Module`、可调用的 objective 与返回 DataBundle 的 data_builder，可以共用训练控制。`shared_llm` 配方据此接入缓存特征及 Qwen tokenizer。当前尚不是任意科学数据的通用加载器。

## 这次改变了哪些行为

1. `train.steps` 是参数更新次数。`steps=4, grad_accum=2` 会处理八个微批，执行四次 AdamW 更新。学习率与日志、验证、保存周期都按更新次数推进。
   累积窗口内按各微批实际样本数加权，因此不足一批的数据不会被过度重视。
2. 按蛋白编号和完全相同序列的连通分组切训练/验证；同一组不跨集合。`val_fraction` 为近似比例，实际样本数保存在 manifest。此策略不是同源聚类隔离，也不会自动遵循任务文件自带的 split；带官方 split/cluster 的数据需要专门适配器后再使用。
3. DDP 每个 epoch 打乱并分配训练样本；为保证各卡更新次数相同，不能整除时会补少量样本。manifest 记录补齐数量。验证样本不补齐、不重复。
4. 不够一个 batch 的数据保留；空数据立即报错。只有一个蛋白组时，可设置 `val_fraction: 0` 关闭验证。
5. `eval_every` 真正控制验证，`save_every` 单独控制保存；两者设为 0 可以关闭周期任务。始终保存 `last.pt`。
6. 默认启用生成、直接定位、区域语义对比三个目标，`cycle_weight` 已设为 0。`localize_weight` 把原来固定的 0.5 变为配置，默认值不变。权重为 0 时不计算该目标。想只做文本生成，可再关闭直接定位与对比目标。默认模型仍会执行完整 forward，尚未按目标裁剪计算图。
7. `cycle` 辅助分支保留用于后续对照实验；它使用 teacher forcing 内部特征，当前不参与默认总损失。

## 怎样看训练输出

每个运行目录包含：

- `manifest.json`：配置、数据指纹、切分索引、进程数、样本计数。
- `metrics.jsonl`：每行一条 `train` 或 `eval`，包含更新步数和各项损失。训练日志代表当前更新所处理的微批，非多步滑动均值。
- `step_2.pt` 等：周期检查点；`last.pt`：本次结束时的检查点。

验证指标当前是按样本数加权的批次损失均值；CE 不是按所有有效 token 汇总的 NLL，InfoNCE 也是各卡批内对比损失，不含跨卡负例。要评价注释质量，继续使用独立问答案例与语义评审。

## 如何启动与恢复

以下命令均在已挂载共享目录的 pod 中执行：

```bash
cd /mnt/shared-storage-gpfs2/beam-gpfs02/gaozhangyang/liuxingtong/protein-function-innotation
# 没有安装 pfi 命令时，用 PYTHONPATH 指向源码。
PYTHONPATH=src python -m pfi.cli backends
PYTHONPATH=src python -m pfi.cli train --config configs/infra-tiny.yaml
# 多卡：仍然使用同一个 train 入口。
PYTHONPATH=src torchrun --standalone --nproc_per_node=2 -m pfi.cli train --config configs/infra-tiny.yaml
# 从中途检查点继续同一份四步计划，不能同时修改 steps 改变学习率计划。
PYTHONPATH=src python -m pfi.cli train --config configs/infra-tiny.yaml \
  --resume results/infra-tiny/step_2.pt
```

精确恢复要求同样的数据、模型、损失、训练计划、进程数和设备类型，以及确定性的样本处理与数值运算；日志目录和记录频率可以改变。保存发生在完整参数更新后，不保存尚未完成的梯度累积。保存 Python/Torch CPU/当前 GPU 的随机状态，不保证自定义 NumPy 或有状态数据增强的恢复。

`Trainer.fit(max_updates=2)` 可在固定的四步计划中于第二步保存退出；这不会把原来的四步学习率计划缩成两步。

## 后端的实际接入情况

| 后端 | 已实现 | 下一步 |
|---|---|---|
| torch | 单进程、DDP、AdamW、梯度累积、验证、完整恢复、共享 HF LLM 配方 | GPU 验证冻结基线并接 Megatron |
| Megatron-Core | 独立 TP1/TP2 logits、梯度、更新、恢复对齐检查 | 显式蛋白提示适配器、真实模型权重、Megatron DDP/优化器/分布式检查点 |
| FSDP2 | 配置名和能力状态，选择训练会明确报错 | 分片策略、DTensor 梯度裁剪与分片检查点 |

原 `pfi.prompt_experiment` 保留作为结果对照；新入口用 `train.recipe: shared_llm` 接入 Qwen 自己的 tokenizer 和答案标签。`pfi` 配方继续使用 tiny 解码器。Bridge、NeMo 和 Transformer Engine 尚未成为此入口的必需依赖。

Megatron 正确性检查可复用现有脚本或新 CLI，在同一环境依次运行：

```bash
PYTHONPATH=src torchrun --standalone --nproc_per_node=1 -m pfi.cli megatron-parity --out results/infra-parity
PYTHONPATH=src torchrun --standalone --nproc_per_node=2 -m pfi.cli megatron-parity --out results/infra-parity
```

这两条检查使用小型随机 GPT，不加载 Qwen，也不是完整蛋白模型训练。

## 本轮验证

测试包含真实小模型的 AdamW 更新、评估、保存和恢复，以及两个 CPU/Gloo 进程的 DDP 同步和空验证分片；还检查了原蛋白模型通过统一入口完成前向/反向/评估。分段恢复与连续训练的最终参数逐项相同。

2026-11-22 完整运行 `.venv/bin/python -m pytest -q`：37 项通过。包括关闭辅助目标后的真实蛋白模型 DDP、多卡 NaN 同步报错，以及尾批加权的手算动量检查。测试明确设置 `train.device: cpu`；正式训练可使用默认的 `auto` 或指定 `cuda`。

本轮没有使用 `protein_train_curated`，没有新增蛋白模型效果实验。集群 SSH 当前返回连接关闭，GPU/NCCL 与 Megatron 新入口尚未在本轮重新验证。
