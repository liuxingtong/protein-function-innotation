# reference/ — Megatron + NeMo 源码阅读地图

> 配图与逐行注释版：`docs/megatron-nemo-map.svg`（一张总图）、
> `docs/megatron-nemo-annotated.html` / `.pdf`（五个模块的逐行注释）。

这里是**只读的参考源码**，不安装、不 import、不参与 `pfa` 的构建。
`reference/*` 已在 `.gitignore` 里排除，仓库里只留这份 README。

拉取方式：`blobless + sparse`（`--depth 1 --filter=blob:none --sparse`），
只取要读的目录，所以只有 52 MB，不是完整仓库（完整约 500 MB+）。
需要别的目录时：`git -C <repo> sparse-checkout add <path> && git -C <repo> read-tree -mu HEAD`。

---

## 1. 四份副本

| 目录 | 版本 | 内容 | 文件/体积 |
|---|---|---|---|
| `Megatron-LM/` | main @ `ccbf656` (2026-11-19) | `megatron/core` + `megatron/training` | 828 / 22M |
| `Megatron-Bridge/` | main @ `7948591` (2026-11-19) | 整个 `src/megatron/bridge` | 1050 / 18M |
| `NeMo/` | main @ `e201698` (2026-11-19) | `nemo/core` `nemo/lightning` `nemo/utils` | 149 / 5.3M |
| `NeMo-2.6/` | tag `v2.6.0` @ `4d313cf` (2025-12-03) | `nemo/collections/llm` `nemo/lightning` `nemo/core` | 406 / 7.0M |

> 拉取时走了镜像 `gh.dpik.top`（直连只有 ~13 KB/s）。`.git` 里是 blobless 部分克隆，
> 后续补文件需要能连上这个镜像。

## 2. 一个必须先知道的事实：NeMo 的 LLM 栈搬家了

- `NeMo` main 分支里**已经没有** `nemo/collections/llm`，也没有 `MegatronStrategy` / `MegatronParallel`。
  `nemo/collections` 只剩 `asr / audio / common / speechlm2 / tts`。
- LLM 那一整套（`GPTModel`、`MegatronStrategy`、训练 recipe、PEFT、权重转换）现在在 **Megatron-Bridge**。
- v2.6.0 是最后一个还带完整 LLM 栈的版本，所以单独拉了一份 `NeMo-2.6/`。

结论：**学"模块化架构"读 `NeMo-2.6` + `Megatron-Bridge`；学"并行内核"读 `Megatron-LM`。**

## 3. 分层

```
┌──────────────────────────────────────────────────────────────┐
│ NeMo  框架层                                                  │
│   ModelPT / Connector / Config / collections（领域插件）       │
│   v2.6 及以前：MegatronStrategy + MegatronParallel             │
│   → 回答"一个模型怎么被配置、保存、恢复、按领域组织"            │
└───────────────────────────┬──────────────────────────────────┘
                            │ 驱动
┌───────────────────────────▼──────────────────────────────────┐
│ Megatron-Bridge  模型接入层                                   │
│   ModelProvider  声明式描述"这个模型长什么样"                  │
│   conversion/    HF state_dict ↔ Megatron state_dict          │
│   recipes/       超参 + 数据 + 并行配置 = 一个可跑的实验        │
│   → 回答"怎么把外部模型接进来并在 Megatron 上跑起来"           │
└───────────────────────────┬──────────────────────────────────┘
                            │ 使用
┌───────────────────────────▼──────────────────────────────────┐
│ Megatron-Core  并行内核层                                     │
│   parallel_state          所有 TP/PP/DP/CP 进程组的唯一真相    │
│   tensor_parallel.layers  Column / RowParallelLinear          │
│   TransformerConfig → Block → Layer → Attention / MLP         │
│   distributed / dist_checkpointing / packed_seq_params        │
│   → 回答"张量怎么切、梯度怎么同步、显存怎么省"                 │
└──────────────────────────────────────────────────────────────┘
```

## 4. 精读路线

不要从目录结构读，按依赖顺序读。三步走。

### 第一步：并行内核（1~2 天）

| 文件 | 行数 | 看什么 |
|---|---|---|
| `Megatron-LM/megatron/core/parallel_state.py` | 3271 | 只需读前 400 行 + `initialize_model_parallel()`。TP/PP/DP/CP 的 rank 分组全在这里，其它模块都来问它要 group |
| `Megatron-LM/megatron/core/tensor_parallel/layers.py` | 1814 | `VocabParallelEmbedding`、`ColumnParallelLinear`、`RowParallelLinear` 三个类。**这是你扩展自己模型时唯一必须掌握的切分规则** |
| `Megatron-LM/megatron/core/transformer/transformer_block.py` | 887 | PP 边界在哪、`_checkpointed_forward` 怎么重算、层怎么按 rank 切片 |
| `Megatron-LM/megatron/core/packed_seq_params.py` | 114 | 短，10 分钟读完。变长 batch 怎么打包（后面接蛋白序列要用） |
| `Megatron-LM/megatron/core/distributed/distributed_data_parallel.py` | 862 | DP 的梯度桶 + all-reduce 时机 |

### 第二步：模型怎么被"描述"而不是被"写死"（1~2 天）

| 文件 | 行数 | 看什么 |
|---|---|---|
| `Megatron-Bridge/src/megatron/bridge/models/model_provider.py` | 864 | **核心**。`ModelProvider` = 一份 dataclass 声明 → 自动生成 Megatron 模型。这就是"模块化"的真身 |
| `Megatron-Bridge/src/megatron/bridge/models/common/base.py` | 226 | `ModelBuilder`：把 config 变成 module，TP 属性在这里注入 |
| `Megatron-Bridge/src/megatron/bridge/models/common/heads.py` | 180 | 输出头怎么写才 TP-safe（你的 LocalizeHead 直接抄这个结构） |
| `Megatron-Bridge/src/megatron/bridge/models/conversion/` | — | `AutoMapping` 修 state_dict key，接 HF 权重时用 |
| `Megatron-Bridge/src/megatron/bridge/recipes/llama/` | — | 一个完整 recipe 长什么样，最短的范例 |

### 第三步：训练循环与 Lightning 包装（2~3 天）

| 文件 | 行数 | 看什么 |
|---|---|---|
| `Megatron-Bridge/src/megatron/bridge/training/gpt_step.py` | 799 | forward_step + loss_func 的接口契约。**你的双任务 loss 就挂在这** |
| `Megatron-Bridge/src/megatron/bridge/training/train.py` | 1855 | 完整训练循环，对照 `megatron/training/training.py` 看它省了什么 |
| `NeMo-2.6/nemo/lightning/pytorch/strategies/megatron_strategy.py` | 1461 | `MegatronStrategy`：Lightning 的 `strategy` 接口怎么接到 Megatron 上 |
| `NeMo-2.6/nemo/lightning/megatron_parallel.py` | 1910 | `MegatronParallel`：把 nn.Module 包成 TP/PP 感知的容器 |
| `NeMo-2.6/nemo/collections/llm/gpt/model/base.py` | 817 | `GPTModel`（NeMo 层）↔ `GPTModel`（Megatron 层）的包装关系 |
| `NeMo-2.6/nemo/core/classes/modelPT.py` | 2156 | `ModelPT`：`setup_training_data` / `configure_optimizers` 这套约定 |

### 可选：配置对象

`Megatron-LM/megatron/core/transformer/transformer_config.py`（5337 行）不要通读，
只搜 `tp_comm_overlap`、`sequence_parallel`、`recompute_*`、`num_layers_per_virtual_pipeline_stage` 这几个字段，
用它当字典。

## 5. 映射到我们自己的模型

`pfa` 现在是自己手写的 DDP，迁到 Megatron 时每个模块的落点：

| pfa 模块 | 落到哪 | 具体做法 |
|---|---|---|
| `ESM2Encoder` | 自定义 `MegatronModule` | 内部线性层换 `ColumnParallelLinear` / `RowParallelLinear`；`parallel_state` 从 `initialize_model_parallel` 拿 group |
| `RegionPooler` | 普通 `nn.Module`，放 TP 之外 | 只沿序列维池化，hidden 维不动，不需要切分 |
| `MLPTranslator` | TP 成对切 | 第一层 `ColumnParallelLinear`，第二层 `RowParallelLinear`，否则 all-reduce 位置错 |
| `MegatronDecoder` | `GPTModel` 子集 | 用 `packed_seq_params` 把"蛋白 token + 文本 token"拼成一条序列，而不是现在的广播 memory（这是那个待修的 bug） |
| `LocalizeHead` | 普通 head | 照 `models/common/heads.py` 的结构 |
| `compute_loss`（CE + InfoNCE + cycle） | `loss_func` | 挂到 `training/gpt_step.py` 那种 `forward_step` 契约上；InfoNCE 的跨 rank 负样本要用 all-gather |

## 6. 常用检索

```bash
cd reference

# 谁在用 parallel_state 的某个函数
grep -rn "get_tensor_model_parallel_world_size" Megatron-LM/megatron/core | head

# 看一个 ModelProvider 的完整定义
sed -n '1,120p' Megatron-Bridge/src/megatron/bridge/models/model_provider.py

# 找所有 forward_step（loss 的挂载点）
grep -rn "def forward_step" Megatron-Bridge/src | head

# NeMo 里模块化注册的入口
grep -rn "class ModelPT" NeMo-2.6/nemo/core/classes/modelPT.py
```
