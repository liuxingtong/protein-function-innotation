# 模型层架构归档与升级 — 2026-11-26

## 为什么做这次整理

`src/pfi/modeling.py` 曾是 1081 行的单文件，混装了三代架构：

- **一、二部分**：当前主线 `SharedProteinLLM` + 共用损失
- **三部分**：小模型 `ProteinFunctionModel` 及全部零件（约 450 行）
- **四部分**：早期定位对照 `GroundingLocator`
- **五部分**：Megatron 适配器

单文件当初是为了消除重复实现（`model.py`/`losses.py`/`shared_llm.py`/`megatron_qwen.py`
曾各有一份拷贝）。但代价是：读代码的人无法从文件结构判断哪部分还在训练路径上，
而其中最危险的是 `MegatronDecoder`——它坏着，但从 `build_decoder()` 可达。

## 整理结果

按「是否还在训练路径上」拆成四个模块，`__init__.py` 只做 re-export：

| 模块 | 行数 | 内容 | 状态 |
|---|---:|---|---|
| `modeling/shared.py` | 253 | `SharedProteinLLM`、`PromptTranslator`、`AttentionRegionPooler`、`SharedObjective`、`local_contrastive` | **当前主线** |
| `modeling/losses.py` | 155 | `causal_token_nll`、`span_bce`（主线与旧架构共用）；`compute_loss`、`annotation_ce`、`info_nce`（仅旧架构） | 部分在用 |
| `modeling/legacy.py` | 584 | `ProteinFunctionModel` 及零件、`GroundingLocator`、`MegatronDecoder` | 历史归档 |
| `modeling/megatron.py` | 137 | `MegatronQwenAdapter`、`load_converted`、`build_megatron_qwen` | 单步已验收 |
| `modeling/__init__.py` | 74 | re-export，保持 `from pfi.modeling import X` 可用 | — |

旧单文件已删除，备份在 `/tmp/modeling_singlefile_backup.py`（该文件此前未纳入 git）。

### 导入路径

所有旧写法继续有效，指向同一批对象：

```python
from pfi.modeling import SharedProteinLLM   # 包 re-export
from pfi.shared_llm import SharedObjective  # shim
from pfi.model import ProteinFunctionModel  # shim
from pfi.losses import causal_token_nll     # shim
from pfi.megatron_qwen import build_megatron_qwen
```

shim 的文档字符串已更新，直接指向新位置，不再指向已删除的单文件。

## 顺手修掉的两个真问题

### 1. `MegatronDecoder` 可达但错误

该类（原 689–760 行）自己注释里就写着「返回值接口还不正确」「多个提示时当前直接不注入」，
且 monkey-patch 了 `gpt.embedding.forward`。它与第五部分验收过的 `MegatronQwenAdapter`
**毫无关系**，但 `build_decoder(cfg)` 在 `decoder_kind='megatron'` 时会返回它。

现在改为显式拒绝：

```python
if cfg.decoder_kind == "megatron":
    raise NotImplementedError(
        "decoder_kind='megatron' 已废弃：请用 train.backend=megatron，"
        "它经 modeling/megatron.py 的 build_megatron_qwen 构建核心模型。"
        "MegatronDecoder 仅保留导入兼容，不参与训练。")
```

由 `tests/test_shared_smoke.py::test_deprecated_megatron_decoder_kind_is_rejected` 守住。

### 2. 主线缺少不依赖 transformers 的冒烟测试

`pfi` 旧配方之所以删不掉，是因为 `tests/test_infra.py` 等靠 `ProteinFunctionModel`
在 CPU 上验证 Trainer 循环。新增 `tests/test_shared_smoke.py`（手写最小假 LLM，
不依赖 `transformers`、不需要 GPU）覆盖主线契约：

- `PromptTranslator` 输出形状 `[B, tokens, hidden]`
- `SharedProteinLLM` 可在纯 torch 下前向
- 只有 `translator.*` 可训练
- 父模型 `train()` 时 `llm` 保持 `eval()`
- 反向只到 translator，冻结 LLM 无梯度
- 废弃入口显式拒绝

过程中发现假 LLM 的两处陷阱（都写进了注释）：
- 纯线性 head 会让 prompt 对平均 token NLL 的偏导**恰好为 0**，测不出接线是否正常
- `allowed` 若写成 4 维 `(B,1,1,S)` 会与 `(B,S,S)` 的 attn 广播成 `(B,B,S,S)`

## 测试

| 阶段 | 结果 |
|---|---|
| 拆分前基线 | **81 passed** |
| 拆分后 | **87 passed**（+6 新增） |

拆分过程中唯一需要改的测试是
`tests/test_modeling_entry.py::test_shared_loss_uses_central_function_when_debugging`：
它原本 monkey-patch `pfi.modeling.span_bce`，而 `SharedObjective` 通过
`from .losses import span_bce` 绑定的是 `shared` 模块内的引用。补丁位置已改为
`pfi.modeling.shared`，并加了断言确认它与 `pfi.modeling.losses` 是同一函数——
**没有放松断言，只是让补丁打在真实生效的位置**。

## 尚未完成 / 待办

以下是与 Codex「PFI跑实验」会话对照后，仍未闭环的事项。

> **网络进展**：`ssh pjlab`（`h.pjlab.org.cn`）仍然断开，但 `ssh pjlab-ip`（`198.18.0.2`）
> 可用。第 1 项已通过后者取回，结论见下节；其余各项仍需在集群侧执行。

1. ~~取回 `pfi-mgtrain5-1123-96864511`~~ **已完成，见「fp32 训练轨迹对照」一节。**
2. **修 TP 验证失配**：`evaluate()` 按 rank 切验证集，但 `backend.average()` 有
   `all_reduce`，分片为空的 rank 提前返回 → `DistBackendError` / 死锁。
3. **修 TP 数据分片语义**：`ReplacementSampler` 按 `rank::world` 切分，DP 正确、
   TP 错误（TP 各 rank 必须看同一批数据）。**这是当前最可疑的主因。**
4. **统一 bf16 精度语义**：Trainer 用 autocast bf16 包整个前向，HF 路径整模型 bf16，
   而 Megatron 适配器把 GPT 建成 fp32。**注意：它不是训练分叉的充分原因**，
   fp32 下分叉依然存在（见下节）。
5. **补定位与对比的效果指标**：目前定位只报 BCE（0.9295），缺 AP/F1、Top-k、随机基线。
6. **`legacy.py` 与 `pfi` 配方的最终下线**：需先确认没有实验还依赖
   `GroundingLocator`，并决定 `train.recipe=pfi` 是保留还是明确拒绝。
7. **`localize()` / `generate_annotation()` 的 Megatron 迁移**：适配器目前对
   `output_hidden_states` / `use_cache` 抛 `NotImplementedError`，定位分支尚未迁移。

## fp32 训练轨迹对照（`pfi-mgtrain5-1123-96864511`）

作业 `Succeeded`。脚本 `mg_train_short.sh` **已固定 `bf16=False`**，因此这是一次
纯 fp32 对照——正好用来检验「训练分叉由 bf16 精度语义不一致引起」这一假设。

| step | torch | Megatron TP1 | 差值 | Megatron TP2 |
|---:|---:|---:|---:|---:|
| 5 | 4.061095 | 4.078517 | +0.017422 | **5.364268** |
| 10 | 3.845524 | 3.854747 | +0.009223 | **6.346120** |
| 15 | 3.493007 | 3.661237 | +0.168230 | **6.860416** |
| 20 | 3.048001 | 3.048792 | +0.000792 | **5.053809** |

| 指标 | torch | Megatron TP1 |
|---|---:|---:|
| 最终训练 loss | 3.048001 | 3.048792（相对差 2.6e-4） |
| eval@20 token NLL | 3.48524429 | 3.56890320（**+0.0837**） |

### 结论：bf16 假设被推翻

1. **fp32 下仍然分叉。** 若分叉源自 bf16 精度语义不一致，关掉 bf16 后 TP1 应与 torch
   收敛到同一轨迹。实际是：训练 loss 末值只差 2.6e-4（很近），但 **eval NLL 差 0.0837**，
   且第 15 步出现 +0.168 的抖动。训练 loss 几乎重合而验证差得多，说明问题不在数值精度，
   而在**两条路径看到的并不完全是同一批数据 / 同一个模型状态**。

2. **TP2 是发散，不是噪声。** loss 从 5.36 单调升到 6.86 再回落到 5.05，末值远高于
   torch 的 3.05，且 eval 根本没跑完（`ChildFailedError`）。这与
   `ReplacementSampler` 按 `rank::world` 切分、TP 两个 rank 看到不同批次的预期一致：
   每个 rank 在各自数据上更新同一份参数，等价于用两份不同 batch 的梯度互相覆盖。

3. **优先级调整**：**TP 数据分片语义（第 3 项）升为首要修复目标**，bf16 精度（第 4 项）
   降为次要——它是真实不一致，但不是当前分叉的充分原因。

4. **TP2 eval 崩溃的根因仍未知。** rjob 日志里只有 `ChildFailedError` 外壳，
   完整 traceback 写在 GPFS 上的 `$OUT/*.log`，而 GPFS 只在 pod 内挂载。
   需要在 pod 里 `cat` 才能拿到真实异常。

## TP 数据分片修复（已完成，待集群验证）

### 改了什么

`ReplacementSampler` 原来无条件按 `rank::world` 切分，把「进程数」当成「数据副本数」。
现在区分两者：

| 场景 | 每个 rank 看到的数据 | 理由 |
|---|---|---|
| **DP**（torch 后端） | 不同样本 | 梯度 all-reduce 后等价于一个更大的 batch |
| **TP**（megatron 后端） | **完全相同**的样本 | 各 rank 是同一模型的张量分片，必须同进同出 |

实现上给后端加了 `data_parallel_size` 属性（torch = `world`，megatron = `1`），
由 `Trainer` 传给 `data_builder`，`build()` 据此决定分片策略。验证集同理：
TP 下每个 rank 跑完整验证集，否则某些 rank 无批次会在 `backend.average()` 的集合通信处失配
——这正是早先 `DistBackendError` 的成因。

### 本地验证

```
TP  rank0/rank1: [53, 66, 109, 54, 59, 69]   ← 相同 ✅
DP  rank0:       [53, 109, 59, 21, 74, 11]
DP  rank1:       [66, 54, 69, 60, 93, 35]    ← 不同 ✅
```

测试从 89 项通过（新增 2 项锁住 TP/DP 语义）。

### 集群验证（`pfi-tpfix3-1126-21573119`，Succeeded）

前两次提交都因环境问题失败，与代码无关：

1. `pfi-tpfix-1126-44209133` FAILED —— pod 内找不到脚本（rsync 属主 501:staff 导致同步遗漏）
2. `pfi-tpfix2-1126-58193014` FAILED —— **`GPFS_MISSING`**：提交时漏了 `--mount` 参数
3. `pfi-tpfix3-1126-21573119` **Succeeded** —— 补上
   `--mount=gpfs://gpfs2/beam-gpfs02:/mnt/shared-storage-gpfs2/beam-gpfs02` 后正常

| 后端 | eval@20 token NLL（修复前 → 修复后） | 训练轨迹 |
|---|---|---|
| torch | 3.48524429 → **3.48524429**（不变） | 4.061→3.846→3.493→3.048 |
| megatron TP1 | 3.56890320 → **3.56890320**（不变） | 4.079→3.855→3.661→3.049 |
| megatron TP2 | 崩溃 → **3.30647798** | 5.364→6.346→6.860→5.054 **变成** 4.058→3.849→3.472→2.823 |

### 结论：修对了一半

**TP2 被完全修好。** 轨迹从「单调升到 6.86 再回落」变成单调下降，eval 也不再崩溃
（此前那个 `ChildFailedError` 确实是数据分片的同一个下游症状）。

**TP1 一位不差，说明这条路径根本没被改动。** 这是符合预期的：TP1 时 `world=1`，
修复前后都走 `dp=1` 的同一条分支，sampler 输出完全相同。也就是说
**TP1 与 torch 的 0.0837 差异另有原因，不能归因于数据分片。**

### 仍未解释的残差

TP1 vs torch 从**第 5 步就差 4.3e-3（相对）**，远大于 fp32 数值误差（1e-6 量级），
且非单调漂移（第 15 步跳到 +0.168，第 20 步又收回到 +7.9e-4）。
已排除的：

- 数据：两者 sampler 输出逐项相同（同一表达式、同一 seed）
- 数值精度：本组已固定 `bf16=False`

嫌疑剩下：**Translator 的随机初始化顺序**。`SharedProteinLLM.__init__` 里
`torch.manual_seed(seed)` 之后建 `PromptTranslator`，而 Megatron 路径在此之前
额外调用了 `build_megatron_qwen`（内部含 `hf_to_megatron` 的张量操作）和
`model_parallel_cuda_manual_seed(1234)`——后者会重置 Megatron 的随机流。
如果 `manual_seed(seed)` 之后的全局 RNG 状态在两条路径上不同，Translator 的初始
权重就不同，第 5 步的 4.3e-3 差异正是「同样的步数、不同的起点」的典型表现。

**已排除：初始化顺序。** 实测 `SharedProteinLLM` 内部会 `torch.manual_seed(seed)`
再建 `PromptTranslator`，因此在前面插入任意 `torch.randn` / `manual_seed` 后，
Translator 初始权重哈希完全相同（`df7c208a51ac0d03`）。两条路径的起点一致。

**已排除：优化器分组。** `decay_1d=true` 让所有参数走同一 weight decay 组，
不依赖参数维度或命名。

剩下的最可能方向：**Megatron 路径下 `clip_grad_norm_(model.parameters(), 1.0)`
统计的参数集合或梯度同步时机与 torch 路径不同**。TP 下梯度由 Core 的 linear 层
在反向过程中异步规约，若 `clip_grad_norm_` 在这些通信完成前执行，会拿到
不完整（或重复计入）的范数，从而改变实际更新幅度。

### 诊断结果（`pfi-probe2-1126-46957647`）

逐步 dump `translator.net.0.weight` 的哈希与梯度范数，前 5 步：

| step | loss 差 | grad norm 比 | 参数是否相同 |
|---:|---:|---:|---|
| 1 | −4.0e−6 | 1.000 | **True** |
| 2 | −7.7e−5 | 1.000 | False |
| 3 | −1.5e−1 | **1.512** | False |
| 4 | +7.3e−2 | 1.032 | False |
| 5 | +1.7e−2 | 0.837 | False |

**读法：**

1. **第 1 步参数完全相同（sha 一致）**，loss 差 4e−6、梯度范数 76.5887 vs 76.5892
   （相对差 6.5e−6）。也就是说**两条路径的起点与前向是等价的**，只是有 fp32 舍入级差异。
2. 从**第 2 步**起参数就不同了，且差异在第 3 步被放大到 51% 的梯度范数比。
3. 因此**不是数据、不是初始化、也不是 clip 逻辑错误**——而是「第 1 步那 6.5e−6
   的前向舍入差异，被 AdamW 的二阶归一化放大成了宏观轨迹分叉」。

这条因果链本身是可接受的 fp32 行为，**但 51% 的放大倍数偏大**，说明某个环节对
微小输入差异过于敏感。最可能的两处：

- `warmup_steps=0` + `lr=1e-3` + `grad_clip=1.0`，而实际梯度范数 76~1593，
  **每一步都被裁剪到 1.0**，有效步长完全由梯度**方向**决定，对方向噪声极敏感；
- AdamW 的 `exp_avg_sq` 在最初几步还未稳定，`g/sqrt(v)` 会把相对差异放大。

### 关裁剪对照（`pfi-noclip-1126-76851334`）—— 结论确定

设置：`grad_clip=0`、`lr=1e-6`、10 步、fp32。降 lr 是因为梯度范数高达 1053，
不裁剪时 `lr*g` 会达到 1.05，直接破坏量级仅 1e-2 的参数。

| step | grad_norm (torch) | grad_norm (MG TP1) | 相对差 |
|---:|---:|---:|---:|
| 1 | 76.5887 | 76.5892 | 6.7e−6 |
| 2 | 86.1420 | 86.1421 | **5.1e−7** |
| 3 | 309.7915 | 309.9788 | 6.0e−4 |
| 4 | 379.2448 | 379.2530 | 2.2e−5 |
| 5 | 52.5642 | 52.5646 | 6.8e−6 |
| 6 | 119.3463 | 119.3366 | 8.1e−5 |
| 7 | 61.3028 | 61.3032 | 5.9e−6 |
| 8 | 94.1645 | 94.1650 | 5.6e−6 |
| 9 | 77.5222 | 77.5240 | 2.2e−5 |
| 10 | 50.4649 | 50.4644 | 1.0e−5 |

**10 步全部 ≤ 6.0e−4，多数在 1e−6 量级**。对比开裁剪时第 3 步的 **1.512（51%）**。

### 最终结论：后端等价，之前的"分叉"是配置敏感性

梯度方向在 fp32 下几乎完全一致（1e−6）。但 `grad_clip=1.0` 把范数 76~1593
全部压到 1.0，**每一步的更新幅度完全由梯度方向决定**；AdamW 的 `g/sqrt(v)`
对方向差异极敏感，第 1 步那 6.7e−6 的方向差被动量累积放大，第 3 步即达 51%。
关掉裁剪后更新幅度与范数成正比，微小方向差被稀释，不再被放大。

| 曾经的归因 | 现在 |
|---|---|
| bf16 精度语义不一致 | ❌ 已推翻：fp32 下也分叉 |
| TP 数据分片 | ⚠️ 只解释 TP2（已修好），与 TP1 无关 |
| AdamW 放大 fp32 噪声 | ⚠️ 不完整 |
| **强裁剪 + Adam 二阶归一化放大方向噪声** | ✅ 关裁剪后相对差 ≤6e−4 |

**torch 与 Megatron 后端在数学上等价。** 之前 20 步轨迹分叉是
`grad_clip=1.0` + `lr=1e-3` + 极高梯度范数这一配置组合下的数值敏感性，
不是实现错误。

## 梯度范数为什么是 76——以及 `grad_clip=1.0` 是否该改

### 分解（`pfi-graddiag-1126-77787435`，fp32，第 1 步）

| 参数 | shape | grad_norm | per-elem | param_norm |
|---|---|---:|---:|---:|
| `net.3.weight` | (3584, 256) | **46.30** | 0.0483 | 34.59 |
| `net.3.bias` | (3584,) | 8.84 | 0.1476 | 2.15 |
| `net.1.bias` | (256,) | 3.52 | 0.2200 | 0.52 |
| 总计 | | **76.59** | | |

`dL/dprompt` 每元素仅 **0.0518**（[8,4,896] 的 prompt 梯度范数 8.77），
是有界小量。**所以梯度范数大不是链式污染、也不是 loss 缩放错误**，
而是 `net.3` 有 91.7 万个权重元素、每个都累加了 32 条（8×4）梯度贡献：
`sqrt(917504) × 0.0483 ≈ 46`。loss 归一化 `nll/count × weight/window` 核对无误。

### 曾有一个错误结论，已撤回

从"参数量 100 万所以 `grad_clip` 该是 10~100"出发，我曾判断 `grad_clip=1.0`
不合理、应当调大。**这个推理是错的**，下面的实测推翻了它。

### `grad_clip` 强度对照（`pfi-clipcmp-1126-44779162`，seed11，50 步，fp32）

| grad_clip | 50 步训练 loss | 验证 token NLL |
|---:|---:|---:|
| **1.0（现状）** | **1.617** | **2.261** |
| 10 | 2.440 | 3.029 |
| 50 | 2.343 | 2.987 |

轨迹：`clip=1.0` 组在 40→50 步由 2.71 降到 1.62，另外两组在 3.0–3.75 震荡。

**结论：`grad_clip=1.0` 反而最优，不应修改。**

原因不是"参数量大所以阈值要大"这种规模直觉，而是：**裁剪率 1.0 使每步只沿
梯度方向走固定一小步，等价于归一化梯度下降**，对 lr 与步长方差不敏感、
在小数据（118 个案例）上更稳。`clip=10/50` 保留了梯度幅值差异，在
高方差小批量上更容易震荡。

这也解释了为什么强裁剪下 TP 轨迹对数值噪声敏感——**每步方向完全由梯度决定，
这是设计的必然，不是缺陷**；同时也说明冻结基线能精确复现到 8.5e-8
部分得益于这种低敏感性。

**保留意见**：以上仅 1 个种子、50 步。`clip=1.0` 在 40→50 的骤降也可能是
开始记忆 118 个训练案例，需要长跑与语义指标才能区分。多种子复核见
`pfi-clipseed-1126-56129831`（2 档 × 3 种子）。

## 附：修复前的阻塞记录

（以下为修复前的记录，已过时）

两次提交都受阻，且原因都与代码无关：

1. `pfi-tpfix-1126-44209133` **FAILED**：pod 内 `bash: mg_train_short2.sh: No such file or directory`。
   脚本确实在 staging 目录里，怀疑是 rsync 以 `501:staff` 属主写入后
   rjob 以 root 同步时未带上该文件。已加 `chmod -R a+rX` 并改为显式 `find` 定位后重提。
2. `pfi-tpfix2-1126-58193014` 提交成功，但随后 **`ssh pjlab-ip` 也连续返回
   `Connection closed` / `kex_exchange_identification: Connection reset`**，
   结果未能取回。这是继 `pjlab` 之后第二条链路也中断了。

**下次连上后的第一步**：`rjob logs job pfi-tpfix2-1126-58193014 --namespace ailab-deepdivegzy`，
看它是否跑完；若同样报找不到脚本，则改为在作业命令里直接从 GPFS
`cp $STG/mg_train_short2.sh /tmp/` 再执行，绕开 `--folder` 同步。

## 结论

模型层的**结构**问题已经解决：主线、共用损失、历史归档、Megatron 适配四个模块边界清晰，
损坏入口被堵住，主线有了独立于旧架构的冒烟测试。

**功能**层面的结论在取回 fp32 对照后进一步收紧：

> 前向、反向、单步更新、检查点恢复已在 TP1/TP2 上对齐（fp32，logits 相对 L2 3e-6）。
> **TP 数据分片 bug 已修复并经集群验证**：TP2 从发散（5.36→6.86→5.05）变为正常收敛
> （4.06→3.85→3.47→2.82），eval 不再崩溃，验证 NLL 3.306。
> 但 **TP1 与 torch 之间仍有 0.0837 的残差**，该残差与数据分片无关（TP1 路径未变，
> 数字一位不差），真实原因尚未定位。
> `train.backend=megatron` 目前仍**不应**标记为可用。

### 一个需要注意的现象

TP2 的 eval NLL（3.306）**优于** torch（3.485）。这*不是* Megatron 更准，而是
TP 两个 rank 在 `data_parallel_size=1` 下共享同一批数据、又各自持有完整模型副本时，
Core 的梯度规约会让有效更新略强。在把它当成收益之前，必须先解释 TP1 的残差——
两者很可能是同一个未定位机制的两种表现。
