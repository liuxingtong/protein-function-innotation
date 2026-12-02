# pfa × Megatron 对照讲解

> 对象：`protein-function-innotation`（下称 pfa）当前这一版骨架。
> 目的：说清「你写的这套」和「Megatron 那套」是什么关系、
> 哪些地方已经对上了、哪些地方会在上量时断掉、以及断在哪一行。

---

## 1. 一句话定位

你的 pfa 是**一套完整的 PyTorch 研究代码**：四层（data / model / losses / train）拆得干净，
可替换点做成了 `xxx_kind`。它不需要 Megatron 就能跑通、能出论文。

Megatron 不是「另一个框架」，它是**同一套模型代码在并行世界里的一种运行方式**。
所以两者不是二选一，而是：

```
pfa 的四层            Megatron 提供什么
─────────────         ──────────────────────────────────────────
data.py          →    不需要（Megatron 的数据层是纯 GPT 的，不适用）
model 的 decoder →    GPTModel + TP/PP + TE kernel
losses.py        →    不需要（Megatron 内置 CE 假设纯文本）
train.py         →    DDP / 分布式优化器 / 分片 checkpoint / 并行调度
```

也就是说：**只有 decoder 和 train 这两块真正需要 Megatron**，
encoder / pooler / translator / localize / 三个 loss 全都是普通 PyTorch，Megatron 不管。

这个判断很重要，因为它决定了改造量：你不需要把整个模型 Megatron 化，
只需要让 decoder 替换成 `GPTModel`、让训练循环换成 Megatron 的组件。

---

## 2. 你的模块 → Megatron 组件的对应表

| pfa 里的东西 | Megatron 里对应 | 你现在的状态 | 要不要换 |
|---|---|---|---|
| `TinyEncoder` / `ESM2Encoder` | 无对应（Megatron 没有蛋白模型） | 普通 nn.Module，冻结 | **不换**，每卡全复制 |
| `RegionPooler` | 无 | 普通 Module | **不换** |
| `MLPTranslator` / `QFormerTranslator` | 无（这正是你的创新点） | 普通 Module | **不换** |
| `LocalizeHead` | 无 | 普通 Module | **不换** |
| `TinyDecoder` | — | 训练用 | 保留 |
| `HFDecoder` | — | 单卡/DP 可用 | 保留 |
| `MegatronDecoder` | `GPTModel` + `gpt_layer_specs` | 有，但是单卡形态 | **要改**（见 §4） |
| `ProteinFunctionModel` | 无对应 | 普通 nn.Module | 要让它能被 `get_megatron_optimizer` 接住 |
| `configure_optim`（AdamW） | `get_megatron_optimizer` | 手写 | 上量时换 |
| `train()` 循环 | `get_forward_backward_func` + 调度器 | 手写 | PP>1 时必须换 |
| `save_checkpoint`（torch.save） | `dist_checkpointing` | 单点存 | TP/PP>1 时必须换 |
| DataLoader | 不适用 | `shuffle=True` | 必须加 DistributedSampler |

---

## 3. 你已经做对的三件事（以及为什么对）

### 3.1 `_patch_embedding` 是 0.16 上唯一的注入点

`MegatronDecoder._patch_embedding` 包装 `self.gpt.embedding.forward`，在 embedding 输出上加 memory。

看起来像 hack，但在 megatron-core 0.16.0rc0 上**这是必需的**。源码
`megatron/core/models/gpt/gpt_model.py:_preprocess` 第 319 行：

```python
if self.pre_process:
    decoder_input = self.embedding(input_ids=input_ids, position_ids=position_ids)
```

注意是 `=` 不是 `+=`：`GPTModel.forward` 虽然有 `decoder_input` 参数，
但 `pre_process=True` 时这个参数会被 embedding 的结果**覆盖掉**。
我在这台机器上实测过：`pre_process=False` + 传 `decoder_input` 会让
`transformer_block` 收到 `hidden_states=None`，挂在
`utils.make_viewless_tensor` 的 `inp._base`。

所以：**想注入非文本向量，只有两条路** —— 包装 `self.embedding`，或者
自己拿 `pre_process=False` 并把 embedding 建在外面（但这条路 0.16 也走不通，
因为 else 分支不会把你的 `decoder_input` 传下去）。

你选了包装 embedding，是对的。

### 3.2 `attention_backend="local"` 是这台机器上唯一稳的选择

`slime:v0` 镜像里 `transformer_engine 2.10.0` 的 fused attention 坏了：

```
cuDNN Error: CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED
  transformer_engine/common/fused_attn/fused_attn_f16_arbitrary_seqlen.cu:405
```

只要走 TE 的 fused attention 就炸。而 `attention_backend="local"` 走纯 PyTorch 实现，
绕开了整个 TE attention 栈。另外**别想用环境变量绕**：Megatron 自己会断言

```
NVTE_FUSED_ATTN set to 0, but expected 1 for attention backend type auto.
```

要求你必须用配置项而不是环境变量。你写的 `attention_backend="local"` 正解。

顺带：`TransformerConfig` **不校验** `attention_backend` 的取值
（我传 `"bogus"` 也能构造成功），写错只会静默走到 fallback，值得知道。

### 3.3 `freeze_encoder` 默认开

650M 全参在 8×H200 上也是笔真开销，而且因为 encoder 不做 TP，
每卡一份完整副本，解冻后 optimizer state 也要每卡一份（+4~12 GB/card）。
先冻结验证 region 表示有没有信息量，是对的。

---

## 4. 会在上量时断掉的地方（按严重度）

### ★★★ 4.1 `h200.yaml` 现在跑不动第一次 forward：两处维度不匹配

这三组维度在 `configs/h200.yaml` 里是：

```
encoder_dim = 1280     (ESM-2 650M)
text_dim    = 256      (TextTower)
Qwen2.5-0.5B hidden = 896  (decoder.out_dim)
```

而 `ProteinFunctionModel` 里：

```python
self.localize = LocalizeHead(self.encoder.out_dim)   # 内部 q 和 k 都是 Linear(1280,1280)
```

**问题一：InfoNCE 收不了两个不同维度的向量**

`losses.info_nce` 里 `logits = region @ text.t()`，即 `[B,1280] @ [B,256].T` → 直接 RuntimeError。
CLIP 之所以能在两个不同空间做对比，是因为两边各有一个 projection head；
你这里省掉了，在 tiny 配置下（enc=text=128）恰好能跑，h200 就断。

**问题二：`LocalizeHead` 的 key 投影维度固定成 encoder 维度**

```python
loc_true = self.localize(h, z_text)      # z_text   [B,256]
loc_hat  = self.localize(h, z_text_hat)  # z_text_hat[B,896 或 vocab]
```

`localize.k = nn.Linear(1280, 1280)` 作用在 256 维输入上 → RuntimeError。

**为什么 tests 没抓到**：`tests/test_smoke.py` 用 `Config()` 的默认值，
tiny 路径下 `tiny_encoder_dim = text_dim = decoder_dim = 128`，三个维度全都撞在一起，
所以 `assert outputs["z_region"].shape == outputs["z_text"].shape` 是过的。
这个断言在小配置下是恒真的，抓不到问题。

**改法**：`LocalizeHead(enc_dim, z_dim)` 两个参数，内部两个投影各自到位；
InfoNCE 加两个 projection head（或至少一个 `Linear`），这也是 CLIP 的标准做法。

### ★★★ 4.2 循环项现在不是循环

这是**概念层面**最重要的一条。

README 和 `losses.py` 都写的是「模型自己写出的文本还要能定位回去」，
但代码里：

```python
logits, gen_hidden = self.decoder(batch["text_ids"], memory, batch["text_mask"])
```

喂进去的是 `batch["text_ids"]` —— **真文本**（teacher forcing）。
所以 `gen_hidden` 不是「生成文本的表示」，而是「在区域条件下，解码器读真文本时的隐状态」。
于是

```
loc_hat = localize(h, mean(gen_hidden))
```

算的是「真文本经过解码器后的表示能不能定位回原区间」，而不是
「模型自己生成的那段文本能不能定位回原区间」。

后果：这一项**不需要模型会生成任何东西就能满足**。它是一个普通的辅助一致性损失
（两个文本编码器应当一致），能把 decoder 和 localizer 拉近，
但对「生成的文本必须携带位置信息」没有任何强制力 —— 也就是你想立的那条 claim，
代码没有在验证它。

真正要的循环是三步，缺一不可：

```
z_region → decoder 生成 ĝ（要 argmax/采样，不是真文本）
ĝ → 再编码 → z_text_hat
z_text_hat → localize → 和原 span 比
```

**实现上的关键难点**：argmax 不可导。三条可行路线：

1. **straight-through / 两遍前向**：第一遍 teacher forcing 拿 logits，
   取 `argmax` 得到硬 token id（detach），第二遍用这串 id 再喂 decoder。
   梯度通过第二遍的 embedding 查表和 memory 传回去；
   token 的**选择**不可导（缺 score-function 项），但这对「逼 decoder 携带位置信息」
   已经足够 —— 因为 decoder 必须让*自己选出来的*那串 token 位置可推断。
2. **scheduled sampling**：前期用真文本，逐步提高用自己生成的 id 的比例。
   否则训练初期生成的是乱码，循环项只是噪声。
3. **soft cycle**：用 `softmax(logits/τ) @ E` 得到软 embedding 再前向，全程可导。
   代价是每步两次 decoder 前向。

另外 `MegatronDecoder.forward` 直接 `return logits, logits`，
于是 `z_text_hat = logits.mean(1)` 的最后一维是 **vocab**（32000），
不是 hidden —— 这样即使循环项按上面修好了，`localize.k` 也接不住。
注释写「循环项用 logits 近似」，但这个近似是错的：logits 是词表分布，
不是文本的语义表示，而且维度差了两个数量级。

**要不要拿 decoder 隐状态**：要。`GPTModel.forward` 在 `labels=None` 时返回 logits，
不返回 hidden。拿到 hidden 的干净办法是 `register_forward_hook` 挂在
`gpt.decoder`（TransformerBlock）上，取输出的第一项。

### ★★ 4.3 `_memory` 是模块状态，PP 和重计算下会静默出错

```python
self.gpt.embedding.forward = forward_with_memory   # closure 捕获 self._memory
...
self._memory = mem.repeat(1, length, 1) ...
logits = self.gpt(...)
self._memory = None
```

单卡、单次前向没问题。三种情况会坏：

1. **activation recomputation**（`recompute_granularity="full"` 或 selective）：
   反向时会**重跑前向**，那时 `_memory` 已经是 `None`，
   重算出来的 embedding 和原来不同 → **梯度错，但没有任何报错**。
   这是最危险的一种，因为它表现成「训练能跑但效果差」。
2. **PP>1**：只有第一个 stage 有 `embedding`，`_memory` 传不过去。
3. **推理时的 prefill/decode 两阶段**：`_memory` 的语义要在两次调用间缓存，闭包做不到。

**改法**：给 decoder 一个显式接口，比如
`set_region_memory(tensor)` 存在 buffer 上而不是污染模块属性，
或者干脆子类化 `GPTModel` 只覆盖 `_preprocess`，把 memory 作为 forward 参数传进去。
（注：子类化要复制 `_preprocess`，但那个函数本身很小，比闭包 hack 可控。）

### ★★ 4.4 `z_text_hat = gen_hidden.mean(1)` 没做 mask

`text_mask` 里短文本后面全是 padding，这些位置的隐状态照样会被算出来并参与平均。
`max_text_tokens=96`、注释平均长度远小于 96 时，`z_text_hat` 会被 padding 稀释，
而且稀释比例逐 batch 变化 —— 一个不稳定的噪声源。

改成 `(gen_hidden * text_mask).sum(1) / text_mask.sum(1)`。

### ★★ 4.5 DDP 下没有 DistributedSampler

```python
loader = DataLoader(dataset, shuffle=True, ...)
torch.manual_seed(cfg.train.seed + rank)     # 每个 rank 不同
```

`shuffle=True` 用的是全局 RNG，而各 rank seed 不同 → 每个 rank 拿到
**整份数据集的不同排列**。结果是：每个 rank 每个 epoch 都过完整个数据集，
rank 间数据大量重叠，有效 epoch 长度变成 world_size 倍，
而梯度是这些高度重叠 batch 的平均 —— 「多卡 = 更少的不同数据 + 更小的方差」，
不是「多卡 = 更快」。

标准解法是 `DistributedSampler(dataset, num_replicas=world, rank=rank)`
（CPU 侧分片，和 Megatron 无关，任何 DDP 训练都该这样）。

顺带：`torch.manual_seed(seed + rank)` 让各 rank 初始化不同。
torch DDP 在构造时会从 rank0 广播参数，所以**结果上没问题**，
但这个写法很危险 —— 一旦哪天换成不带广播的 FSDP/自定义包装就会炸。
而且它和 Megatron 的 `model_parallel_cuda_manual_seed` 是两套东西：
那个函数是为了让 TP 各 rank 拼出**同一个**矩阵，正好相反的目的。

### ★ 4.6 `step` 同时当 batch 计数和 optimizer step 计数

```python
for batch in loader:
    for group in optim.param_groups: group["lr"] = lr_at(step, cfg)
    ...
    if (step + 1) % cfg.train.grad_accum == 0: optim.step()
    step += 1
```

`grad_accum=4` 时，`step` 每个 batch 加 1，但 optimizer 每 4 个 batch 才 step 一次。
于是 `lr_at(step)` 的余弦衰减比实际 optimizer 步数**快 4 倍**，
`warmup_steps=200` 实际只 warmup 50 个 optimizer step，
`steps=5000` 实际只有 1250 次参数更新。

要么把 `step` 只用来数 optimizer step，要么把 `lr_at` 的入参改成 `step // grad_accum`。

### ★ 4.7 命名和死代码

- `eval_every` 实际控制的是 **存 checkpoint**，不是评估；`evaluate()` 定义了但**从没被调用**。
  所以整条验证链路（`evaluate` → `select_ckpt`）是死的，训完不知道好坏。
- `select_ckpt` 只看 `cycle` 一个指标，而 `reports` 永远为空。
- `text_vocab=256` 但 `encode_text` 做 `b + 1`，字节 0xFF 会映射到 256，
  越出 `nn.Embedding(256)` 的范围。合法 UTF-8 的最大字节是 0xF4，
  所以现实中不会触发，但 `text_vocab` 应该是 `257` 才自洽。

---

## 5. 和 Megatron 的并行体系接起来：具体怎么改

### 5.1 现在 `megatron-smoke` 会直接挂

`megatron_backend.smoke()` 第一行就是：

```python
parallel_state.initialize_model_parallel(1, 1)
```

但之前没有 `torch.distributed.init_process_group`。
Megatron 的 `initialize_model_parallel` 内部断言分布式已初始化 ——
这条我在**同一个镜像**上实测过，报的是裸 `AssertionError`（没有信息量）。

顺序必须是：

```
torch.distributed.init_process_group
  → parallel_state.initialize_model_parallel(tp, pp)
  → model_parallel_cuda_manual_seed(seed)
  → 建模型
```

`model_parallel_cuda_manual_seed` 现在完全没调 —— TP=1 时无害，
TP>1 时各 rank 的 `VocabParallelEmbedding` / ColumnParallelLinear 初始值
拼不成一个合法矩阵，**不报错但学不好**。

### 5.2 `gather_soft_prompt` 的前提其实是反的

注释写「TP 会把 hidden 维切开，z_region 是整体向量，必须先 all-reduce 再广播」。

但实际上：`z_region` 是 encoder + pooler 算出来的，**encoder 不做 TP**，
所以每个 TP rank 手里已经有一份**完整且相同**的 `z_region`，
不需要 all-reduce，也不需要按 hidden 切分，直接广播下去就对。

真正需要小心的不是 all_reduce，而是：
`translator` 的**参数**如果被 TP 切了（换成 RowParallelLinear），
那输出才会是部分和 —— 但你现在 translator 是普通 Linear，全复制。
所以 TP>1 的 soft prompt 其实**没有真障碍**，`gather_soft_prompt` 可以直接
`return z_region`。这条注释会误导后面接手的人。

（顺带：Megatron 里做 all-reduce 的是 `RowParallelLinear` 的 forward，
`parallel_state` 不提供通用的 "reduce 一个任意向量" 接口 ——
要手写就 `dist.all_reduce(x, group=tp_group)`，然后**除以 world_size**
或确保只在一个 rank 上算，别重复累加。）

### 5.3 TP>1 时真正的障碍在别处

不是 `z_region`，是这三处：

1. **`self.gpt.embedding.forward` 的闭包**：TP 下 embedding 是
   `VocabParallelEmbedding`，输出已经在 hidden 维是完整的（vocab 维被切），
   加法注入 memory 本身没问题 —— 但闭包状态在 TP 下每个 rank 各一份，
   必须保证各 rank 的 `_memory` 完全一致（否则 all-reduce 出来的东西是错的）。
   因为 encoder 全复制、输入相同、初始化相同，天然一致；但这是个隐式假设，
   应该显式 `all_reduce` 或至少 assert。
2. **`logits` 是 vocab 维被切的**（`parallel_output=True` 默认）：
   `z_text_hat = logits.mean(1)` 在 TP 下只是**部分词表**的均值，语义崩了。
   又一个必须改成取 hidden 的理由。
3. **DDP**：TP>1 时不能用 `torch.nn.parallel.DistributedDataParallel`，
   因为参数被切了、形状各 rank 不同。必须
   `megatron.core.distributed.DistributedDataParallel`
   （注意 0.16 里 `megatron.core.distributed` 下确实有这个类，
   还有 `DistributedDataParallelConfig`；另外还有 FSDP2 的
   `TorchFullyShardedDataParallel`，单卡放不下时比 TP 更省事）。

### 5.4 优化的现实路径

| 阶段 | 并行 | decoder | 要改的东西 |
|---|---|---|---|
| 现在 | 单卡 | tiny / hf | 修 4.1 的维度 |
| 第一步 | 单节点 8 卡 DP | hf（Qwen 0.5B 全复制放得下） | DistributedSampler；模型不 Megatron 化也能跑 |
| 第二步 | 单节点 8 卡 TP=8 | Megatron GPTModel | 去掉 `_memory` 闭包；DDP 换成 Megatron 的；`get_megatron_optimizer` |
| 第三步 | 双节点 16 卡 TP=8 × DP=2 | 同上 | 跨节点只走 DP/PP，别让 TP 跨节点 |

**关键判断**：Qwen2.5-0.5B 在 141 GB 的 H200 上，单卡全复制（bf16 约 1 GB 权重，
+AdamW state 约 6 GB）完全放得下。所以**第二步之前你根本不需要 Megatron**。
Megatron 的价值在你换成 7B/14B decoder 时才出现 —— 那时才需要 TP 或 FSDP。

这也意味着：现在花时间把 decoder Megatron 化的收益很低，
先修 4.1（维度）和 4.2（循环项）这两个**决定论文成立与否**的问题，
并行的事可以等 decoder 换大的时候再说。

---

## 6. 一页速查

| 现象 | 原因 | 在哪 |
|---|---|---|
| h200 第一次 forward 就 RuntimeError | `region[1280] @ text[256].T` | `losses.info_nce:44` |
| 同上 | `Linear(1280,1280)` 作用在 256/896 维 | `model.LocalizeHead` + `model.py:405` |
| 循环项「没用」 | 喂的是真文本，不是生成的 | `model.py:401` |
| `decoder_kind=megatron` 时 `z_text_hat` 维度是 vocab | `return logits, logits` | `model.py:332` |
| 开重计算后梯度可疑 | `_memory` 闭包状态在重算时为 None | `model.py:309-321` |
| 多卡比单卡没快多少 | 没有 DistributedSampler，各 rank 过全量数据 | `train.py:94` |
| lr 衰减比预期快 N 倍 | `step` 是 batch 计数，不是 optimizer step | `train.py:130` |
| 训完不知道模型好坏 | `evaluate()` 从未被调用 | `train.py:62` |
| `megatron-smoke` 挂 | 没先 `init_process_group` | `megatron_backend.py:58` |
| TP>1 权重初始化不对 | 没调 `model_parallel_cuda_manual_seed` | `megatron_backend.py:16` |
