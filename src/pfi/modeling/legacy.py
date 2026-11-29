"""历史架构归档：小模型基线、早期定位对照。

⚠️ 本模块**不是**当前主线。保留原因有三条，删之前先看这里：
  1. tests/test_smoke.py、test_grounding.py、test_loss_defaults.py 直接测这些类。
  2. Trainer 在 model=None 且 recipe=pfi 时默认构造 ProteinFunctionModel；
     configs/tiny.yaml 与 configs/infra-tiny.yaml 走这条（无 GPU 冒烟路径）。
  3. experiments.py 用 GroundingLocator 跑蛋白-only 定位对照。

MegatronDecoder 已失效：monkey-patch embedding、多提示时不注入、返回值
(logits, logits) 语义错误。build_decoder 已显式拒绝 decoder_kind='megatron'，
真正的 Megatron 路径见 modeling/megatron.py；该类仅为导入兼容保留。

计划：为 SharedProteinLLM 补 CPU 冒烟测试后，本模块连同 pfi 配方可整体下线。
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..config import ModelConfig
from .losses import compute_loss, span_bce  # noqa: F401  兼容旧导入路径

PAD_ID = 0


class TinyEncoder(nn.Module):
    """用一个小模型把氨基酸编号变成特征，不下载现成权重，适合先检查程序。"""

    shift = 0  # 残基下标偏移，tiny 没有 cls token

    def __init__(self, vocab: int, dim: int, layers: int, heads: int, max_len: int):
        """准备编号表、位置表和若干处理层；这里只建模型，还不处理样本。"""
        # 先执行 nn.Module 的初始化，PyTorch 才能正确记录后面添加的参数。
        super().__init__()
        # Embedding 是可学习的查找表：输入一个整数编号，查出 dim 个数字。
        self.embed = nn.Embedding(vocab, dim, padding_idx=PAD_ID)
        # 单独给位置 0、1、2……也准备特征，告诉模型字母出现的先后顺序。
        self.pos = nn.Embedding(max_len, dim)
        # batch_first=True：输入按“样本、位置、特征”排列。
        # heads 控制注意力分组数；dim*4 是层内部较宽的中间特征。
        layer = nn.TransformerEncoderLayer(
            dim, heads, dim * 4, batch_first=True, norm_first=True, dropout=0.0
        )
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out_dim = dim

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """输入编号表 [B,L]，返回逐位置特征 [B,L,D]；mask 中 True 表示真内容。"""
        # arange 生成位置编号；unsqueeze(0) 增加样本这一维，让同一套位置能给整批使用。
        pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        # 字母特征和位置特征相加，模型既知道“是什么”，也知道“在哪里”。
        h = self.embed(ids) + self.pos(pos)
        # 这个 PyTorch 接口用 True 表示忽略，所以用 ~ 把我们的有效位置标记反过来。
        return self.body(h, src_key_padding_mask=~mask)


class ESM2Encoder(nn.Module):
    """借用已经训练好的 ESM-2，给蛋白质的每个氨基酸计算一串特征。

    注意：ESM-2 会在序列前后加 <cls>/<eos>，这里把首尾切掉再返回，
    所以输出长度和原始序列一致，span 下标不需要偏移。
    """

    shift = 0

    def __init__(self, name: str, freeze: bool = True):
        """按名字读取模型和编号器，建立本项目编号到 ESM 编号的对应表。"""
        super().__init__()
        from transformers import AutoModel, AutoTokenizer  # 延迟导入

        # from_pretrained 读取现成权重或编号规则，本地没有时可能需要下载。
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name, torch_dtype=torch.bfloat16)
        self.out_dim = self.model.config.hidden_size
        self.cls_id = self.tokenizer.cls_token_id
        self.eos_id = self.tokenizer.eos_token_id
        # 我们的氨基酸 id(1..20) → ESM 词表 id
        from ..data import AA_VOCAB

        esm_ids = self.tokenizer.convert_tokens_to_ids(list(AA_VOCAB))
        # 本项目的 A 编号可能和 ESM 的 A 编号不同，因此不能直接把原编号送进去。
        lut = torch.zeros(22, dtype=torch.long)
        for i, eid in enumerate(esm_ids):
            lut[i + 1] = eid
        lut[21] = self.tokenizer.unk_token_id
        # buffer 会随模型一起搬到 GPU、一起保存，但不会当成可训练参数更新。
        self.register_buffer("aa_lut", lut)
        if freeze:
            # 禁止更新 ESM 参数；这不会自动关闭训练模式下的随机 dropout。
            self.model.requires_grad_(False)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """转换氨基酸编号，加入 ESM 要求的首尾标记，再返回原始位置的特征。"""
        # 用 ids 中的每个编号去查 aa_lut，得到 ESM 认识的编号。
        esm_ids = self.aa_lut[ids]
        batch, length = esm_ids.shape
        cls = torch.full((batch, 1), self.cls_id, dtype=torch.long, device=ids.device)
        eos = torch.full((batch, 1), self.eos_id, dtype=torch.long, device=ids.device)
        # cat(..., dim=1) 沿位置方向拼接：开头标记 + 氨基酸 + 结束标记。
        esm_ids = torch.cat([cls, esm_ids, eos], dim=1)
        esm_mask = torch.cat(
            [torch.ones_like(cls), mask.long(), torch.ones_like(eos)], dim=1
        )
        out = self.model(input_ids=esm_ids, attention_mask=esm_mask)
        # 去掉额外标记，只取原序列位置，让第 i 个特征仍对应第 i 个氨基酸。
        return out.last_hidden_state[:, 1 : 1 + length]


# --------------------------------------------------------------------------- #
# 2. 文本塔
# --------------------------------------------------------------------------- #
class TextTower(nn.Module):
    """单独读取功能文字，汇总成一串数字，供区域匹配和定位使用。"""

    def __init__(self, vocab: int, dim: int, layers: int, heads: int, max_len: int):
        """准备文字编号表、位置表、处理层；这不是加载预训练语言模型。"""
        super().__init__()
        self.embed = nn.Embedding(vocab, dim, padding_idx=PAD_ID)
        self.pos = nn.Embedding(max_len, dim)
        layer = nn.TransformerEncoderLayer(
            dim, heads, dim * 4, batch_first=True, norm_first=True, dropout=0.0
        )
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.out_dim = dim

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """先算每个文字位置的特征，再只对真实文字位置求平均，得到 [B,D]。"""
        pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        h = self.body(self.embed(ids) + self.pos(pos), src_key_padding_mask=~mask)
        # mask 原来是 [B,T]；加一维变成 [B,T,1]，才能同时乘每个位置的所有特征。
        w = mask.unsqueeze(-1).to(h.dtype)
        # 先让补齐位置乘 0，再把有效位置相加、除以数量；至少除以 1，避免除零。
        pooled = (h * w).sum(1) / w.sum(1).clamp(min=1.0)
        return self.norm(pooled)


# --------------------------------------------------------------------------- #
# 3. Region Pooler
# --------------------------------------------------------------------------- #
class RegionPooler(nn.Module):
    """把指定连续区间内的氨基酸特征，汇总成该区域的一串数字。

    attention 版本：只对区间内的残基做 softmax 加权，
    区间为空时退化为整条序列（防止极端样本炸掉）。
    """

    def __init__(self, dim: int, kind: str = "attention"):
        """attention 会学习每个位置该占多大比重；mean 则直接取平均。"""
        super().__init__()
        self.kind = kind
        # Linear(dim,1) 把每个位置的 dim 个数字转换为一个重要程度分数。
        # “A if 条件 else B”表示条件满足时选 A，否则选 B。
        self.score = nn.Linear(dim, 1) if kind == "attention" else None
        self.out_dim = dim

    def forward(
        self,
        h: torch.Tensor,          # [B, L, D]
        start: torch.Tensor,      # [B]
        end: torch.Tensor,        # [B]
        mask: torch.Tensor,       # [B, L] True=有效
        shift: int = 0,
        region_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """用 start/end 选中区域，只汇总这些位置，返回 [B,D]。

        [start,end) 包含左端、不包含右端；当前不能直接表示分散的位置集合。
        """
        length = h.shape[1]
        idx = torch.arange(length, device=h.device).unsqueeze(0)
        s = (start + shift).unsqueeze(1)
        e = (end + shift).unsqueeze(1)
        # & 表示三个要求同时满足：不小于起点、小于终点、而且是真氨基酸。
        span = (idx >= s) & (idx < e) & mask
        if region_mask is not None:
            # 新数据可以给出分散的残基集合，不再把最小和最大位置之间全选中。
            span = region_mask.bool() & mask
        # 兜底：空区间用整条序列
        empty = span.sum(1) == 0
        if empty.any():
            # 某条样本没有选中任何位置时，暂时改用整条序列，避免算出无效结果。
            span = torch.where(empty.unsqueeze(1), mask, span)

        if self.kind == "mean":
            w = span.unsqueeze(-1).to(h.dtype)
            return (h * w).sum(1) / w.sum(1).clamp(min=1.0)

        # squeeze(-1) 去掉大小为 1 的最后一维：[B,L,1] 变成 [B,L]。
        # 配置里虽然曾写 max，但这里没实现 max；非 attention/mean 设置不能直接用。
        scores = self.score(h).squeeze(-1)
        # 区域外分数设得非常小，softmax 后基本占不到比重。
        scores = scores.masked_fill(~span, torch.finfo(scores.dtype).min)
        # softmax 把每个位置的分数变成非负比重，总和为 1。
        weight = torch.softmax(scores, dim=-1)
        return (weight.unsqueeze(-1) * h).sum(1)


# --------------------------------------------------------------------------- #
# 4. Translator：编码器空间 → LLM 空间
# --------------------------------------------------------------------------- #
class MLPTranslator(nn.Module):
    """把蛋白质区域摘要转换成语言模型能接收的特征，输出仍然是数字。"""

    def __init__(self, in_dim: int, out_dim: int, layers: int = 2, dropout: float = 0.0):
        """建立若干数字转换层；in_dim/out_dim 是输入/输出特征的宽度。"""
        super().__init__()
        # LayerNorm 先调整一串数字的分布，避免某些数值大小差得过多。
        mods: list[nn.Module] = [nn.LayerNorm(in_dim)]
        dim = in_dim
        for _ in range(max(1, layers - 1)):
            # Linear 转换宽度；GELU 加入非线性变化；Dropout 训练时随机丢掉部分数值。
            mods += [nn.Linear(dim, out_dim), nn.GELU(), nn.Dropout(dropout)]
            dim = out_dim
        mods += [nn.Linear(dim, out_dim)]
        # *mods 把列表里的层逐个交进去；Sequential 会按列表顺序依次运行。
        self.net = nn.Sequential(*mods)
        self.out_dim = out_dim

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """输入区域摘要 [B,in_dim]，输出语言模型提示 [B,out_dim]。"""
        return self.net(z)


class QFormerTranslator(nn.Module):
    """用几个可学习的查询向量读取蛋白特征，输出几个提示向量。

    可以理解为用几个“问题”从输入特征里提取信息，供语言模型使用。
    主模型用 region_mask 限制读取范围，确保换区域也能改变输出。
    """

    def __init__(self, in_dim: int, out_dim: int, num_queries: int = 8, heads: int = 4):
        """准备查询向量和注意力层；这些查询向量也会在训练中被调整。"""
        super().__init__()
        # randn 从小随机数开始；nn.Parameter 告诉 PyTorch 这组数需要参加训练。
        self.queries = nn.Parameter(torch.randn(num_queries, in_dim) * 0.02)
        self.attn = nn.MultiheadAttention(in_dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, out_dim)
        self.num_queries = num_queries
        self.out_dim = out_dim

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """输入位置特征和有效位置标记，返回 [B,查询个数,out_dim]。"""
        # 同一套查询给每条样本使用；expand 的 -1 表示那一维保持原来的大小。
        q = self.queries.unsqueeze(0).expand(h.shape[0], -1, -1)
        # q 提出查询，h 提供可读取的信息；_ 表示第二个返回结果这里不使用。
        out, _ = self.attn(q, h, h, key_padding_mask=~mask)
        return self.proj(self.norm(out))


# --------------------------------------------------------------------------- #
# 5. 解码器
# --------------------------------------------------------------------------- #
class TinyDecoder(nn.Module):
    """小型文字模型：一边读前面的文字，一边参考 memory 中的蛋白质信息。"""

    def __init__(self, vocab: int, dim: int, layers: int, heads: int, max_len: int):
        """准备文字与位置表、若干文字处理层，以及给所有文字候选打分的层。"""
        super().__init__()
        self.embed = nn.Embedding(vocab, dim, padding_idx=PAD_ID)
        self.pos = nn.Embedding(max_len, dim)
        # ModuleList 会让 PyTorch 记录列表中的层；普通列表不会自动登记这些子层。
        self.layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                dim, heads, dim * 4, batch_first=True, norm_first=True, dropout=0.0
            )
            for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(dim)
        # 每个位置的 dim 个特征，转换为 vocab 个候选文字分数。
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        self.out_dim = dim

    def forward(
        self, input_ids: torch.Tensor, memory: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """返回两个结果：文字候选分数 [B,T,V]，以及文字内部特征 [B,T,D]。"""
        if memory.dim() == 2:
            memory = memory.unsqueeze(1)   # [B,1,D]，TransformerDecoder 要 3 维
        length = input_ids.shape[1]
        pos = torch.arange(length, device=input_ids.device).unsqueeze(0)
        x = self.embed(input_ids) + self.pos(pos)
        # 上三角位置表示“未来文字”，设为 True 来禁止偷看后面的正确答案。
        causal = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=input_ids.device), diagonal=1
        )
        for layer in self.layers:
            # x 是当前文字特征；memory 是可参考的蛋白质提示；mask 排除未来和补齐。
            x = layer(x, memory, tgt_mask=causal, tgt_key_padding_mask=~mask)
        x = self.norm(x)
        return self.lm_head(x), x


class HFDecoder(nn.Module):
    """加载现成语言模型，把蛋白质提示向量拼在文字特征前面。"""

    def __init__(self, name: str, lora: bool = False):
        """读取模型和文字编号器；可选用 LoRA，只训练少量新增参数。"""
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # tokenizer 是这套模型配套的文字编号器；当前 data.py 尚没有调用它。
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16)
        self.out_dim = self.model.config.hidden_size
        self.vocab_size = self.model.config.vocab_size
        if lora:
            # LoRA 给指定层加小型可训练分支，减少需要更新的参数。
            # 当前 build_decoder() 没传 lora=True，所以默认没有启用这条分支。
            from peft import LoraConfig, get_peft_model

            self.model = get_peft_model(
                self.model,
                LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], bias="none"),
            )

    def forward(
        self, input_ids: torch.Tensor, memory: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """将区域提示和文字一起送入模型，再去掉提示对应的输出位置。"""
        # 先按语言模型自己的编号表查文字特征；input_ids 必须与这套编号表一致。
        embeds = self.model.get_input_embeddings()(input_ids)
        if memory.dim() == 2:
            memory = memory.unsqueeze(1)
        # 对齐数字类型，沿位置方向拼成“蛋白提示 + 原文字”。
        inputs = torch.cat([memory.to(embeds.dtype), embeds], dim=1)
        prefix_mask = torch.ones(
            memory.shape[0], memory.shape[1], dtype=mask.dtype, device=mask.device
        )
        # 蛋白提示位置全有效；原文字的补齐位置仍被排除。
        attn = torch.cat([prefix_mask, mask.long()], dim=1)
        out = self.model(inputs_embeds=inputs, attention_mask=attn, output_hidden_states=True)
        # [-1] 取最后一层；切掉开头的提示位置，让输出长度重新对应原文字。
        hidden = out.hidden_states[-1][:, memory.shape[1] :]
        return out.logits[:, memory.shape[1] :], hidden


class MegatronDecoder(nn.Module):
    """用 Megatron 新建 GPT，再尝试把蛋白质提示加进文字特征。

    目前只支持 TP=1 / PP=1（单卡或纯 DP）。要上 TP/PP 需要换成
    Megatron 自己的 DDP + optimizer，见 megatron_backend.py 里的说明。
    """

    def __init__(self, hidden: int, layers: int, heads: int, max_len: int, vocab: int):
        """按给定大小建随机 GPT；这里没有读取或转换 Qwen 预训练权重。"""
        super().__init__()
        from megatron.core.models.gpt import GPTModel
        from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
        from megatron.core.transformer.transformer_config import TransformerConfig

        # bf16 是较省显存的数字格式；local 选择本地注意力/层实现。
        cfg = TransformerConfig(
            num_layers=layers,
            hidden_size=hidden,
            num_attention_heads=heads,
            num_query_groups=heads,
            ffn_hidden_size=hidden * 4,
            bf16=True,
            params_dtype=torch.bfloat16,
            gated_linear_unit=True,
            add_bias_linear=False,
            attention_backend="local",
            transformer_impl="local",
        )
        self.gpt = GPTModel(
            config=cfg,
            transformer_layer_spec=get_gpt_layer_local_spec(),
            vocab_size=vocab,
            max_sequence_length=max_len,
            position_embedding_type="rope",
        )
        self.out_dim = hidden
        # 临时存放本次计算的蛋白质提示；前面的下划线只是内部变量的命名习惯。
        self._memory: torch.Tensor | None = None
        self._patch_embedding()

    def _patch_embedding(self) -> None:
        """给原来的文字特征函数加一层包装：先正常计算，再加上蛋白质提示。"""
        # 先记住原函数，否则替换后再调用自己，会不断重复调用而停不下来。
        original = self.gpt.embedding.forward

        def forward_with_memory(*args, **kwargs):
            """接收原函数的全部参数，调用原函数后，按需添加当前提示。"""
            # *args 接收按位置传的参数，**kwargs 接收按名字传的参数，再原样交出去。
            out = original(*args, **kwargs)
            # is not None 确保有提示；numel() 确保其中确实有数字。
            if self._memory is not None and self._memory.numel():
                out = out + self._memory.to(out.dtype)
            return out

        # 用新函数替换原 forward。它仍能访问外层的 original 和 self。
        self.gpt.embedding.forward = forward_with_memory

    def forward(
        self, input_ids: torch.Tensor, memory: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """临时存入提示，调用 GPT，再清空提示；当前返回值接口还不正确。"""
        batch, length = input_ids.shape
        mem = memory if memory.dim() == 3 else memory.unsqueeze(1)
        # 一个提示就复制到每个文字位置；多个提示时当前直接不注入，功能尚未接好。
        # 这里得到 [B,T,D]，而 Megatron embedding 常输出 [T,B,D]，需另外核对。
        self._memory = mem.repeat(1, length, 1) if mem.shape[1] == 1 else None
        pos = torch.arange(length, device=input_ids.device).unsqueeze(0).expand(batch, -1)
        logits = self.gpt(input_ids=input_ids, position_ids=pos, attention_mask=mask)
        self._memory = None
        # 已知问题：第二项应返回内部特征，而这里仍返回文字候选分数。
        # 两者的最后一维含义不同，不能直接当作同一种特征来定位。
        return logits, logits


# --------------------------------------------------------------------------- #
# 6. 定位头
# --------------------------------------------------------------------------- #
class LocalizeHead(nn.Module):
    """比较功能文字和每个氨基酸的特征，给每个位置打一个匹配分数。"""

    def __init__(self, dim: int, query_dim: int | None = None, hidden_dim: int | None = None,
                 similarity: str = "dot"):
        """两侧可以有不同宽度，分别转换到 hidden_dim 后再比较。"""
        super().__init__()
        target_dim = hidden_dim if hidden_dim is not None else dim
        self.q = nn.Linear(dim, target_dim, bias=False)
        self.k = nn.Linear(query_dim if query_dim is not None else dim, target_dim, bias=False)
        self.scale = target_dim ** -0.5
        if similarity not in ("dot", "cosine"):
            raise ValueError(f"Unknown localization similarity: {similarity}")
        self.similarity = similarity

    def forward(self, h: torch.Tensor, z_text: torch.Tensor) -> torch.Tensor:
        """把两侧特征逐项相乘再相加，输出位置分数 [B,L]。

        unsqueeze(1) 让同一条文字特征可以与这条蛋白质的所有位置比较。
        sum(-1) 把一串特征汇总成一个分数；scale 控制分数大小。
        """
        q, k = self.q(h), self.k(z_text)
        if self.similarity == "cosine":
            # 只比较方向，防止靠放大特征数值把训练分数越推越大。
            # 固定乘 10，使概率能离开 0.5；这个倍数不是用验证集调出来的。
            q = nn.functional.normalize(q, dim=-1)
            k = nn.functional.normalize(k, dim=-1)
            return (q * k.unsqueeze(1)).sum(-1) * 10.0
        return (q * k.unsqueeze(1)).sum(-1) * self.scale


# --------------------------------------------------------------------------- #
# 7. 主模型
# --------------------------------------------------------------------------- #
def build_encoder(cfg: ModelConfig) -> nn.Module:
    """看设置选择 ESM-2 或 Tiny；名字写错就报错，而不是悄悄换一个模型。"""
    if cfg.encoder_kind == "esm2":
        return ESM2Encoder(cfg.encoder_name, cfg.freeze_encoder)
    if cfg.encoder_kind == "tiny":
        # 22 个 id：0 pad / 1-20 氨基酸 / 21 unk
        return TinyEncoder(22, cfg.tiny_encoder_dim, cfg.tiny_encoder_layers,
                           cfg.tiny_encoder_heads, 2048)
    raise ValueError(f"未知 encoder_kind: {cfg.encoder_kind}")


def build_decoder(cfg: ModelConfig) -> nn.Module:
    """选择文字模型；HF 读取已有权重，Tiny/Megatron 按配置新建模型。"""
    if cfg.decoder_kind == "tiny":
        return TinyDecoder(cfg.decoder_vocab, cfg.decoder_dim, cfg.decoder_layers,
                           cfg.decoder_heads, cfg.decoder_max_len)
    if cfg.decoder_kind == "hf":
        return HFDecoder(cfg.decoder_name)
    if cfg.decoder_kind == "megatron":
        # MegatronDecoder 会 monkey-patch embedding、多个提示时静默不注入，
        # 并把 logits 当 hidden 返回。真正的迁移路径是 modeling/megatron.py，
        # 由 train.backend=megatron 驱动；这里明确拒绝，而不是交出一个能跑但错的对象。
        raise NotImplementedError(
            "decoder_kind='megatron' 已废弃：请改用 train.backend=megatron，"
            "它经 modeling/megatron.py 的 build_megatron_qwen 构建核心模型。"
            "MegatronDecoder 仅保留导入兼容，不参与训练。")
    raise ValueError(f"未知 decoder_kind: {cfg.decoder_kind}")


def build_translator(cfg: ModelConfig, in_dim: int, out_dim: int) -> nn.Module:
    """选择提示转换器：MLP 输出一个提示，QFormer 输出多个提示。

    当前除 qformer 以外的名字都落入 MLP 分支，未单独检查名字是否拼错。
    """
    if cfg.translator_kind == "qformer":
        return QFormerTranslator(in_dim, out_dim, num_queries=cfg.qformer_queries)
    return MLPTranslator(in_dim, out_dim, cfg.translator_layers, cfg.translator_dropout)


class ProteinFunctionModel(nn.Module):
    """把前面的部件装起来；先读这个类，最容易看清整个模型怎样工作。"""

    def __init__(self, cfg: ModelConfig):
        """建立各部件；只建立连接，没有在这里处理实际样本。"""
        super().__init__()
        self.cfg = cfg
        self.decoder_max_memory = cfg.qformer_queries if cfg.translator_kind == "qformer" else 1
        self.encoder = build_encoder(cfg)
        self.pooler = RegionPooler(self.encoder.out_dim, cfg.pooler_kind)
        self.text_tower = TextTower(cfg.text_vocab, cfg.text_dim, cfg.text_layers,
                                    cfg.text_heads, cfg.decoder_max_len + 8)
        self.decoder = build_decoder(cfg)
        # Translator 用两端的实际宽度搭桥，避免假设它们刚好一样宽。
        self.translator = build_translator(cfg, self.encoder.out_dim, self.decoder.out_dim)
        self.localize = LocalizeHead(self.encoder.out_dim, self.text_tower.out_dim,
                                     cfg.localize_dim, cfg.localize_similarity)
        # 两种文字特征先统一宽度；对比学习也有独立的两侧转换层。
        self.generated_query_projection = nn.Linear(self.decoder.out_dim, self.text_tower.out_dim)
        self.region_projection = nn.Linear(self.encoder.out_dim, cfg.text_dim)
        self.text_projection = nn.Linear(self.text_tower.out_dim, cfg.text_dim)

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """处理一批样本，返回预测文字、区域/文字特征，以及两种位置打分。

        batch 由 data.collate() 产生；这些输出稍后交给 losses.compute_loss()。
        目前所有样本都走相同步骤，没有按 annotation/localization/contrastive 分开。
        """
        # getattr 在 encoder 没有 shift 属性时用 0，表示位置不需要额外平移。
        shift = getattr(self.encoder, "shift", 0)
        h = self.encoder(batch["residue_ids"], batch["residue_mask"])   # [B,L,D]
        z_region = self.pooler(
            h, batch["span_start"], batch["span_end"], batch["residue_mask"], shift,
            region_mask=batch["span_mask"],
        )
        z_text = self.text_tower(batch["text_ids"], batch["text_mask"])  # [B,D]

        # 注释：z_region → LLM → 文本
        if self.cfg.translator_kind == "qformer":
            # 只让查询读取选中区域；否则同蛋白换区域不会影响文字预测。
            memory = self.translator(h, batch["span_mask"].bool() & batch["residue_mask"])   # [B,k,d]
        else:
            memory = self.translator(z_region)                   # [B,d] 或 [B,1,d]
        if memory.dim() == 2:
            # 统一补成 [B,提示个数,D]，便于各种 Decoder 使用。
            memory = memory.unsqueeze(1)
        if memory.shape[1] > self.decoder_max_memory:
            # 提示数量超出预期就报错，尽早暴露部件连接问题。
            raise ValueError(
                f"translator 输出 {memory.shape[1]} 个 token，超过上限 "
                f"{self.decoder_max_memory}"
            )
        # 输入的是正确文本，让模型逐个预测下一个编号；这里没有自由生成新句子。
        logits, gen_hidden = self.decoder(batch["text_ids"], memory, batch["text_mask"])
        # 掩码均值：padding 不参与，否则短文本会被稀释
        tw = batch["text_mask"].unsqueeze(-1).to(gen_hidden.dtype)
        z_text_hat = (gen_hidden * tw).sum(1) / tw.sum(1).clamp(min=1.0)

        # 一次用 TextTower 读正确文本后的特征，一次用 Decoder 的内部特征打分。
        # 后者还受到原区域提示影响，不等于“自己生成文字之后再重新定位”。
        loc_true = self.localize(h, z_text)
        loc_hat = self.localize(h, self.generated_query_projection(z_text_hat))

        # 用字典按名字返回多项结果，损失函数就能分别取出自己需要的部分。
        return {
            "logits": logits,
            "z_region": self.region_projection(z_region),
            "z_text": self.text_projection(z_text),
            "z_text_hat": z_text_hat,
            "loc_true": loc_true,
            "loc_hat": loc_hat,
        }


# ============================================================================
# 第四部分：早期真实数据定位对照
# ============================================================================

class GroundingLocator(nn.Module):
    """复用现有 TextTower 和定位头；protein_only 对照把文字特征换成常量。"""

    def __init__(self, protein_dim, protein_only=False, similarity="dot"):
        """建立很小的可训练部分，不更新预训练蛋白编码器。"""
        super().__init__()
        self.text_tower = TextTower(257, 32, 1, 4, 256)
        self.localize = LocalizeHead(protein_dim, query_dim=32, hidden_dim=64, similarity=similarity)
        self.protein_only = protein_only

    def forward(self, h, text_ids, text_mask):
        """只给蛋白特征和功能文字，绝不把正确 region_mask 送进定位头。"""
        query = self.text_tower(text_ids, text_mask)
        if self.protein_only:
            query = torch.ones_like(query)
        return self.localize(h, query)

