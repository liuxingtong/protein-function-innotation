"""模型层：蛋白编码器 → Region Pooler → Translator → LLM 解码器，外加定位头。

数据流：
    residue_ids ──► Encoder ──────────────► H [B, L, D]       残基级隐状态
                      │
                      ├─► RegionPooler(start,end) ─► z_region [B, D]
                      │
    text_ids ────────► TextTower ─────────► z_text   [B, D]    对比学习用
                      │
    z_region ─► Translator ─► memory [B,1,d_llm] ─► Decoder ─► text logits + 隐状态
                                                      │
    H, z_text ─► LocalizeHead ─► loc_logits [B, L]     └─► z_text_hat（生成文本的表示，用于循环）

四个可替换点都做成了类，改配置里的 xxx_kind 就能换，不用动主模型。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .config import ModelConfig

PAD_ID = 0


# --------------------------------------------------------------------------- #
# 1. 蛋白编码器
# --------------------------------------------------------------------------- #
class TinyEncoder(nn.Module):
    """纯 PyTorch 的小编码器，用来把 pipeline 跑通，不需要下载权重。"""

    shift = 0  # 残基下标偏移，tiny 没有 cls token

    def __init__(self, vocab: int, dim: int, layers: int, heads: int, max_len: int):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim, padding_idx=PAD_ID)
        self.pos = nn.Embedding(max_len, dim)
        layer = nn.TransformerEncoderLayer(
            dim, heads, dim * 4, batch_first=True, norm_first=True, dropout=0.0
        )
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out_dim = dim

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        h = self.embed(ids) + self.pos(pos)
        return self.body(h, src_key_padding_mask=~mask)


class ESM2Encoder(nn.Module):
    """ESM-2 包装：冻结主干，输出 per-residue 隐状态。

    注意：ESM-2 会在序列前后加 <cls>/<eos>，这里把首尾切掉再返回，
    所以输出长度和原始序列一致，span 下标不需要偏移。
    """

    shift = 0

    def __init__(self, name: str, freeze: bool = True):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer  # 延迟导入

        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name, torch_dtype=torch.bfloat16)
        self.out_dim = self.model.config.hidden_size
        self.cls_id = self.tokenizer.cls_token_id
        self.eos_id = self.tokenizer.eos_token_id
        # 我们的氨基酸 id(1..20) → ESM 词表 id
        from .data import AA_VOCAB

        esm_ids = self.tokenizer.convert_tokens_to_ids(list(AA_VOCAB))
        lut = torch.zeros(22, dtype=torch.long)
        for i, eid in enumerate(esm_ids):
            lut[i + 1] = eid
        lut[21] = self.tokenizer.unk_token_id
        self.register_buffer("aa_lut", lut)
        if freeze:
            self.model.requires_grad_(False)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        esm_ids = self.aa_lut[ids]
        batch, length = esm_ids.shape
        cls = torch.full((batch, 1), self.cls_id, dtype=torch.long, device=ids.device)
        eos = torch.full((batch, 1), self.eos_id, dtype=torch.long, device=ids.device)
        esm_ids = torch.cat([cls, esm_ids, eos], dim=1)
        esm_mask = torch.cat(
            [torch.ones_like(cls), mask.long(), torch.ones_like(eos)], dim=1
        )
        out = self.model(input_ids=esm_ids, attention_mask=esm_mask)
        return out.last_hidden_state[:, 1 : 1 + length]


# --------------------------------------------------------------------------- #
# 2. 文本塔
# --------------------------------------------------------------------------- #
class TextTower(nn.Module):
    """把文本编码成一个向量，和 z_region 做对比。"""

    def __init__(self, vocab: int, dim: int, layers: int, heads: int, max_len: int):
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
        pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        h = self.body(self.embed(ids) + self.pos(pos), src_key_padding_mask=~mask)
        # mask 平均池化
        w = mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * w).sum(1) / w.sum(1).clamp(min=1.0)
        return self.norm(pooled)


# --------------------------------------------------------------------------- #
# 3. Region Pooler
# --------------------------------------------------------------------------- #
class RegionPooler(nn.Module):
    """把一个连续区间 [start, end) 压成一个向量。

    attention 版本：只对区间内的残基做 softmax 加权，
    区间为空时退化为整条序列（防止极端样本炸掉）。
    """

    def __init__(self, dim: int, kind: str = "attention"):
        super().__init__()
        self.kind = kind
        self.score = nn.Linear(dim, 1) if kind == "attention" else None
        self.out_dim = dim

    def forward(
        self,
        h: torch.Tensor,          # [B, L, D]
        start: torch.Tensor,      # [B]
        end: torch.Tensor,        # [B]
        mask: torch.Tensor,       # [B, L] True=有效
        shift: int = 0,
    ) -> torch.Tensor:
        length = h.shape[1]
        idx = torch.arange(length, device=h.device).unsqueeze(0)
        s = (start + shift).unsqueeze(1)
        e = (end + shift).unsqueeze(1)
        span = (idx >= s) & (idx < e) & mask
        # 兜底：空区间用整条序列
        empty = span.sum(1) == 0
        if empty.any():
            span = torch.where(empty.unsqueeze(1), mask, span)

        if self.kind == "mean":
            w = span.unsqueeze(-1).to(h.dtype)
            return (h * w).sum(1) / w.sum(1).clamp(min=1.0)

        scores = self.score(h).squeeze(-1)
        scores = scores.masked_fill(~span, torch.finfo(scores.dtype).min)
        weight = torch.softmax(scores, dim=-1)
        return (weight.unsqueeze(-1) * h).sum(1)


# --------------------------------------------------------------------------- #
# 4. Translator：编码器空间 → LLM 空间
# --------------------------------------------------------------------------- #
class MLPTranslator(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, layers: int = 2, dropout: float = 0.0):
        super().__init__()
        mods: list[nn.Module] = [nn.LayerNorm(in_dim)]
        dim = in_dim
        for _ in range(max(1, layers - 1)):
            mods += [nn.Linear(dim, out_dim), nn.GELU(), nn.Dropout(dropout)]
            dim = out_dim
        mods += [nn.Linear(dim, out_dim)]
        self.net = nn.Sequential(*mods)
        self.out_dim = out_dim

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class QFormerTranslator(nn.Module):
    """少量可学习 query 对区域残基做 cross-attention，把长区间压成 k 个 token。

    序列很长、不想让 LLM 吃太多前缀 token 时用它，替换 MLP。
    """

    def __init__(self, in_dim: int, out_dim: int, num_queries: int = 8, heads: int = 4):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(num_queries, in_dim) * 0.02)
        self.attn = nn.MultiheadAttention(in_dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, out_dim)
        self.num_queries = num_queries
        self.out_dim = out_dim

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        q = self.queries.unsqueeze(0).expand(h.shape[0], -1, -1)
        out, _ = self.attn(q, h, h, key_padding_mask=~mask)
        return self.proj(self.norm(out))


# --------------------------------------------------------------------------- #
# 5. 解码器
# --------------------------------------------------------------------------- #
class TinyDecoder(nn.Module):
    """小 Transformer 解码器，memory 是 1 个 soft token。"""

    def __init__(self, vocab: int, dim: int, layers: int, heads: int, max_len: int):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim, padding_idx=PAD_ID)
        self.pos = nn.Embedding(max_len, dim)
        self.layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                dim, heads, dim * 4, batch_first=True, norm_first=True, dropout=0.0
            )
            for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        self.out_dim = dim

    def forward(
        self, input_ids: torch.Tensor, memory: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if memory.dim() == 2:
            memory = memory.unsqueeze(1)   # [B,1,D]，TransformerDecoder 要 3 维
        length = input_ids.shape[1]
        pos = torch.arange(length, device=input_ids.device).unsqueeze(0)
        x = self.embed(input_ids) + self.pos(pos)
        causal = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=input_ids.device), diagonal=1
        )
        for layer in self.layers:
            x = layer(x, memory, tgt_mask=causal, tgt_key_padding_mask=~mask)
        x = self.norm(x)
        return self.lm_head(x), x


class HFDecoder(nn.Module):
    """HuggingFace 因果 LM，把 z_region 当软前缀塞进 inputs_embeds。"""

    def __init__(self, name: str, lora: bool = False):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16)
        self.out_dim = self.model.config.hidden_size
        self.vocab_size = self.model.config.vocab_size
        if lora:
            from peft import LoraConfig, get_peft_model

            self.model = get_peft_model(
                self.model,
                LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], bias="none"),
            )

    def forward(
        self, input_ids: torch.Tensor, memory: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embeds = self.model.get_input_embeddings()(input_ids)
        if memory.dim() == 2:
            memory = memory.unsqueeze(1)
        inputs = torch.cat([memory.to(embeds.dtype), embeds], dim=1)
        prefix_mask = torch.ones(
            memory.shape[0], memory.shape[1], dtype=mask.dtype, device=mask.device
        )
        attn = torch.cat([prefix_mask, mask.long()], dim=1)
        out = self.model(inputs_embeds=inputs, attention_mask=attn, output_hidden_states=True)
        hidden = out.hidden_states[-1][:, memory.shape[1] :]
        return out.logits[:, memory.shape[1] :], hidden


class MegatronDecoder(nn.Module):
    """Megatron-Core 的 GPTModel，软提示通过包装 embedding 注入。

    目前只支持 TP=1 / PP=1（单卡或纯 DP）。要上 TP/PP 需要换成
    Megatron 自己的 DDP + optimizer，见 megatron_backend.py 里的说明。
    """

    def __init__(self, hidden: int, layers: int, heads: int, max_len: int, vocab: int):
        super().__init__()
        from megatron.core.models.gpt import GPTModel
        from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
        from megatron.core.transformer.transformer_config import TransformerConfig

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
        self._memory: torch.Tensor | None = None
        self._patch_embedding()

    def _patch_embedding(self) -> None:
        original = self.gpt.embedding.forward

        def forward_with_memory(*args, **kwargs):
            out = original(*args, **kwargs)
            if self._memory is not None and self._memory.numel():
                out = out + self._memory.to(out.dtype)
            return out

        self.gpt.embedding.forward = forward_with_memory

    def forward(
        self, input_ids: torch.Tensor, memory: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length = input_ids.shape
        mem = memory if memory.dim() == 3 else memory.unsqueeze(1)
        self._memory = mem.repeat(1, length, 1) if mem.shape[1] == 1 else None
        pos = torch.arange(length, device=input_ids.device).unsqueeze(0).expand(batch, -1)
        logits = self.gpt(input_ids=input_ids, position_ids=pos, attention_mask=mask)
        self._memory = None
        return logits, logits  # Megatron 内部不再返回 hidden，循环项用 logits 近似


# --------------------------------------------------------------------------- #
# 6. 定位头
# --------------------------------------------------------------------------- #
class LocalizeHead(nn.Module):
    """残基打分：logit(l) = <W_q h_l, W_k z_text>，双线性，参数量很小。"""

    def __init__(self, dim: int):
        super().__init__()
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.scale = dim ** -0.5

    def forward(self, h: torch.Tensor, z_text: torch.Tensor) -> torch.Tensor:
        return (self.q(h) * self.k(z_text).unsqueeze(1)).sum(-1) * self.scale


# --------------------------------------------------------------------------- #
# 7. 主模型
# --------------------------------------------------------------------------- #
def build_encoder(cfg: ModelConfig) -> nn.Module:
    if cfg.encoder_kind == "esm2":
        return ESM2Encoder(cfg.encoder_name, cfg.freeze_encoder)
    if cfg.encoder_kind == "tiny":
        # 22 个 id：0 pad / 1-20 氨基酸 / 21 unk
        return TinyEncoder(22, cfg.tiny_encoder_dim, cfg.tiny_encoder_layers,
                           cfg.tiny_encoder_heads, 2048)
    raise ValueError(f"未知 encoder_kind: {cfg.encoder_kind}")


def build_decoder(cfg: ModelConfig) -> nn.Module:
    if cfg.decoder_kind == "tiny":
        return TinyDecoder(cfg.decoder_vocab, cfg.decoder_dim, cfg.decoder_layers,
                           cfg.decoder_heads, cfg.decoder_max_len)
    if cfg.decoder_kind == "hf":
        return HFDecoder(cfg.decoder_name)
    if cfg.decoder_kind == "megatron":
        return MegatronDecoder(cfg.decoder_dim, cfg.decoder_layers, cfg.decoder_heads,
                               cfg.decoder_max_len, cfg.decoder_vocab)
    raise ValueError(f"未知 decoder_kind: {cfg.decoder_kind}")


def build_translator(cfg: ModelConfig, in_dim: int, out_dim: int) -> nn.Module:
    """MLP 吃 z_region 出 1 个 token；QFormer 吃残基序列出 k 个 token。"""
    if cfg.translator_kind == "qformer":
        return QFormerTranslator(in_dim, out_dim, num_queries=cfg.qformer_queries)
    return MLPTranslator(in_dim, out_dim, cfg.translator_layers, cfg.translator_dropout)


class ProteinFunctionModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.decoder_max_memory = cfg.qformer_queries if cfg.translator_kind == "qformer" else 1
        self.encoder = build_encoder(cfg)
        self.pooler = RegionPooler(self.encoder.out_dim, cfg.pooler_kind)
        self.text_tower = TextTower(cfg.text_vocab, cfg.text_dim, cfg.text_layers,
                                    cfg.text_heads, cfg.decoder_max_len + 8)
        self.decoder = build_decoder(cfg)
        self.translator = build_translator(cfg, self.encoder.out_dim, self.decoder.out_dim)
        self.localize = LocalizeHead(self.encoder.out_dim)

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        shift = getattr(self.encoder, "shift", 0)
        h = self.encoder(batch["residue_ids"], batch["residue_mask"])   # [B,L,D]
        z_region = self.pooler(
            h, batch["span_start"], batch["span_end"], batch["residue_mask"], shift
        )
        z_text = self.text_tower(batch["text_ids"], batch["text_mask"])  # [B,D]

        # 注释：z_region → LLM → 文本
        if self.cfg.translator_kind == "qformer":
            memory = self.translator(h, batch["residue_mask"])   # [B,k,d]
        else:
            memory = self.translator(z_region)                   # [B,d] 或 [B,1,d]
        if memory.dim() == 2:
            memory = memory.unsqueeze(1)
        if memory.shape[1] > self.decoder_max_memory:
            raise ValueError(
                f"translator 输出 {memory.shape[1]} 个 token，超过上限 "
                f"{self.decoder_max_memory}"
            )
        logits, gen_hidden = self.decoder(batch["text_ids"], memory, batch["text_mask"])
        # 掩码均值：padding 不参与，否则短文本会被稀释
        tw = batch["text_mask"].unsqueeze(-1).to(gen_hidden.dtype)
        z_text_hat = (gen_hidden * tw).sum(1) / tw.sum(1).clamp(min=1.0)

        # 定位：用真文本和生成文本各打一次分
        loc_true = self.localize(h, z_text)
        loc_hat = self.localize(h, z_text_hat)

        return {
            "logits": logits,
            "z_region": z_region,
            "z_text": z_text,
            "z_text_hat": z_text_hat,
            "loc_true": loc_true,
            "loc_hat": loc_hat,
        }
