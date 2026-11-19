"""Megatron 后端：把蛋白侧的张量接进 Megatron-Core 的并行体系。

第一阶段只做两件事：
  1) 用 Megatron-Core 建 GPTModel，验证 H 集群上模型能建、能前向；
  2) 给出把「软提示 + 蛋白编码器」接进 TP/PP 的接口位。

为什么现在不能直接 TP>1：Megatron 的 TP 会把 hidden 维切开，
而 z_region 是蛋白编码器产出的整体向量，必须先 all-reduce 再广播，
这一步在 megatron_backend.gather_soft_prompt 里留了位置。
"""
from __future__ import annotations

import torch


def build_gpt(hidden: int, layers: int, heads: int, max_len: int, vocab: int):
    """建一个 Megatron-Core GPTModel（TP=1 / PP=1，local spec，不依赖 TE）。"""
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
    return GPTModel(
        config=cfg,
        transformer_layer_spec=get_gpt_layer_local_spec(),
        vocab_size=vocab,
        max_sequence_length=max_len,
        position_embedding_type="rope",
    )


def gather_soft_prompt(z_region: torch.Tensor, tp_group=None) -> torch.Tensor:
    """TP > 1 时把各 rank 算出的区域向量聚合成完整向量。

    现在 TP=1，直接返回；接上 TP 后这里要 all_gather 再按 hidden 切分。
    """
    if tp_group is None:
        return z_region
    raise NotImplementedError("TP>1 的 soft prompt 聚合还没接，先按 TP=1 跑")


def smoke() -> None:
    """在 H 集群上验证 Megatron-Core 能建模型、能前向。"""
    from megatron.core import parallel_state

    parallel_state.initialize_model_parallel(1, 1)
    model = build_gpt(hidden=256, layers=2, heads=4, max_len=64, vocab=1024).cuda()
    ids = torch.randint(0, 1024, (1, 16), device="cuda")
    pos = torch.arange(16, device="cuda").unsqueeze(0)
    mask = torch.ones_like(ids)
    logits = model(input_ids=ids, position_ids=pos, attention_mask=mask)
    print("megatron ok:", tuple(logits.shape), flush=True)
    parallel_state.destroy_model_parallel()
