"""模型与损失的唯一实现入口（包形态）。

历史上这里是一个 1000+ 行的单文件，混装了活跃主线与三代历史架构，
读代码的人分不清哪部分是活的。现按"是否还在训练路径上"拆成三个模块：

  shared.py    当前主线。SharedProteinLLM / PromptTranslator / SharedObjective /
               AttentionRegionPooler / local_contrastive。训练实际执行的就是它。
  losses.py    共用损失。causal_token_nll / span_bce 被主线与旧架构共用；
               compute_loss / annotation_ce / info_nce 只服务旧架构。
  legacy.py    历史归档。小模型基线 ProteinFunctionModel 及零件、GroundingLocator、
               已失效的 MegatronDecoder。保留是为了测试地基与 pfi 冒烟路径。
  megatron.py  Megatron Qwen 适配。MegatronQwenAdapter / load_converted /
               build_megatron_qwen，已通过 fp32 与 bf16 单步验收。

本文件只做 re-export，不含实现。旧写法 from pfi.modeling import SharedProteinLLM
仍然可用；想看清结构请直接读上面四个模块。
"""
from __future__ import annotations

from .shared import (
    PromptTranslator,
    AttentionRegionPooler,
    SharedProteinLLM,
    local_contrastive,
    SharedObjective,
)
from .losses import (
    PAD_ID,
    causal_token_nll,
    annotation_ce,
    info_nce,
    span_bce,
    compute_loss,
    shifted_labels,
    ranking_metrics,
)
from .legacy import (
    TinyEncoder,
    ESM2Encoder,
    TextTower,
    RegionPooler,
    MLPTranslator,
    QFormerTranslator,
    TinyDecoder,
    HFDecoder,
    MegatronDecoder,
    LocalizeHead,
    build_encoder,
    build_decoder,
    build_translator,
    ProteinFunctionModel,
    GroundingLocator,
)
from .megatron import (
    MegatronQwenAdapter,
    load_converted,
    build_megatron_qwen,
)

__all__ = [
    # 主线
    'SharedProteinLLM', 'PromptTranslator', 'AttentionRegionPooler',
    'SharedObjective', 'local_contrastive',
    # 共用损失
    'causal_token_nll', 'span_bce', 'shifted_labels', 'ranking_metrics', 'PAD_ID',
    # 旧架构损失
    'compute_loss', 'annotation_ce', 'info_nce',
    # 历史归档
    'TinyEncoder', 'ESM2Encoder', 'TextTower', 'RegionPooler',
    'MLPTranslator', 'QFormerTranslator', 'TinyDecoder', 'HFDecoder',
    'MegatronDecoder', 'LocalizeHead', 'build_encoder', 'build_decoder',
    'build_translator', 'ProteinFunctionModel', 'GroundingLocator',
    # Megatron
    'MegatronQwenAdapter', 'load_converted', 'build_megatron_qwen',
]
