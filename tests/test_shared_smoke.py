"""共享主线的最小可用性检查：与 pfi 旧配方解耦。

目的：证明"无 GPU、无预训练权重"也能验证 Trainer 走的 SharedProteinLLM，
这样 legacy.ProteinFunctionModel 与 train.recipe=pfi 才可能整体下线。

这里用最小手写假 LLM（不用 transformers），只验证接口契约与接线正确，
不验证数值质量 —— 数值质量由 tests/test_shared_llm.py 的真实 Qwen2 配置覆盖。
"""
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from pfi.modeling import SharedProteinLLM, SharedObjective, PromptTranslator
from pfi.config import LossConfig


class FakeLLM(nn.Module):
    """满足 SharedProteinLLM 所需的最小 HF 因果 LM 契约。

    只实现被调用的接口：config.hidden_size、get_input_embeddings()、
    以 inputs_embeds 前向返回带 .logits 的对象，以及可选的 hidden_states。
    """

    def __init__(self, vocab=32, hidden=16):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden, vocab_size=vocab)
        self.embed = nn.Embedding(vocab, hidden)
        # 必须带非线性：纯线性 head 会让 prompt 对平均 token NLL 的偏导恰好为零，
        # 那是假 LLM 太退化，而非真实 Qwen 的行为。
        self.proj = nn.Linear(hidden, hidden)
        self.q = nn.Linear(hidden, hidden, bias=False)
        self.k = nn.Linear(hidden, hidden, bias=False)
        self.v = nn.Linear(hidden, hidden, bias=False)
        self.head = nn.Linear(hidden, vocab, bias=False)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, inputs_embeds, attention_mask=None, output_hidden_states=False,
                use_cache=False, position_ids=None):
        # 单层因果自注意力：没有它，前一个位置的表示不会被后面的 token 看到，
        # prompt 对后续 token 的 NLL 偏导会恰好为零（真实 Qwen 不存在这种退化）。
        b, s, d = inputs_embeds.shape
        q, k, v = self.q(inputs_embeds), self.k(inputs_embeds), self.v(inputs_embeds)
        causal = torch.triu(torch.ones(s, s, dtype=torch.bool, device=inputs_embeds.device), 1)
        # allowed 保持 3 维 (B,S,S)，与 attn 一致；用 [:, None, :] 而非 [:, None, None, :]。
        allowed = ~causal[None]
        if attention_mask is not None:
            allowed = allowed & attention_mask.bool()[:, None, :]
        # padding 行可能整行为空；softmax 前至少保留自身，否则会算出 NaN。
        allowed = allowed | torch.eye(s, dtype=torch.bool, device=inputs_embeds.device)[None]
        attn = ((q @ k.transpose(1, 2)) / (d ** 0.5)).masked_fill(~allowed, -torch.inf).softmax(-1)
        h = torch.tanh(self.proj(inputs_embeds + attn @ v))
        logits = self.head(h)
        hidden_states = (h,) if output_hidden_states else None
        return SimpleNamespace(logits=logits, hidden_states=hidden_states)


def _batch():
    return {
        'features': torch.randn(2, 5, 8),
        'feature_mask': torch.ones(2, 5, dtype=torch.bool),
        'region_mask': torch.tensor([[1., 0, 0, 0, 0], [0., 1, 0, 0, 0]]),
        'input_ids': torch.tensor([[1, 2, 3, 4], [1, 2, 5, 0]]),
        'attention_mask': torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]),
        'labels': torch.tensor([[-100, -100, 3, 4], [-100, -100, 5, -100]]),
        # SharedObjective 用 protein_ids 做逐样本统计与对比索引。
        'protein_ids': ['a', 'a'],
        'text_keys': ['zinc', 'calcium'],
    }


def test_translator_shape_is_batch_by_tokens_by_hidden():
    t = PromptTranslator(8, 16, tokens=3)
    out = t(torch.randn(2, 8))
    assert out.shape == (2, 3, 16)


def test_shared_model_runs_on_plain_torch_without_transformers():
    model = SharedProteinLLM(FakeLLM(), 8, tokens=2, seed=11)
    assert isinstance(model.llm, FakeLLM)
    out = model(_batch())
    assert out['nll_sum'].shape == (2,)
    assert out['nll_count'].tolist() == [2, 1]
    assert torch.isfinite(out['nll_sum']).all()


def test_only_translator_parameters_are_trainable():
    model = SharedProteinLLM(FakeLLM(), 8, tokens=2, seed=11)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable, 'translator 必须可训练'
    assert all(n.startswith('translator.') for n in trainable), trainable


def test_lm_stays_eval_while_parent_trains():
    model = SharedProteinLLM(FakeLLM(), 8, tokens=2, seed=11)
    model.train()
    assert model.training is True
    assert model.llm.training is False


def test_loss_backward_reaches_translator_and_nothing_else():
    model = SharedProteinLLM(FakeLLM(), 8, tokens=2, seed=11)
    cfg = LossConfig(contrastive_weight=0, localize_weight=0)
    batch = _batch()
    loss, stats = SharedObjective(cfg)(model(batch), batch)
    loss.backward()
    assert stats['ce'] > 0
    for p in model.translator.parameters():
        assert p.grad is not None, 'translator 参数都应有梯度槽'
    # 首层 LayerNorm 的 bias 在区域均值化后梯度天然为 0，不能要求每个张量都非零；
    # 要验证的是梯度确实流到 translator、且没有流到冻结的 LLM。
    assert sum(float(p.grad.abs().sum()) for p in model.translator.parameters()) > 0
    assert all(p.grad is None for p in model.llm.parameters())


def test_deprecated_megatron_decoder_kind_is_rejected():
    """旧 MegatronDecoder 会静默产出错误结果，必须显式拒绝而非可运行。"""
    from pfi.modeling import build_decoder
    from pfi.config import ModelConfig
    with pytest.raises(NotImplementedError, match='train.backend=megatron'):
        build_decoder(ModelConfig(decoder_kind='megatron'))
