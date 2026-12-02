"""显式输入边界测试：这里的小 GPT 替身不用于验证 Megatron 内核。"""
from types import SimpleNamespace
import pytest
import torch
from torch import nn


class GPTBoundary(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Module()
        self.embedding.word_embeddings=nn.Embedding(16,8)
        self.output=nn.Linear(8,16,bias=False)
        self.last=None

    def forward(self,**kwargs):
        self.last=kwargs
        # 用累积和提供最小因果上下文，让后续 token 的损失能回传到蛋白提示。
        return self.output(kwargs['decoder_input'].transpose(0,1).cumsum(1))


def test_explicit_adapter_preserves_prompt_gradient_and_never_patches_embedding():
    from pfa.megatron_qwen import MegatronQwenAdapter
    from pfa.qwen_conversion import QwenSpec
    core=GPTBoundary();original=core.embedding.word_embeddings.forward
    adapter=MegatronQwenAdapter(core,QwenSpec(8,4,2,12,1,16),1)
    adapter.requires_grad_(False)
    prompt=torch.randn(2,2,8,requires_grad=True)
    text=adapter.get_input_embeddings()(torch.tensor([[15,3],[4,0]]))
    result=adapter(inputs_embeds=torch.cat([prompt,text],1),attention_mask=torch.tensor([[1,1,1,1],[1,1,1,0]]))
    result.logits.square().mean().backward()
    assert prompt.grad is not None and prompt.grad.abs().sum()>0
    assert core.last['decoder_input'].shape==(4,2,8)
    assert core.last['position_ids'].tolist()==[[0,1,2,3],[0,1,2,3]]
    assert core.last['attention_mask'].shape==(2,1,4,4)
    assert core.last['attention_mask'][1,0,2,3]
    assert core.embedding.word_embeddings.forward==original
    assert not hasattr(adapter,'_memory')


def test_adapter_rejects_hidden_query_and_unsupported_position_semantics():
    from pfa.megatron_qwen import MegatronQwenAdapter
    from pfa.qwen_conversion import QwenSpec
    adapter=MegatronQwenAdapter(GPTBoundary(),QwenSpec(8,4,2,12,1,16),1)
    data={'inputs_embeds':torch.zeros(1,3,8),'attention_mask':torch.ones(1,3)}
    with pytest.raises(NotImplementedError):adapter(**data,output_hidden_states=True)
    with pytest.raises(NotImplementedError):adapter(**data,position_ids=torch.tensor([[0,0,1]]))


def test_tied_core_head_can_use_embedding_without_allocating_output_weight():
    from pfa.megatron_qwen import load_converted
    core=nn.Module();core.embedding=nn.Module()
    core.embedding.word_embeddings=nn.Embedding(16,8)
    core.output_layer=nn.Module();core.output_layer.register_parameter('weight',None)
    core.share_embeddings_and_output_weights=True
    core.shared_embedding_or_output_weight=lambda:core.embedding.word_embeddings.weight
    weight=torch.randn(16,8)
    audit=load_converted(core,{'embedding.word_embeddings.weight':weight,'output_layer.weight':weight.clone()})
    assert audit['weight_match_max_abs']==0
    bad={'embedding.word_embeddings.weight':weight,'output_layer.weight':torch.zeros_like(weight)}
    with pytest.raises(ValueError):load_converted(core,bad)
