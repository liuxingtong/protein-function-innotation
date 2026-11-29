"""权重布局测试不导入 Megatron，不需要 GPU。"""
import pytest
import torch
from pfi.qwen_conversion import QwenSpec, pack_qkv, unpack_qkv, hf_to_megatron, megatron_to_hf


def spec():
    return QwenSpec(hidden=8, heads=4, groups=2, intermediate=12, layers=1, vocab=16)


def weights():
    s=spec(); result={'model.embed_tokens.weight':torch.arange(128.).reshape(16,8),
                     'model.norm.weight':torch.ones(8)}
    prefix='model.layers.0.'
    shapes={'self_attn.q_proj.weight':(8,8),'self_attn.k_proj.weight':(4,8),
            'self_attn.v_proj.weight':(4,8),'self_attn.q_proj.bias':(8,),
            'self_attn.k_proj.bias':(4,),'self_attn.v_proj.bias':(4,),
            'self_attn.o_proj.weight':(8,8),'mlp.gate_proj.weight':(12,8),
            'mlp.up_proj.weight':(12,8),'mlp.down_proj.weight':(8,12),
            'input_layernorm.weight':(8,),'post_attention_layernorm.weight':(8,)}
    for i,(key,shape) in enumerate(shapes.items()):
        result[prefix+key]=torch.arange(torch.tensor(shape).prod()).float().reshape(shape)+i*1000
    return result


def test_gqa_qkv_order_is_per_group_not_all_q_then_k_then_v():
    s=spec()
    q=torch.arange(8.); k=torch.tensor([10.,11.,12.,13.]); v=torch.tensor([20.,21.,22.,23.])
    packed=pack_qkv(q,k,v,s)
    assert packed.tolist()==[0,1,2,3,10,11,20,21,4,5,6,7,12,13,22,23]
    for a,b in zip(unpack_qkv(packed,s),(q,k,v)):
        assert torch.equal(a,b)


@pytest.mark.parametrize('tp',[1,2])
def test_all_weights_round_trip_exactly_including_swiglu_and_embedding(tp):
    state=weights();s=spec()
    shards=[hf_to_megatron(state,s,tp,r) for r in range(tp)]
    recovered=megatron_to_hf(shards,s)
    assert set(recovered)==set(state)
    for key in state:
        assert torch.equal(state[key],recovered[key]),key
    assert shards[0]['embedding.word_embeddings.weight'].shape==(16//tp,8)
    if tp==2:
        fc1=shards[0]['decoder.layers.0.mlp.linear_fc1.weight']
        assert torch.equal(fc1[:6],state['model.layers.0.mlp.gate_proj.weight'][:6])
        assert torch.equal(fc1[6:],state['model.layers.0.mlp.up_proj.weight'][:6])


def test_invalid_tp_or_shape_fails_without_silent_slicing():
    with pytest.raises(ValueError):hf_to_megatron(weights(),spec(),4,0)
    broken=weights();broken['model.layers.0.self_attn.q_proj.weight']=torch.zeros(7,8)
    with pytest.raises(ValueError):hf_to_megatron(broken,spec(),2,0)


def test_tied_head_must_match_embedding_and_replicated_norm_must_agree():
    state=weights();state['lm_head.weight']=torch.zeros(16,8)
    with pytest.raises(ValueError):hf_to_megatron(state,spec(),1,0)
    shards=[hf_to_megatron(weights(),spec(),2,r) for r in range(2)]
    shards[1]['decoder.final_layernorm.weight']=torch.zeros(8)
    with pytest.raises(ValueError):megatron_to_hf(shards,spec())


@pytest.mark.parametrize('tp',[1,2])
def test_cpu_converted_math_matches_hf_logits_and_input_gradient(tp):
    pytest.importorskip('transformers')
    from transformers import Qwen2Config,Qwen2ForCausalLM
    import torch.nn.functional as F
    torch.manual_seed(5)
    c=Qwen2Config(vocab_size=16,hidden_size=16,intermediate_size=24,num_hidden_layers=1,
                  num_attention_heads=4,num_key_value_heads=2,tie_word_embeddings=True,
                  attention_dropout=0.,rms_norm_eps=1e-6,rope_theta=1000000.)
    hf=Qwen2ForCausalLM(c).eval().requires_grad_(False)
    s=QwenSpec.from_config(c);shards=[hf_to_megatron(hf.state_dict(),s,tp,r) for r in range(tp)]
    x=torch.randn(2,4,16,requires_grad=True);other=x.detach().clone().requires_grad_(True)
    target=hf(inputs_embeds=x,use_cache=False).logits
    # 按转换后的 TP 分片独立计算一个 block。此处不调用反向转换，以免双重错误抵消。
    p='decoder.layers.0.';r=shards[0]
    norm=F.rms_norm(other,(16,),r[p+'input_layernorm.weight'],s.eps)
    packed=torch.cat([F.linear(norm,a[p+'self_attention.linear_qkv.weight'],a[p+'self_attention.linear_qkv.bias']) for a in shards],-1)
    grouped=packed.reshape(2,4,2,16)
    q,k,v=grouped.split([8,4,4],-1)
    q=q.reshape(2,4,4,4).transpose(1,2);k=k.transpose(1,2);v=v.transpose(1,2)
    freq=torch.outer(torch.arange(4.),1/(s.rope_base**(torch.arange(0,4,2).float()/4)))
    phase=torch.cat([freq,freq],-1)[None,None]
    def rope(a):
        return a*phase.cos()+torch.cat([-a[...,2:],a[...,:2]],-1)*phase.sin()
    q=rope(q);k=rope(k).repeat_interleave(2,1);v=v.repeat_interleave(2,1)
    attn=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(2,4,16)
    projected=sum(F.linear(part,a[p+'self_attention.linear_proj.weight'])
                  for part,a in zip(attn.chunk(tp,-1),shards))
    residual=other+projected
    norm=F.rms_norm(residual,(16,),r[p+'pre_mlp_layernorm.weight'],s.eps)
    mlp=0
    for a in shards:
        gate,up=F.linear(norm,a[p+'mlp.linear_fc1.weight']).chunk(2,-1)
        mlp=mlp+F.linear(F.silu(gate)*up,a[p+'mlp.linear_fc2.weight'])
    hidden=F.rms_norm(residual+mlp,(16,),r['decoder.final_layernorm.weight'],s.eps)
    actual=torch.cat([F.linear(hidden,a['output_layer.weight']) for a in shards],-1)
    torch.testing.assert_close(actual,target,rtol=1e-5,atol=1e-6)
    actual.square().sum().backward();target.square().sum().backward()
    torch.testing.assert_close(other.grad,x.grad,rtol=2e-5,atol=2e-6)
