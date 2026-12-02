"""Qwen2/Qwen2.5 → Megatron local GPT 的纯 CPU 权重布局转换。

QKV 按 KV group 排成 [Q组,K,V]；SwiGLU 每张卡必须持有自己的 gate 和 up。
词表行只切一次，不在转换器里做通信。没有 GPU/Megatron 依赖。
"""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class QwenSpec:
    hidden: int
    heads: int
    groups: int
    intermediate: int
    layers: int
    vocab: int
    eps: float = 1e-6
    rope_base: float = 1000000.
    max_positions: int = 32768
    tied: bool = True

    @classmethod
    def from_config(cls, config):
        """只接标准 Qwen2 架构；不悄悄忽略滑窗、RoPE scaling 或其他激活。"""
        c=config.to_dict() if hasattr(config,'to_dict') else config
        if c.get('model_type')!='qwen2' or c.get('hidden_act','silu')!='silu':
            raise ValueError('只支持标准 Qwen2/Qwen2.5 SiLU 架构')
        if c.get('use_sliding_window') or c.get('rope_scaling'):
            raise ValueError('滑窗与 RoPE scaling 尚未接入')
        s=cls(c['hidden_size'],c['num_attention_heads'],c['num_key_value_heads'],
              c['intermediate_size'],c['num_hidden_layers'],c['vocab_size'],
              c.get('rms_norm_eps',1e-6),c.get('rope_theta',1000000.),
              c.get('max_position_embeddings',32768),c.get('tie_word_embeddings',False))
        s.validate(1,0)
        if c.get('head_dim',s.hidden//s.heads)!=s.hidden//s.heads:
            raise ValueError('自定义 head_dim 尚未支持')
        return s

    def validate(self,tp,rank):
        """TP 只能整组拆 KV heads，当前不支持 KV group 的复制式扩展。"""
        if (any(x<=0 for x in (self.hidden,self.heads,self.groups,self.intermediate,self.layers,self.vocab))
            or tp not in (1,2) or not 0<=rank<tp or self.hidden%self.heads
            or self.heads%self.groups or self.groups%tp or self.intermediate%tp or self.vocab%tp):
            raise ValueError('架构维度或 TP 分片不合法；当前仅支持可整除的 TP=1/2')


def pack_qkv(q,k,v,s):
    """每个 KV group 后面跟它服务的所有 query heads，权重与 bias 用同一布局。"""
    d=s.hidden//s.heads; g=s.groups; tail=q.shape[1:]
    if q.shape[0]!=s.hidden or k.shape!=(g*d,*tail) or v.shape!=k.shape:
        raise ValueError('QKV 形状不符合 GQA 配置')
    return torch.cat([q.reshape(g,-1,*tail),k.reshape(g,d,*tail),v.reshape(g,d,*tail)],1).reshape(-1,*tail)


def unpack_qkv(packed,s):
    """把完整的分组 QKV 恢复成 HF 的三个独立张量。"""
    d=s.hidden//s.heads; qsize=s.hidden//s.groups;tail=packed.shape[1:]
    if packed.shape[0]!=(s.heads+2*s.groups)*d:
        raise ValueError('完整 QKV 行数错误')
    value=packed.reshape(s.groups,qsize+2*d,*tail)
    return tuple(x.reshape(-1,*tail) for x in value.split([qsize,d,d],1))


def _take(state,key,shape):
    """对每个源权重严格核对形状，缺键和拼错维度直接报错。"""
    if key not in state or tuple(state[key].shape)!=tuple(shape):
        raise ValueError(f'源权重缺失或形状不匹配：{key}，期望 {shape}')
    return state[key].detach().cpu()


def hf_to_megatron(state,s,tp=1,rank=0):
    """返回一个 rank 的 local-spec 权重；norm 完整复制，embedding 只按词表切行。"""
    s.validate(tp,rank)
    h=s.hidden; kv=s.groups*(h//s.heads);f=s.intermediate
    def cut(t,dim=0):
        return t.chunk(tp,dim)[rank].contiguous().clone()
    embed=_take(state,'model.embed_tokens.weight',(s.vocab,h))
    if s.tied and 'lm_head.weight' in state and not torch.equal(embed,state['lm_head.weight']):
        raise ValueError('配置声明 tied embedding，但 lm_head 与 embedding 不相同')
    result={'embedding.word_embeddings.weight':cut(embed),
            'output_layer.weight':cut(embed if s.tied else _take(state,'lm_head.weight',(s.vocab,h))),
            'decoder.final_layernorm.weight':_take(state,'model.norm.weight',(h,)).clone()}
    for i in range(s.layers):
        a=f'model.layers.{i}.';b=f'decoder.layers.{i}.'
        for suffix in ('weight','bias'):
            tail=(h,) if suffix=='weight' else ()
            qs=[_take(state,a+f'self_attn.{p}_proj.{suffix}',(size,*tail))
                for p,size in [('q',h),('k',kv),('v',kv)]]
            result[b+'self_attention.linear_qkv.'+suffix]=cut(pack_qkv(*qs,s))
        result[b+'self_attention.linear_proj.weight']=cut(_take(state,a+'self_attn.o_proj.weight',(h,h)),1)
        gate=_take(state,a+'mlp.gate_proj.weight',(f,h));up=_take(state,a+'mlp.up_proj.weight',(f,h))
        result[b+'mlp.linear_fc1.weight']=torch.cat([cut(gate),cut(up)],0)
        result[b+'mlp.linear_fc2.weight']=cut(_take(state,a+'mlp.down_proj.weight',(h,f)),1)
        result[b+'input_layernorm.weight']=_take(state,a+'input_layernorm.weight',(h,)).clone()
        result[b+'pre_mlp_layernorm.weight']=_take(state,a+'post_attention_layernorm.weight',(h,)).clone()
    allowed={'model.embed_tokens.weight','model.norm.weight','lm_head.weight'}
    for i in range(s.layers):
        a=f'model.layers.{i}.'
        allowed.update(a+f'self_attn.{p}_proj.{suffix}' for p in ('q','k','v') for suffix in ('weight','bias'))
        allowed.update(a+k for k in ('self_attn.o_proj.weight','mlp.gate_proj.weight','mlp.up_proj.weight',
                                    'mlp.down_proj.weight','input_layernorm.weight','post_attention_layernorm.weight'))
    unexpected=set(state)-allowed
    if unexpected:
        raise ValueError(f'未处理的 HF 权重：{sorted(unexpected)}')
    return result


def megatron_to_hf(shards,s):
    """CPU 审计用的反向转换；复制参数不一致时拒绝拼回。"""
    tp=len(shards);s.validate(tp,0)
    def join(key,dim=0):
        return torch.cat([part[key] for part in shards],dim)
    def replicated(key):
        first=shards[0][key]
        if any(not torch.equal(first,part[key]) for part in shards[1:]):
            raise ValueError(f'TP 复制参数不一致：{key}')
        return first.clone()
    result={'model.embed_tokens.weight':join('embedding.word_embeddings.weight'),
            'model.norm.weight':replicated('decoder.final_layernorm.weight')}
    head=join('output_layer.weight')
    if s.tied:
        if not torch.equal(head,result['model.embed_tokens.weight']):
            raise ValueError('tied head 不等于 embedding')
    else:
        result['lm_head.weight']=head
    for i in range(s.layers):
        a=f'model.layers.{i}.';b=f'decoder.layers.{i}.'
        for suffix in ('weight','bias'):
            for p,value in zip(('q','k','v'),unpack_qkv(join(b+'self_attention.linear_qkv.'+suffix),s)):
                result[a+f'self_attn.{p}_proj.{suffix}']=value
        fc=[part[b+'mlp.linear_fc1.weight'].chunk(2,0) for part in shards]
        result[a+'mlp.gate_proj.weight']=torch.cat([x[0] for x in fc])
        result[a+'mlp.up_proj.weight']=torch.cat([x[1] for x in fc])
        result[a+'mlp.down_proj.weight']=join(b+'mlp.linear_fc2.weight',1)
        result[a+'self_attn.o_proj.weight']=join(b+'self_attention.linear_proj.weight',1)
        result[a+'input_layernorm.weight']=replicated(b+'input_layernorm.weight')
        result[a+'post_attention_layernorm.weight']=replicated(b+'pre_mlp_layernorm.weight')
    return result
