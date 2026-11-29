"""Megatron 显式输入适配：用 Core GPTModel 承载冻结 Qwen 权重。

验收状态（2026-11-23，H200）：
  权重转换    170 参数 / 290 源键，weight_match_max_abs = 0.0；TP1/TP2 往返精确
  fp32 单步   logits 相对 L2 6.86e-6，loss 9.54e-7，余弦 0.99999999998      ✅
  bf16 精度   相对 HF-fp32 4.49e-2，**不劣于** HF-bf16 的 5.64e-2           ✅
  训练循环    TP 验证失配 + bf16 精度语义不一致，**未通过**                  ❌

调用约定：调用方必须先初始化 NCCL、model_parallel 和 Megatron RNG；
本模块不做隐式初始化（隐式 init 会在测试里静默污染全局状态）。

VocabParallelEmbedding 自己跨 TP 归约词表分片，调用方不得再次 gather。
"""
from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from ..qwen_conversion import hf_to_megatron


class MegatronQwenAdapter(nn.Module):
    """提供 SharedProteinLLM 注释方向使用的 HF 风格接口。"""
    def __init__(self,gpt,spec,tp):
        super().__init__()
        self.gpt=gpt
        self.spec=spec
        self.tp=tp
        self.config=SimpleNamespace(hidden_size=spec.hidden,vocab_size=spec.vocab)

    def get_input_embeddings(self):
        """VocabParallelEmbedding 自己归约词表分片，调用方不得再次 gather 或 all-reduce。"""
        return self.gpt.embedding.word_embeddings

    def forward(self,inputs_embeds,attention_mask,position_ids=None,output_hidden_states=False,use_cache=False):
        """输入 [B,S,D] 转成 Core 的 [S,B,D]；TP 输入梯度由 Core 自己同步。"""
        if output_hidden_states or use_cache:
            raise NotImplementedError('本阶段只支持冻结注释前向；共享定位/缓存推理尚未迁移')
        if inputs_embeds.ndim!=3 or inputs_embeds.shape[-1]!=self.spec.hidden:
            raise ValueError('inputs_embeds 必须为 [B,S,hidden]')
        b,s,_=inputs_embeds.shape
        if tuple(attention_mask.shape)!=(b,s) or s>self.spec.max_positions:
            raise ValueError('attention_mask 或序列长度不合法')
        expected=torch.arange(s,device=inputs_embeds.device).expand(b,-1)
        if position_ids is not None and not torch.equal(position_ids,expected):
            raise NotImplementedError('当前只支持右侧 padding 和连续 RoPE 位置')
        if not attention_mask[:,0].bool().all() or (attention_mask[:,1:]>attention_mask[:,:-1]).any():
            raise ValueError('当前只支持右侧 padding，且第一位置必须有效')
        causal=torch.triu(torch.ones(s,s,dtype=torch.bool,device=inputs_embeds.device),diagonal=1)
        # True 表示禁止注意；遮掉未来位置和 padding key，而非把有效 mask 原样传给 Core。
        blocked=causal[None,None] | ~attention_mask[:,None,None,:].bool()
        dtype=self.get_input_embeddings().weight.dtype
        logits=self.gpt(input_ids=None,position_ids=expected,attention_mask=blocked,
                        decoder_input=inputs_embeds.to(dtype).transpose(0,1).contiguous())
        if tuple(logits.shape)!=(b,s,self.spec.vocab):
            raise RuntimeError(f'Core 输出未完整聚合词表或轴顺序错误：{tuple(logits.shape)}')
        return SimpleNamespace(logits=logits)

    def generate(self,**kwargs):
        """此轮不把未经验证的生成循环伪装成 HF generate。"""
        raise NotImplementedError('本阶段验收前向、梯度与一步更新；自由生成仍用 HF 基线')


def load_converted(gpt,converted):
    """逐参数严格加载 local spec；旧版仅有总 bias 开关时额外 bias 明确清零。"""
    used=set();zeros=[];max_error=0.
    with torch.no_grad():
        for name,param in gpt.named_parameters():
            if name in converted:
                value=converted[name]
                used.add(name)
            elif name.endswith(('self_attention.linear_proj.bias','mlp.linear_fc1.bias','mlp.linear_fc2.bias')):
                value=torch.zeros(param.shape,dtype=param.dtype)
                zeros.append(name)
            else:
                raise ValueError(f'目标 Core 有未映射参数：{name}')
            if value.shape!=param.shape:
                raise ValueError(f'目标分片形状错误：{name} {value.shape} != {param.shape}')
            expected=value.to(device=param.device,dtype=param.dtype)
            param.copy_(expected)
            max_error=max(max_error,float((param-expected).abs().max()))
        unused=set(converted)-used
        # tied 模型的 named_parameters 可能只列一次共享 Parameter。
        if unused=={'output_layer.weight'}:
            shared=(gpt.shared_embedding_or_output_weight()
                    if hasattr(gpt,'shared_embedding_or_output_weight') else gpt.output_layer.weight)
            expected=converted['output_layer.weight'].to(gpt.embedding.word_embeddings.weight)
            if (shared is None or not torch.equal(shared,gpt.embedding.word_embeddings.weight)
                    or not torch.equal(shared,expected)):
                raise ValueError('共享输出头没有绑定到词嵌入')
        elif unused:
            raise ValueError(f'转换权重没有被目标模型使用：{sorted(unused)}')
    return {'loaded_parameters':len(used),'zero_bias_parameters':zeros,'weight_match_max_abs':max_error}


def build_megatron_qwen(state,spec,tp,rank,dtype=torch.float32):
    """调用前必须初始化 NCCL、model_parallel 和 Megatron RNG；不做隐式初始化。"""
    from megatron.core import parallel_state
    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.enums import AttnBackend
    spec.validate(tp,rank)
    if parallel_state.get_tensor_model_parallel_world_size()!=tp:
        raise ValueError('已初始化的 TP 与请求不符')
    fields=TransformerConfig.__dataclass_fields__
    options=dict(num_layers=spec.layers,hidden_size=spec.hidden,num_attention_heads=spec.heads,
        num_query_groups=spec.groups,kv_channels=spec.hidden//spec.heads,
        ffn_hidden_size=spec.intermediate,normalization='RMSNorm',layernorm_epsilon=spec.eps,
        tensor_model_parallel_size=tp,pipeline_model_parallel_size=1,sequence_parallel=False,
        gated_linear_unit=True,activation_func=F.silu,add_bias_linear=False,
        hidden_dropout=0.,attention_dropout=0.,params_dtype=dtype,pipeline_dtype=dtype,
        gradient_accumulation_fusion=False,
        bf16=dtype==torch.bfloat16,fp16=False,attention_backend=AttnBackend.local,
        masked_softmax_fusion=False,bias_activation_fusion=False,bias_dropout_fusion=False,
        apply_rope_fusion=False,rotary_interleaved=False,apply_query_key_layer_scaling=False)
    if 'add_qkv_bias' in fields:
        options['add_qkv_bias']=True
    else:
        # 兼容旧 Core，所有额外 o/MLP bias 由严格加载函数补 0 并记录。
        options['add_bias_linear']=True
    missing=set(options)-set(fields)
    if missing:
        raise RuntimeError(f'Core 配置接口不兼容：{sorted(missing)}；请先核对镜像版本')
    config=TransformerConfig(**options)
    model=GPTModel(config=config,transformer_layer_spec=get_gpt_layer_local_spec(normalization='RMSNorm'),
                   vocab_size=spec.vocab,max_sequence_length=spec.max_positions,
                   position_embedding_type='rope',rotary_base=spec.rope_base,
                   share_embeddings_and_output_weights=spec.tied,parallel_output=False).cuda()
    audit=load_converted(model,hf_to_megatron(state,spec,tp,rank))
    adapter=MegatronQwenAdapter(model,spec,tp).requires_grad_(False).eval()
    audit['spec']=asdict(spec)
    return adapter,audit
