"""只读数值诊断：HF 对照转换布局的 CPU 运算；不是 Core GPU 实现。"""
import json, math, time, argparse, gc
import transformers
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer
from pfa.qwen_conversion import QwenSpec,hf_to_megatron,pack_qkv
from pfa.qwen_convert_cli import load_hf_weights
from pfa.shared_data import CachedPromptData,file_digest
from pfa.config import Config
from pfa.shared_llm import SharedProteinLLM

torch.set_num_threads(4)
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model',required=True)
parser.add_argument('--cases',required=True)
parser.add_argument('--features',required=True)
parser.add_argument('--out',required=True)
args=parser.parse_args()
model_dir=Path(args.model)
c=AutoConfig.from_pretrained(model_dir,local_files_only=True);s=QwenSpec.from_config(c)
state,weight_files=load_hf_weights(model_dir)
hf=AutoModelForCausalLM.from_config(c,attn_implementation='sdpa').float().eval().requires_grad_(False)
payload=dict(state);payload['lm_head.weight']=state['model.embed_tokens.weight'];hf.load_state_dict(payload)
converted=hf_to_megatron(state,s)
cfg=Config();cfg.data.cases_json=args.cases;cfg.data.cached_features=args.features;cfg.data.max_text_tokens=512
source=CachedPromptData(cfg,AutoTokenizer.from_pretrained(model_dir,local_files_only=True))
indices=[i for i,r in enumerate(source.rows) if r['split']=='train'][:2]
batch=source.collate(indices);m=SharedProteinLLM(hf,source.source_dim,seed=11).eval()
with torch.no_grad():
 prompt=m._region_prompt(batch);x=torch.cat([prompt,hf.get_input_embeddings()(batch['input_ids'])],1)
mask=torch.cat([torch.ones(prompt.shape[:2],dtype=torch.long),batch['attention_mask']],1)
valid=mask.bool();seq=x.shape[1];B=x.shape[0];D=s.hidden//s.heads
blocked=torch.triu(torch.ones(seq,seq,dtype=torch.bool),1)[None,None]|~mask[:,None,None,:].bool()
phase=torch.outer(torch.arange(seq).float(),1/(s.rope_base**(torch.arange(0,D,2).float()/D)))
angles=torch.cat([phase,phase],-1)[None,None];cos=angles.cos();sin=angles.sin()
reference={}
def make_hook(i):
 def hook(module,args,out):reference[i]=(out[0] if isinstance(out,tuple) else out).detach().clone()
 return hook
handles=[layer.register_forward_hook(make_hook(i)) for i,layer in enumerate(hf.model.layers)]
with torch.no_grad():ref=hf(inputs_embeds=x,attention_mask=mask,use_cache=False).logits
for h in handles:h.remove()

# HF 的 eager 路径只作为第二条数值对照；不改变权重与输入。
hf.set_attn_implementation('eager')
with torch.no_grad():eager=hf(inputs_embeds=x,attention_mask=mask,use_cache=False).logits
hf.set_attn_implementation('sdpa')

def stats(a,b):
 a=a.detach().float();b=b.detach().float();delta=(a-b).abs()
 return {'max_abs':float(delta.max()),'rms_error':float(delta.square().mean().sqrt()),
         'relative_l2':float(torch.linalg.vector_norm((a-b).double())/torch.linalg.vector_norm(b.double()).clamp_min(1e-30)),
         'failed_fraction_1e4_1e3':float((delta>(1e-4+1e-3*b.abs())).float().mean())}

def linear(v,w,b=None,kind='fused'):
 w=w.float();bias=None if b is None else b.float()
 if kind=='fused':return F.linear(v,w,bias)
 # Core linear_with_frozen_weight：sequence-first matmul，然后独立加 bias。
 value=v.transpose(0,1).contiguous().matmul(w.T)
 if bias is not None:value=value+bias
 return value.transpose(0,1).contiguous()

def rms(v,w,kind):
 if kind=='native':return F.rms_norm(v,(s.hidden,),w.float(),s.eps)
 return v*torch.rsqrt(v.square().mean(-1,keepdim=True)+s.eps)*w.float()

def run(attention='sdpa',norm='hf',lin='fused',packed=True,return_logits=False):
 value=x.clone();layers=[]
 for i in range(s.layers):
  p=f'decoder.layers.{i}.';a=f'model.layers.{i}.'
  v=rms(value,converted[p+'input_layernorm.weight'],norm)
  if packed:
   raw=linear(v,converted[p+'self_attention.linear_qkv.weight'],converted[p+'self_attention.linear_qkv.bias'],lin)
   q,k,z=raw.reshape(B,seq,s.groups,-1).split([s.hidden//s.groups,D,D],-1)
   q=q.reshape(B,seq,s.heads,D).transpose(1,2);k=k.transpose(1,2);z=z.transpose(1,2)
  else:
   parts=[linear(v,state[a+f'self_attn.{key}_proj.weight'],state[a+f'self_attn.{key}_proj.bias'],lin) for key in ('q','k','v')]
   q=parts[0].reshape(B,seq,s.heads,D).transpose(1,2)
   k=parts[1].reshape(B,seq,s.groups,D).transpose(1,2);z=parts[2].reshape(B,seq,s.groups,D).transpose(1,2)
  def rope(t):return t*cos+torch.cat([-t[...,D//2:],t[...,:D//2]],-1)*sin
  q=rope(q);k=rope(k).repeat_interleave(s.heads//s.groups,1);z=z.repeat_interleave(s.heads//s.groups,1)
  if attention=='sdpa':att=F.scaled_dot_product_attention(q,k,z,attn_mask=~blocked)
  else:
   scores=torch.baddbmm(torch.empty(B*s.heads,seq,seq),q.reshape(B*s.heads,seq,D),k.reshape(B*s.heads,seq,D).transpose(1,2),beta=0.,alpha=1/math.sqrt(D)).reshape(B,s.heads,seq,seq)
   probs=scores.masked_fill(blocked,-10000.).softmax(-1)
   att=probs@z
  att=att.transpose(1,2).reshape(B,seq,s.hidden)
  value=value+linear(att,converted[p+'self_attention.linear_proj.weight'],kind=lin)
  v=rms(value,converted[p+'pre_mlp_layernorm.weight'],norm)
  if packed:
   gate,up=linear(v,converted[p+'mlp.linear_fc1.weight'],kind=lin).chunk(2,-1)
  else:
   gate=linear(v,state[a+'mlp.gate_proj.weight'],kind=lin);up=linear(v,state[a+'mlp.up_proj.weight'],kind=lin)
  value=value+linear(F.silu(gate)*up,converted[p+'mlp.linear_fc2.weight'],kind=lin)
  layers.append(stats(value[valid],reference[i][valid]))
 value=rms(value,converted['decoder.final_layernorm.weight'],norm)
 logits=linear(value,converted['output_layer.weight'],kind=lin)
 if return_logits:return logits
 return {'layers':layers,'logits':stats(logits[valid],ref[valid])}

report={'kind':'CPU numerical diagnosis; not actual Megatron execution','torch':str(torch.__version__),
        'model':str(model_dir.resolve()),'source_sha256':{name:file_digest(model_dir/name) for name in ['config.json',*weight_files]},'cases_sha256':file_digest(args.cases),'features_sha256':file_digest(args.features),'dtype':'fp32','transformers':transformers.__version__,'data_fingerprint':source.fingerprint,'indices':indices,'shape':list(x.shape),
        'hf_sdpa_vs_eager':stats(eager[valid],ref[valid]),'variants':{}}
with torch.no_grad():
 p='decoder.layers.0.';a='model.layers.0.'
 v=rms(x,converted[p+'input_layernorm.weight'],'hf')
 w=converted[p+'self_attention.linear_qkv.weight'].float()
 b=converted[p+'self_attention.linear_qkv.bias'].float()
 fused=F.linear(v,w,b);unfused=F.linear(v,w)+b
 core=linear(v,w,b,kind='core')
 separate=[F.linear(v,state[a+f'self_attn.{k}_proj.weight'].float(),state[a+f'self_attn.{k}_proj.bias'].float()).movedim(-1,0) for k in ('q','k','v')]
 separate=pack_qkv(*separate,s).movedim(0,-1)
 report['first_block_operations']={'qkv_layout_only':stats(fused,separate),
     'qkv_separate_bias_add':stats(unfused,fused),
     'qkv_sequence_first_vs_batch_first':stats(core,unfused)}
 print('FIRST_BLOCK',report['first_block_operations'],flush=True)
for name,kwargs in [('hf_math',dict(packed=False)),('packed_only',{}),('explicit_attention',dict(attention='explicit')),
                    ('core_linear',dict(lin='core')),('native_rms',dict(norm='native')),
                    ('core_form',dict(attention='explicit',lin='core',norm='native'))]:
 start=time.time()
 with torch.no_grad():report['variants'][name]=run(**kwargs)
 print(name,report['variants'][name]['logits'],'seconds',time.time()-start,flush=True)

labels=torch.cat([torch.full(prompt.shape[:2],-100,dtype=torch.long),batch['labels']],1)[:,1:]
original_x=x.detach().clone()
initial_translator={k:v.detach().clone() for k,v in m.translator.state_dict().items()}
def translator_update(upstream):
 m.translator.load_state_dict(initial_translator)
 opt=torch.optim.AdamW(m.translator.parameters(),lr=1e-3,betas=(.9,.999),weight_decay=.01)
 opt.zero_grad(set_to_none=True)
 m._region_prompt(batch).backward(upstream)
 grads=torch.cat([p.grad.flatten().detach().clone() for p in m.translator.parameters()])
 torch.nn.utils.clip_grad_norm_(m.translator.parameters(),1.)
 opt.step()
 updated=torch.cat([p.detach().flatten().clone() for p in m.translator.parameters()])
 return grads,updated

report['backward']={}
base=None
for name,kwargs in [('hf_reference',None),('packed_only',{}),('explicit_attention',dict(attention='explicit')),
                    ('core_linear',dict(lin='core')),('core_form',dict(attention='explicit',lin='core',norm='native'))]:
 x=original_x.clone().requires_grad_(True)
 logits=hf(inputs_embeds=x,attention_mask=mask,use_cache=False).logits if kwargs is None else run(**kwargs,return_logits=True)
 loss=F.cross_entropy(logits[:,:-1].float().transpose(1,2),labels,ignore_index=-100)
 loss.backward()
 upstream=x.grad[:,:prompt.shape[1]].detach().clone()
 grads,updated=translator_update(upstream)
 if base is None:base=(loss.detach(),upstream,grads,updated)
 loss_ref,prompt_ref,grad_ref,updated_ref=base
 flips=(grads*grad_ref)<0
 result={'loss':float(loss.detach()),'loss_abs_diff':float((loss.detach()-loss_ref).abs()),
         'prompt_grad':stats(upstream,prompt_ref),'translator_grad':stats(grads,grad_ref),
         'updated_translator':stats(updated,updated_ref),
         'gradient_cosine':float(F.cosine_similarity(grads.double(),grad_ref.double(),dim=0)),
         'reference_gradient_l2':float(torch.linalg.vector_norm(grad_ref.double())),
         'gradient_sign_flip_fraction':float(flips.float().mean()),
         'max_reference_grad_on_flips':float(grad_ref[flips].abs().max()) if flips.any() else 0.}
 report['backward'][name]=result
 print('BACKWARD',name,result,flush=True)
 del logits,loss,x
 gc.collect()
# fp64 oracle 区分计算式误差和 fp32 数值误差，保留为后续可选检查，不默认增加内存。
out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(report,indent=2));print('REPORT',out,flush=True)
