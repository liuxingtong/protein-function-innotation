"""GPU 实验：显式蛋白提示输入，TP1/TP2 数值、梯度、更新及恢复对齐。"""
import argparse
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn import functional as F


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    args=parser.parse_args(argv);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK',0)))
    dist.init_process_group('nccl')
    rank,world=dist.get_rank(),dist.get_world_size()
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.enums import AttnBackend
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=world,pipeline_model_parallel_size=1)
    model_parallel_cuda_manual_seed(1234)
    cfg=TransformerConfig(num_layers=2,hidden_size=64,num_attention_heads=4,num_query_groups=4,
        ffn_hidden_size=128,hidden_dropout=0.0,attention_dropout=0.0,
        params_dtype=torch.float32,pipeline_dtype=torch.float32,
        attention_backend=AttnBackend.local,normalization='LayerNorm',
        masked_softmax_fusion=False,bias_activation_fusion=False,bias_dropout_fusion=False)
    model=GPTModel(config=cfg,transformer_layer_spec=get_gpt_layer_local_spec(),vocab_size=128,
        max_sequence_length=32,position_embedding_type='rope',parallel_output=False,
        share_embeddings_and_output_weights=False).cuda().train()
    # 完整权重来自 TP1，TP2 按参数自己的分片元数据切分，避免随机初始化差异。
    def shard(full,p):
        if not getattr(p,'tensor_model_parallel',False):return full
        dim=getattr(p,'partition_dim');stride=getattr(p,'partition_stride',1)
        size=p.shape[dim]//stride
        chunks=torch.split(full,size,dim=dim)
        return torch.cat(chunks[rank::world],dim=dim)
    if world==1:
        torch.save({k:v.detach().cpu() for k,v in model.named_parameters()},out/'initial.pt')
    else:
        initial=torch.load(out/'initial.pt',weights_only=True)
        with torch.no_grad():
            for k,p in model.named_parameters():p.copy_(shard(initial[k],p))
    torch.manual_seed(777)
    # 模拟已缓存的蛋白提示与文字向量；提示为叶子张量，检查上游可收到梯度。
    prompt=torch.randn(2,2,64,device='cuda',requires_grad=True)
    text=torch.randn(6,2,64,device='cuda')
    target=torch.randint(0,128,(2,6),device='cuda')
    position=torch.arange(8,device='cuda').expand(2,-1)
    mask=torch.triu(torch.ones(8,8,device='cuda',dtype=torch.bool),diagonal=1)[None,None]
    optimizer=torch.optim.SGD(model.parameters(),lr=.01)
    def forward():
        return model(input_ids=None,position_ids=position,attention_mask=mask,
                     decoder_input=torch.cat([prompt,text],0))
    logits=forward()
    loss=F.cross_entropy(logits[:,2:].float().reshape(-1,128),target.reshape(-1))
    loss.backward()
    assert prompt.grad is not None and prompt.grad.abs().sum()>0
    grads={k:p.grad.detach().cpu().clone() for k,p in model.named_parameters() if p.grad is not None}
    optimizer.step()
    updated={k:p.detach().cpu().clone() for k,p in model.named_parameters()}
    # 各 rank 存普通本地 checkpoint：验证恢复，不声称已实现分布式重分片 checkpoint。
    path=out/f'checkpoint-tp{world}-rank{rank}.pt'
    torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict()},path)
    with torch.no_grad():before=forward().detach()
    with torch.no_grad():
        for p in model.parameters():p.add_(.5)
    checkpoint=torch.load(path,weights_only=True)
    model.load_state_dict(checkpoint['model']);optimizer.load_state_dict(checkpoint['optimizer'])
    with torch.no_grad():restore=(forward()-before).abs().max().item()
    result={'tp':world,'rank':rank,'loss':loss.item(),'restore_max_abs':restore,'prompt_grad_norm':prompt.grad.norm().item()}
    if world==1:
        torch.save({'logits':logits.detach().cpu(),'loss':loss.detach().cpu(),
            'prompt_grad':prompt.grad.cpu(),'grads':grads,'updated':updated},out/'reference.pt')
    else:
        ref=torch.load(out/'reference.pt',weights_only=True)
        result['logits_max_abs']=(logits.detach().cpu()-ref['logits']).abs().max().item()
        result['loss_abs']=abs(loss.item()-ref['loss'].item())
        result['prompt_grad_max_abs']=(prompt.grad.cpu()-ref['prompt_grad']).abs().max().item()
        result['parameter_grad_max_abs']=max((g-shard(ref['grads'][k],dict(model.named_parameters())[k])).abs().max().item() for k,g in grads.items())
        result['updated_parameter_max_abs']=max((p-shard(ref['updated'][k],dict(model.named_parameters())[k])).abs().max().item() for k,p in updated.items())
        for key in ['logits_max_abs','loss_abs','prompt_grad_max_abs','parameter_grad_max_abs','updated_parameter_max_abs']:
            assert result[key]<1e-4,(key,result)
    assert restore==0,result
    (out/f'result-tp{world}-rank{rank}.json').write_text(json.dumps(result,indent=2))
    print('PARITY_RESULT',json.dumps(result),flush=True)
    dist.barrier();parallel_state.destroy_model_parallel();dist.destroy_process_group()

if __name__=='__main__':main()
