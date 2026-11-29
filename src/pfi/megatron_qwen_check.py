"""GPU 验收真实 Qwen：先 HF，再 Core TP1，最后 TP2；此模块离线不执行 GPU。

只训练 Translator，不把 torch DDP 套在 TP 模型上。检查点仅用于同一验证运行
恢复 Translator/AdamW；不是完整 Megatron 分布式重分片检查点。
"""
import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist

from .config import Config
from .qwen_conversion import QwenSpec
from .qwen_convert_cli import load_hf_weights
from .shared_data import CachedPromptData,file_digest
from .modeling import SharedProteinLLM
from .modeling import build_megatron_qwen


def compare(actual,reference,atol,rtol,criterion='allclose',outlier_fraction=1e-4,
            max_relative_l2=1e-4):
    """先检查形状和有限性，再逐项比较；容差与判据都由命令明确给出。

    criterion='allclose'：逐元素 allclose，任何单点超过 atol+rtol*|ref| 即失败。
        适合小张量（loss、向量）；对 300 万元素的 logits 会被个别离群点主导。
    criterion='statistical'：要求 RMS 相对 L2 与离群比例同时达标，衡量整体是否
        是同一个函数；单点极值仍记录在 max_abs 里供审阅。
    """
    report={}
    keys=('valid_logits','loss','prompt_grad','translator_grad','updated_translator')
    # 全位置 logits 只作诊断参考，不参与判定
    extra=('all_logits',)
    for key in keys:
        a,b=actual[key],reference[key]
        if isinstance(a,dict):
            if set(a)!=set(b):
                raise ValueError(f'{key} 参数名不同')
            pairs=[(name,a[name],b[name]) for name in a]
        else:
            pairs=[(key,a,b)]
        max_error=0.;allclose_ok=True
        count=failed=0
        error_energy=reference_energy=actual_energy=dot=0.
        for name,x,y in pairs:
            if x.shape!=y.shape or not torch.isfinite(x).all() or not torch.isfinite(y).all():
                raise ValueError(f'{key}/{name} 形状或数值异常')
            max_error=max(max_error,float((x.float()-y.float()).abs().max()))
            allclose_ok=allclose_ok and torch.allclose(x.float(),y.float(),atol=atol,rtol=rtol)
            # 只扩充诊断指标，不修改原 allclose 判据。大向量统计用 fp64，避免
            # fp32 norm 的累计误差让“向量与自身的 cosine”都显著超过 1。
            u,v=x.double(),y.double()
            delta=u-v
            count+=u.numel()
            failed+=int((delta.abs()>(atol+rtol*v.abs())).sum())
            error_energy+=float(delta.square().sum())
            reference_energy+=float(v.square().sum())
            actual_energy+=float(u.square().sum())
            dot+=float((u*v).sum())
        relative_l2=math.sqrt(error_energy/max(reference_energy,1e-60))
        failed_fraction=failed/max(1,count)
        if criterion=='statistical':
            passed=(failed_fraction<=outlier_fraction and relative_l2<=max_relative_l2)
        else:
            passed=allclose_ok
        report[key]={'max_abs':max_error,'passed':passed,'criterion':criterion,
                     'allclose_passed':allclose_ok,
                     'compared_elements':count,
                     'failed_elements':failed,'failed_fraction':failed_fraction,
                     'rms_error':math.sqrt(error_energy/max(1,count)),
                     'relative_l2':relative_l2,
                     'cosine':min(1.,max(-1.,dot/math.sqrt(actual_energy*reference_energy)))
                         if actual_energy and reference_energy else None}
    return report


def step_and_restore(model,batch,path):
    """从共享 LLM 的原 annotate() 路径取 logits 和提示梯度，做一次 AdamW 更新。"""
    model.train()
    captured={}
    def prompt_hook(module,args,output):
        output.retain_grad()
        captured['prompt']=output
    def logits_hook(module,args,output):
        captured['logits']=output.logits
    handles=[model.translator.register_forward_hook(prompt_hook),model.llm.register_forward_hook(logits_hook)]
    optimizer=torch.optim.AdamW(model.translator.parameters(),lr=1e-3,betas=(.9,.999),weight_decay=.01)
    optimizer.zero_grad(set_to_none=True)
    try:
        out=model(batch)
        loss=out['nll_sum'].sum()/out['nll_count'].sum()
        if not torch.isfinite(loss):
            raise FloatingPointError('损失非有限值')
        loss.backward()
        prompt=captured['prompt']
        if prompt.grad is None or not prompt.grad.abs().sum():
            raise RuntimeError('没有蛋白提示梯度')
        full_mask=torch.cat([torch.ones(prompt.shape[:2],device=prompt.device,dtype=torch.bool),
                             batch['attention_mask'].bool()],1)
        # 只有答案位（labels != -100）参与训练和评估；提示位与 padding 位的 logits
        # 没有监督含义，且对 attention 实现差异最敏感，不能用来判定迁移正确性。
        supervised=batch['labels']!=-100
        valid=torch.cat([torch.zeros(prompt.shape[:2],device=prompt.device,dtype=torch.bool),
                         supervised],1)
        result={'valid_logits':captured['logits'].detach()[valid].float().cpu(),
                'all_logits':captured['logits'].detach()[full_mask].float().cpu(),
                'loss':loss.detach().float().cpu(),'prompt_grad':prompt.grad.detach().float().cpu(),
                'translator_grad':{n:p.grad.detach().cpu().clone() for n,p in model.translator.named_parameters()}}
        if any(p.grad is not None for p in model.llm.parameters()):
            raise RuntimeError('Qwen 应保持冻结，却出现参数梯度')
    finally:
        for handle in handles:
            handle.remove()
    torch.nn.utils.clip_grad_norm_(model.translator.parameters(),1.)
    optimizer.step()
    result['updated_translator']={n:p.detach().cpu().clone() for n,p in model.translator.named_parameters()}
    torch.save({'translator':model.translator.state_dict(),'optimizer':optimizer.state_dict()},path)
    with torch.no_grad():
        before=model(batch)['nll_sum'].detach().clone()
        for p in model.translator.parameters():
            p.add_(.5)
    saved=torch.load(path,map_location='cpu',weights_only=True)
    # 故意破坏所有 AdamW slot；只恢复参数而漏恢复优化器时，新检查会失败。
    for slots in optimizer.state.values():
        for value in slots.values():
            if torch.is_tensor(value):
                value.add_(1)
    model.translator.load_state_dict(saved['translator'])
    optimizer.load_state_dict(saved['optimizer'])
    restored=optimizer.state_dict()
    result['optimizer_restore_max_abs']=max(
        float((value.detach().cpu()-saved['optimizer']['state'][index][name]).abs().max())
        for index,slots in restored['state'].items() for name,value in slots.items()
        if torch.is_tensor(value))
    with torch.no_grad():
        result['restore_max_abs']=float((model(batch)['nll_sum']-before).abs().max())
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine',choices=['hf','megatron'],required=True)
    parser.add_argument('--model',required=True)
    parser.add_argument('--cases',required=True)
    parser.add_argument('--features',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--reference')
    parser.add_argument('--dtype',choices=['fp32','bf16'],default='fp32')
    parser.add_argument('--seed',type=int,default=11)
    parser.add_argument('--tokens',type=int,default=4)
    parser.add_argument('--batch-size',type=int,default=2)
    parser.add_argument('--atol',type=float,default=1e-4)
    parser.add_argument('--rtol',type=float,default=1e-3)
    # H200 支持 TF32；是否启用由软件配置决定，两条路径必须显式用同一模式。
    parser.add_argument('--allow-precision-mismatch',action='store_true',
                        help='跨精度对照专用：允许参考件的 dtype 不同，其余身份字段仍须一致')
    parser.add_argument('--criterion',choices=['allclose','statistical'],default='allclose',
                        help='allclose=逐元素严格；statistical=整体 RMS 相对误差+离群比例（大张量用）')
    parser.add_argument('--outlier-fraction',type=float,default=1e-4)
    parser.add_argument('--max-relative-l2',type=float,default=1e-4)
    parser.add_argument('--tf32',choices=['on','off'],default='off',
                        help='fp32 matmul 是否启用 TF32；默认 off，与 HF 参考一致')
    args=parser.parse_args(argv)
    if args.atol<0 or args.rtol<0 or args.batch_size<1 or args.tokens<1:
        parser.error('容差必须非负，batch-size/tokens 必须为正数')
    if not torch.cuda.is_available():
        raise RuntimeError('这是 GPU 验收入口；离线请运行 qwen_convert_cli 和 pytest')
    from transformers import AutoConfig,AutoTokenizer,AutoModelForCausalLM
    local_rank=int(os.environ.get('LOCAL_RANK',0));torch.cuda.set_device(local_rank)
    device=torch.device('cuda',local_rank)
    # 固定精度模式以便复现；关 TF32 不代表不同线性/attention 路径逐位一致。
    allow_tf32=args.tf32=='on'
    torch.backends.cuda.matmul.allow_tf32=allow_tf32
    torch.backends.cudnn.allow_tf32=allow_tf32
    print('PRECISION tf32',args.tf32,'matmul.allow_tf32',torch.backends.cuda.matmul.allow_tf32,flush=True)
    outdir=Path(args.out);outdir.mkdir(parents=True,exist_ok=True)
    rank=0;world=int(os.environ.get('WORLD_SIZE',1));owns=False
    dtype=torch.float32 if args.dtype=='fp32' else torch.bfloat16
    parallel=None
    try:
        if args.engine=='megatron':
            if dist.is_initialized():
                raise RuntimeError('验收入口需要自己管理进程组')
            dist.init_process_group('nccl');owns=True
            rank=dist.get_rank();world=dist.get_world_size()
            from megatron.core import parallel_state
            from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
            parallel=parallel_state
            parallel.initialize_model_parallel(tensor_model_parallel_size=world,pipeline_model_parallel_size=1)
            model_parallel_cuda_manual_seed(1234)
            if not args.reference:
                raise ValueError('Core 检查必须指定 --reference，不能只跑一次就宣称对齐')
        elif world!=1:
            raise ValueError('HF 参考仅启动一个进程')
        config=AutoConfig.from_pretrained(args.model,local_files_only=True)
        spec=QwenSpec.from_config(config)
        state,weight_files=load_hf_weights(args.model)
        if args.engine=='hf':
            llm=AutoModelForCausalLM.from_config(config,attn_implementation='sdpa').to(device=device,dtype=dtype)
            payload=dict(state)
            if spec.tied and 'lm_head.weight' not in payload:
                payload['lm_head.weight']=state['model.embed_tokens.weight']
            llm.load_state_dict(payload,strict=True)
            audit={'weight_match_max_abs':0.,'kind':'HF reference'}
        else:
            llm,audit=build_megatron_qwen(state,spec,world,rank,dtype)
        del state
        if args.engine=='hf':
            del payload
        cfg=Config();cfg.data.cases_json=args.cases;cfg.data.cached_features=args.features
        cfg.data.max_text_tokens=512;cfg.data.max_residues=spec.max_positions
        tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
        data=CachedPromptData(cfg,tokenizer)
        indices=[i for i,row in enumerate(data.rows) if row['split']=='train'][:args.batch_size]
        batch={k:v.to(device) if torch.is_tensor(v) else v for k,v in data.collate(indices).items()}
        identity={'model_sha256':{name:file_digest(Path(args.model)/name) for name in ['config.json',*weight_files]},
                  'data_fingerprint':data.fingerprint,'indices':indices,'dtype':args.dtype,
                  'seed':args.seed,'tokens':args.tokens,'tf32':args.tf32}
        model=SharedProteinLLM(llm,data.source_dim,tokens=args.tokens,seed=args.seed,prompt_fp32=True).to(device)
        result=step_and_restore(model,batch,outdir/f'{args.engine}-tp{world}-rank{rank}-checkpoint.pt')
        report={'engine':args.engine,'tp':world,'rank':rank,'identity':identity,'audit':audit,
                'restore_max_abs':result['restore_max_abs'],'torch':str(torch.__version__),
                'optimizer_restore_max_abs':result['optimizer_restore_max_abs'],
                'gpu':torch.cuda.get_device_name(device),'atol':args.atol,'rtol':args.rtol,
                'precision':{'tf32_requested':args.tf32,
                             'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
                             'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32}}
        passed=(result['restore_max_abs']==0 and result['optimizer_restore_max_abs']==0
                and audit['weight_match_max_abs']==0)
        if args.reference:
            ref=torch.load(args.reference,map_location='cpu',weights_only=True)
            ref_identity,my_identity=ref['identity'],identity
            if args.allow_precision_mismatch:
                # 跨精度对照：dtype 本来就是被比较的变量，只核对其余身份字段。
                ref_identity={k:v for k,v in ref_identity.items() if k!='dtype'}
                my_identity={k:v for k,v in my_identity.items() if k!='dtype'}
            if ref_identity!=my_identity:
                raise ValueError('参考运行的模型/输入/精度/种子不一致')
            report['comparison']=compare(result,ref,args.atol,args.rtol,
                criterion=args.criterion,outlier_fraction=args.outlier_fraction,
                max_relative_l2=args.max_relative_l2)
            passed=passed and all(x['passed'] for x in report['comparison'].values())
        if world>1:
            # 只检查复制 Translator 的一致性，不再对其梯度求和。
            flat=torch.cat([g.flatten() for g in result['translator_grad'].values()]).to(device)
            peers=[torch.empty_like(flat) for _ in range(world)]
            dist.all_gather(peers,flat)
            report['replicated_gradient_max_abs']=max(float((x-flat).abs().max()) for x in peers)
            passed=passed and all(torch.allclose(x,flat,atol=args.atol,rtol=args.rtol) for x in peers)
        report['passed']=bool(passed)
        artifact={**result,'identity':identity}
        torch.save(artifact,outdir/f'{args.engine}-tp{world}-rank{rank}.pt')
        (outdir/f'{args.engine}-tp{world}-rank{rank}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print(json.dumps(report,ensure_ascii=False),flush=True)
        if not passed:
            raise AssertionError('数值验收失败，请查看对应 JSON；不要自动放宽容差')
    finally:
        if parallel is not None and parallel.model_parallel_is_initialized():
            parallel.destroy_model_parallel()
        if owns and dist.is_initialized():
            dist.destroy_process_group()


if __name__=='__main__':
    main()
