"""冻结 ESM/Qwen，仅训练蛋白提示映射；三组对照不改变数据划分。"""
from __future__ import annotations
# 既支持 python -m pfi.prompt_experiment，也支持在完整源码目录直接运行本文件。
if __package__:
    from .modeling import PromptTranslator, shifted_labels, causal_token_nll
else:
    import sys
    from pathlib import Path as _SourcePath
    sys.path.insert(0, str(_SourcePath(__file__).resolve().parents[1]))
    from pfi.modeling import PromptTranslator, shifted_labels, causal_token_nll
import argparse
import json
import random
import time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


def mismatched_indices(proteins, texts, seed):
    """找一个一一对应的错配，排除同蛋白和同描述，避免把正确条件混进对照。"""
    rng = random.Random(seed)
    candidates = [[j for j in range(len(texts)) if proteins[i] != proteins[j] and texts[i] != texts[j]]
                  for i in range(len(texts))]
    for c in candidates:
        rng.shuffle(c)
    matched = {}
    def augment(i, seen):
        for j in candidates[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in matched or augment(matched[j], seen):
                matched[j] = i
                return True
        return False
    for i in sorted(range(len(texts)), key=lambda i: len(candidates[i])):
        if not augment(i, set()):
            raise ValueError('No complete mismatch excluding same protein/text')
    result = [None] * len(texts)
    for j, i in matched.items():
        result[i] = j
    return result






def run(args):
    """同一初始化与抽样顺序下训练 correct/shuffled/zero，并做交叉提示干预评估。"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    cases = json.loads(Path(args.cases).read_text())
    features = torch.load(args.features, map_location='cpu', weights_only=True)
    regions = torch.stack([features[c['protein_id']][c['region_positions']].mean(0) for c in cases]).cuda()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    # 固定中文任务说明；不把目标答案放进提示。
    instruction = tokenizer.encode('请描述该蛋白区域的功能：', add_special_tokens=False)
    rows = [instruction + tokenizer.encode(c['text'], add_special_tokens=False) + [tokenizer.eos_token_id] for c in cases]
    width = max(map(len, rows))
    ids = torch.full((len(rows),width),tokenizer.pad_token_id,device='cuda',dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i,row in enumerate(rows):
        ids[i,:len(row)] = torch.tensor(row,device='cuda'); mask[i,:len(row)] = 1
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                attn_implementation='sdpa').cuda().eval()
    model.requires_grad_(False)
    labels = shifted_labels(ids,mask,args.tokens)
    # 指令也不作为训练目标；标签本身仍包含首个目标 token，前一位置预测它。
    labels[:,args.tokens:args.tokens+len(instruction)] = -100
    with torch.no_grad():
        embeddings = model.get_input_embeddings()(ids)
    attention = torch.cat([torch.ones(len(rows),args.tokens,device='cuda'),mask],1)
    split = {name:[i for i,c in enumerate(cases) if c['split']==name] for name in ['train','validation']}
    maps={}
    for name,ix in split.items():
        mi=mismatched_indices([cases[i]['protein_id'] for i in ix],[cases[i]['text'] for i in ix],919)
        maps[name]={i:ix[j] for i,j in zip(ix,mi)}
    def calculate(translator,ix,condition,split_name):
        source = [maps[split_name][i] for i in ix] if condition=='shuffled' else ix
        prompt=translator(regions[source])
        if condition=='zero':prompt=prompt*0
        logits=model(inputs_embeds=torch.cat([prompt.to(embeddings.dtype),embeddings[ix]],1),
                     attention_mask=attention[ix],use_cache=False).logits
        return causal_token_nll(logits, labels[ix])
    records=[]
    for seed in args.seeds:
        for variant in ['correct','shuffled','zero']:
            torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            translator=PromptTranslator(regions.shape[-1],model.config.hidden_size,args.tokens).cuda()
            optimizer=torch.optim.AdamW(translator.parameters(),lr=args.lr)
            sampler=random.Random(seed+10000); trace=[]; start=time.monotonic()
            for step in range(args.steps):
                ix=sampler.choices(split['train'],k=args.batch_size)
                total,count=calculate(translator,ix,variant,'train');loss=total.sum()/count.sum()
                optimizer.zero_grad(set_to_none=True);loss.backward()
                if step==0 and variant!='zero':
                    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in translator.parameters())
                nn.utils.clip_grad_norm_(translator.parameters(),1.0);optimizer.step()
                if step==0 or (step+1)%50==0:
                    trace.append({'update':step+1,'loss':float(loss.detach())})
                    print('TRAIN',seed,variant,step+1,float(loss.detach()),flush=True)
            record={'seed':seed,'variant':variant,'trace':trace,'seconds':time.monotonic()-start,'validation':{}}
            with torch.no_grad():
                for condition in ['correct','shuffled','zero']:
                    per=[];counts=[]
                    for offset in range(0,len(split['validation']),args.batch_size):
                        ix=split['validation'][offset:offset+args.batch_size]
                        total,count=calculate(translator,ix,condition,'validation')
                        per.extend(total.cpu().tolist());counts.extend(count.cpu().tolist())
                    record['validation'][condition]={'token_nll':sum(per)/sum(counts),'case_nll':[a/b for a,b in zip(per,counts)]}
                examples=[]
                for i in split['validation'][:6]:
                    item={'protein_id':cases[i]['protein_id'],'target':cases[i]['text']}
                    for condition in ['correct','shuffled','zero']:
                        j=maps['validation'][i] if condition=='shuffled' else i
                        prompt=translator(regions[j:j+1]).to(embeddings.dtype)
                        if condition=='zero':prompt=prompt*0
                        prefix=torch.cat([prompt,embeddings[i:i+1,:len(instruction)]],1)
                        generated=model.generate(inputs_embeds=prefix,attention_mask=torch.ones(prefix.shape[:2],device='cuda',dtype=torch.long),
                              max_new_tokens=48,do_sample=False,pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
                        item[condition]=tokenizer.decode(generated[0],skip_special_tokens=True)
                    examples.append(item)
                record['examples']=examples
            assert all(p.grad is None for p in model.parameters())
            torch.save({'translator':translator.state_dict(),'optimizer':optimizer.state_dict(),'seed':seed,'variant':variant},out/f'{variant}-{seed}.pt')
            records.append(record)
            result={'config':vars(args),'runtime':{'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),'model':model.config.to_dict()},
                    'split':split,'mismatch':maps,'records':records}
            (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
            print('RESULT',json.dumps(record,ensure_ascii=False),flush=True)
    print('RESULT_FILE',out/'results.json',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',default='Qwen/Qwen2.5-0.5B')
    parser.add_argument('--cases',required=True);parser.add_argument('--features',required=True);parser.add_argument('--out',required=True)
    parser.add_argument('--steps',type=int,default=300);parser.add_argument('--tokens',type=int,default=4)
    parser.add_argument('--batch-size',type=int,default=8);parser.add_argument('--lr',type=float,default=1e-3)
    parser.add_argument('--seeds',type=int,nargs='+',default=[11,22,33])
    run(parser.parse_args())

if __name__=='__main__':main()
