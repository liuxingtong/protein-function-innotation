"""独立案例测试：从已有提示 checkpoint 生成完整问答记录，不做训练。"""
import argparse,json,time
from pathlib import Path
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
try:
 from .prompt_experiment import PromptTranslator,mismatched_indices
except ImportError:
 from prompt_experiment import PromptTranslator,mismatched_indices

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--sample-dir',required=True);a=p.parse_args()
 root=Path(a.root);sample=Path(a.sample_dir);out=root/'results/independent-cases-2026-11-20';out.mkdir(parents=True,exist_ok=True)
 cases=json.loads((sample/'cases.json').read_text());features=torch.load(sample/'features.pt',weights_only=True)
 source=root/'experiment-2026-11-20';tokenizer=AutoTokenizer.from_pretrained(source/'Qwen2.5-0.5B');tokenizer.pad_token=tokenizer.eos_token
 model=AutoModelForCausalLM.from_pretrained(source/'Qwen2.5-0.5B',torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval();model.requires_grad_(False)
 z=torch.stack([features[c['protein_id']][c['region_positions']].mean(0) for c in cases]).cuda()
 swaps=mismatched_indices([c['protein_id'] for c in cases],[c['text'] for c in cases],20261120)
 records=[]
 with torch.no_grad():
  for seed in [11,22,33]:
   translator=PromptTranslator(z.shape[-1],model.config.hidden_size,4).cuda().eval()
   ckpt=torch.load(root/f'results/generation-2026-11-20/correct-{seed}.pt',weights_only=True,map_location='cuda');translator.load_state_dict(ckpt['translator'])
   for i,c in enumerate(cases):
    instruction=tokenizer.encode(c['question_to_model'],add_special_tokens=False)
    target=tokenizer.encode(c['text'],add_special_tokens=False)+[tokenizer.eos_token_id]
    ids=torch.tensor([instruction+target],device='cuda');emb=model.get_input_embeddings()(ids)
    label=torch.tensor([[-100]*(4+len(instruction))+target],device='cuda')
    record={**c,'seed':seed,'reference_answer':c['text'],'mismatch_protein_id':cases[swaps[i]]['protein_id'],'answers':{}}
    for cond in ['correct','shuffled','zero']:
     j=swaps[i] if cond=='shuffled' else i
     prompt=translator(z[j:j+1]).to(emb.dtype)
     if cond=='zero':prompt=prompt*0
     inputs=torch.cat([prompt,emb],1)
     logits=model(inputs_embeds=inputs,attention_mask=torch.ones(inputs.shape[:2],device='cuda'),use_cache=False).logits
     loss=F.cross_entropy(logits[:,:-1].float().transpose(1,2),label[:,1:],ignore_index=-100,reduction='sum')
     prefix=torch.cat([prompt,emb[:,:len(instruction)]],1)
     pred=model.generate(inputs_embeds=prefix,attention_mask=torch.ones(prefix.shape[:2],device='cuda',dtype=torch.long),max_new_tokens=64,do_sample=False,pad_token_id=tokenizer.eos_token_id,eos_token_id=tokenizer.eos_token_id)
     answer=tokenizer.decode(pred[0],skip_special_tokens=True)
     record['answers'][cond]={'answer':answer,'target_token_nll':loss.item()/len(target),'target_token_count':len(target),'exact_match':answer.strip()==c['text'].strip()}
    records.append(record)
    print('CASE_RESULT',json.dumps(record,ensure_ascii=False),flush=True)
    (out/'qa-results.json').write_text(json.dumps({'audit':json.loads((sample/'audit.json').read_text()),'decoding':{'do_sample':False,'max_new_tokens':64},'records':records},ensure_ascii=False,indent=2))
 print('EVALUATION_COMPLETE',len(records),str(out),flush=True)
if __name__=='__main__':main()
