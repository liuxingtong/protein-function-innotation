"""把逐条实际回答转成可阅读问答报告；精确匹配只表示字面匹配。"""
import argparse,json,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('log');p.add_argument('--out',required=True);a=p.parse_args()
records=[]
for line in Path(a.log).read_text().splitlines():
 if 'CASE_RESULT {' in line:records.append(json.loads(line.split('CASE_RESULT ')[1]))
assert len(records)==144,f'Expected 48 cases × 3 seeds, got {len(records)}'
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
(out/'qa-results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
summary=[]
for kind in ['all','active_site','binding_site','motif','site']:
 group=[r for r in records if kind=='all' or r['feature_type']==kind]
 for cond in ['correct','shuffled','zero']:
  byseed=[]
  for seed in [11,22,33]:
   rs=[r for r in group if r['seed']==seed]
   n=sum(r['answers'][cond]['target_token_count'] for r in rs)
   byseed.append(sum(r['answers'][cond]['target_token_nll']*r['answers'][cond]['target_token_count'] for r in rs)/n)
  summary.append({'type':kind,'condition':cond,'nll_mean':statistics.mean(byseed),'nll_std':statistics.stdev(byseed),'exact_match':sum(r['answers'][cond]['exact_match'] for r in group),'answers':len(group)})
(out/'summary.json').write_text(json.dumps(summary,indent=2))
lines=['# 独立抽样问答测试','', '48 条独立蛋白，4 类各12条。三个既有正确提示模型，不进行新训练；每条测试正确、错配与零提示。','',
'| 类别 | 提示条件 | token NLL（3种子均值±标准差） | 字面完全匹配 |','|---|---|---:|---:|']
for x in summary:lines.append(f"| {x['type']} | {x['condition']} | {x['nll_mean']:.4f} ± {x['nll_std']:.4f} | {x['exact_match']}/{x['answers']} |")
lines+=['','NLL 衡量参考答案在模型下的损失，越低越好；字面完全匹配不等价于生物学正确率。样本按功能类型均衡抽样，不代表全库自然分布。排除了上一轮蛋白与完全相同序列，尚未排除同源蛋白。','',
'下面固定展示 seed11 的全部48条，避免只挑答对的案例。三种子的完整432条回答在 qa-results.json。',
'读者问题中列出蛋白和位点，模型实际收到的是固定指令与该区域的连续向量；没有把参考答案输入生成前缀。','']
for i,r in enumerate([r for r in records if r['seed']==11],1):
 lines += [f"## {i}. {r['protein_id']} · {r['feature_type']}",'',f"**问题**：{r['question_for_reader']}",'',f"**参考答案**：{r['reference_answer']}",'',f"**模型回答（正确区域）**：{r['answers']['correct']['answer']}",'',f"**换错蛋白区域后的回答**：{r['answers']['shuffled']['answer']}",'',f"**零提示回答**：{r['answers']['zero']['answer']}",'',f"原始位点：{', '.join(r['source_site_ids'])}；错配来源：{r['mismatch_protein_id']}。",'']
(out/'README.md').write_text('\n'.join(lines))
print(json.dumps([x for x in summary if x['type']=='all'],ensure_ascii=False,indent=2))
