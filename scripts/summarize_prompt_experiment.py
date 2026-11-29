"""读取实际结果，生成训练条件×验证干预表和按蛋白聚合的配对差值。"""
import argparse
import json
import random
import statistics
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('results');p.add_argument('--cases',required=True);p.add_argument('--out',required=True)
a=p.parse_args();r=json.loads(Path(a.results).read_text());cases=json.loads(Path(a.cases).read_text())
records=r['records'];assert len(records)==9,'Expected 3 variants × 3 seeds'
lines=['# 生成提示对照：实际结果','', '验证 token NLL，越低越好；数字为三个种子的均值 ± 样本标准差。','',
       '| 训练时的提示 | 验证正确提示 | 验证错配提示 | 验证零提示 |','|---|---:|---:|---:|']
summary={}
for variant in ['correct','shuffled','zero']:
 row=[];summary[variant]={}
 for cond in ['correct','shuffled','zero']:
  values=[x['validation'][cond]['token_nll'] for x in records if x['variant']==variant]
  mean,std=statistics.mean(values),statistics.stdev(values)
  summary[variant][cond]={'mean':mean,'std':std,'values':values};row.append(f'{mean:.4f} ± {std:.4f}')
 lines.append('| '+variant+' | '+' | '.join(row)+' |')
# 先按验证蛋白平均案例损失，再平均种子，bootstrap 只重采样蛋白，避免把同蛋白案例当独立样本。
val=r['split']['validation'];groups={}
correct=[x for x in records if x['variant']=='correct']
for pos,i in enumerate(val):
 delta=statistics.mean(x['validation']['shuffled']['case_nll'][pos]-x['validation']['correct']['case_nll'][pos] for x in correct)
 groups.setdefault(cases[i]['protein_id'],[]).append(delta)
effects=[statistics.mean(x) for x in groups.values()];rng=random.Random(1234)
boot=sorted(statistics.mean(rng.choices(effects,k=len(effects))) for _ in range(10000))
summary['paired_protein_effect']={'meaning':'wrong minus correct NLL; positive supports correct conditioning',
 'mean':statistics.mean(effects),'bootstrap95':[boot[250],boot[9749]],'protein_effects':dict(zip(groups,effects))}
lines+=['',f'正确训练模型：错配减正确提示的蛋白平均 NLL 差值为 {statistics.mean(effects):.4f}，蛋白重采样 95% 区间 [{boot[250]:.4f}, {boot[9749]:.4f}]。',
        '正值表示正确提示更好；区间仅反映这 9 条验证蛋白的重采样变化，不代表正式泛化保证。','',
        '自由生成样例见 generation-examples.json；训练过程见 generation-results.json。']
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
(out/'generation-summary.md').write_text('\n'.join(lines))
(out/'generation-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
(out/'generation-examples.json').write_text(json.dumps([{'seed':x['seed'],'variant':x['variant'],'examples':x['examples']} for x in records],ensure_ascii=False,indent=2))
print('\n'.join(lines))
