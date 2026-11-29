"""对已逐条阅读的144次正确提示回答记录语义判定；按参考覆盖度判断，不扩展生物学事实。"""
import json
from collections import Counter
from pathlib import Path
root=Path('docs/experiments/2026-11-20-independent-qa')
records=json.loads((root/'qa-results.json').read_text())
# 索引固定对应保存的 seed11/22/33 各48例；这些是逐条审阅结论，不是关键词自动判分。
full_extra={54:'“功能位点：催化活性”覆盖参考“催化活性位点”的核心含义。'}
partial={1:'识别质子供体，但参考还包含受体角色。',8:'识别质子受体，但参考还包含供体角色。',97:'识别催化活性位点，缺少质子供体/受体角色。',98:'识别催化活性位点，缺少开环步骤。',100:'识别催化活性位点，缺少酰基硫酯中间体。',101:'识别参与催化，但缺少质子供体角色。',138:'识别催化功能，未表达该位置对催化活性的重要性。'}
judged=[]
for i,r in enumerate(records):
 exact=r['answers']['correct']['exact_match']
 if exact:category,reason='accurate','完整覆盖参考答案；文字也一致。'
 elif i in full_extra:category,reason='accurate',full_extra[i]
 elif i in partial:category,reason='partial',partial[i]
 else:
  category='unsupported_or_wrong'
  reason='未覆盖参考指定的核心功能/配体/motif，或给出参考无法支持的具体作用；不能据此确认答案正确。'
 judged.append({'index':i,'seed':r['seed'],'protein_id':r['protein_id'],'feature_type':r['feature_type'],'reference':r['reference_answer'],'answer':r['answers']['correct']['answer'],'category':category,'reason':reason})
counts=Counter(r['category'] for r in judged)
(root/'semantic-judgements.json').write_text(json.dumps({'scope':'144 correct-prompt responses; 48 proteins × 3 seeds','judge':'assistant qualitative review against supplied annotation, not independent expert/ontology validation','criteria':{'accurate':'核心具体含义完整、无参考不支持的新主张','partial':'核心作用部分正确但缺少关键细节，不能计为完整正确','unsupported_or_wrong':'与参考不符、含编造或证据不足；不等于证明所有附加说法在生物学上均为假'},'counts':dict(counts),'records':judged},ensure_ascii=False,indent=2))
lines=['# 语义判定：正确提示回答','',f'逐条审阅144次回答：完整准确 {counts["accurate"]}/144（{counts["accurate"]/144:.1%}）；部分准确 {counts["partial"]}/144；其余 {counts["unsupported_or_wrong"]}/144。完整或部分合计18/144（12.5%），部分不能计为完整正确。', '', '语义准确比字面匹配多1例。根据提供的参考注释评估覆盖度；未独立检索文献，不属于生物学专家认证。对参考未支持的更具体配体，不因为可能有关联就判对。','', '| 种子 | 完整准确 | 部分准确 | 其余 |','|---|---:|---:|---:|']
for seed in [11,22,33]:
 c=Counter(x['category'] for x in judged if x['seed']==seed);lines.append(f'| {seed} | {c["accurate"]} | {c["partial"]} | {c["unsupported_or_wrong"]} |')
lines+=['','逐条判定与理由见 semantic-judgements.json。']
(root/'semantic-review.md').write_text('\n'.join(lines))
print(counts)
