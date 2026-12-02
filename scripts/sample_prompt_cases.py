"""从完整 protein_1m 抽样独立蛋白；不按文件开头取样。"""
import hashlib,json,random
from collections import defaultdict,Counter
from pathlib import Path
from pfa.protein1m import iter_records,semantic_text
from pfa.data import ProteinSample
from pfa.experiments import cache_features
root=Path('/Users/edy/Documents/GitHub/danbai/data/protein_1m')
out=Path('runs/prompt-independent-2026-11-20');out.mkdir(parents=True,exist_ok=True)
old=json.loads(Path('docs/experiments/2026-11-19-grounding/selected-cases.json').read_text());excluded={c['protein_id'] for c in old}
proteins={r['protein_id']:r for r in iter_records(root/'proteins')}
excluded_seq={proteins[p]['sequence'] for p in excluded}
eligible={p:r for p,r in proteins.items() if p not in excluded and r['sequence'] not in excluded_seq and len(r['sequence'])<=512}
# 保留每蛋白的同功能集合，避免一条位点注释被三个任务重复计数。
groups=defaultdict(lambda:defaultdict(list))
for row in iter_records(root/'sites'):
 if row['protein_id'] in eligible:groups[row['protein_id']][semantic_text(row)].append(row)
bytype=defaultdict(list)
for pid,g in groups.items():
 for text,rows in g.items():
  typ=rows[0].get('feature_type','unknown');bytype[typ].append((pid,text,rows))
print('TYPES',{k:len(v) for k,v in bytype.items()},flush=True)
selected=[];seen=set();seen_seq=set()
for typ,items in sorted(bytype.items()):
 items.sort(key=lambda v:hashlib.sha256(('20261120|'+v[0]+'|'+v[1]).encode()).hexdigest())
 count=0
 for pid,text,rows in items:
  seq=eligible[pid]['sequence']
  if pid in seen or seq in seen_seq:continue
  pos=sorted({p-1 for r in rows for p in r['residues']})
  if not pos or not all(0<=p<len(seq) for p in pos):raise ValueError(pid)
  positions=[p+1 for p in pos]
  question='请描述该蛋白区域的功能：'
  selected.append({'protein_id':pid,'sequence':seq,'sequence_length':len(seq),'protein_name':eligible[pid].get('protein_name'),'organism':eligible[pid].get('organism'),
    'feature_type':typ,'text':text,'region_positions':pos,'positions_1based':positions,'question_to_model':question,
    'question_for_reader':f'蛋白 {pid}，指定残基位置（从1开始）{positions}。这个区域有什么功能？',
    'source_site_ids':[r['site_id'] for r in rows],'evidence':[r.get('evidence',{}) for r in rows]})
  seen.add(pid);seen_seq.add(seq);count+=1
  if count==12:break
(out/'cases.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2))
samples=[ProteinSample(protein_id=c['protein_id'],sequence=c['sequence'],start=c['region_positions'][0],end=c['region_positions'][-1]+1,text=c['text'],region_positions=tuple(c['region_positions'])) for c in selected]
features=cache_features(samples,'runs/models/esm2_t6_8M_UR50D','cpu',out)
import torch
torch.save(features,out/'features.pt')
audit={'dataset':str(root),'manifest':json.loads((root/'manifest.json').read_text()),'sampling':'SHA256 order per feature type; up to 12 unique proteins per type; seed string 20261120','excluded_previous_proteins':len(excluded),'cases':len(selected),'types':dict(Counter(c['feature_type'] for c in selected)),'max_residues':512,'sequence_exact_duplicates_excluded':True,'homology_split':False}
(out/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
print('SAMPLED',len(selected),audit['types'],flush=True)
