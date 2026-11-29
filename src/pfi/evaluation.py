"""评估工具：只读模型输出，计算分数；这里不定义模型或训练损失。"""
import csv
import json
import math
import statistics


def _scores(tp, fp, fn):
    """precision=找对/找到；recall=找对/应找到；分母为零时记 0。"""
    return {'precision': tp/(tp+fp) if tp+fp else 0.,
            'recall': tp/(tp+fn) if tp+fn else 0.,
            'f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.}


def localization_metrics(probabilities, target, mask, threshold=.5):
    """三份等长列表表示预测概率、正确位置、可评估位置；未知位置不算负例。"""
    if not (len(probabilities)==len(target)==len(mask)):
        raise ValueError('定位概率、标签、掩码必须等长')
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('阈值必须在 [0,1]')
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities):
        raise ValueError('定位概率必须是 [0,1] 内的有限数')
    if any(t not in (0,1) for t in target) or any(m not in (0,1) for m in mask):
        raise ValueError('标签和掩码必须为 0 或 1')
    valid = [(p >= threshold, bool(t)) for p,t,m in zip(probabilities,target,mask) if m]
    tp=sum(p and t for p,t in valid)
    fp=sum(p and not t for p,t in valid)
    fn=sum(not p and t for p,t in valid)
    return {'threshold':threshold,'evaluated_residues':len(valid),'tp':tp,'fp':fp,'fn':fn,
            **(_scores(tp,fp,fn) if valid else dict.fromkeys(('precision','recall','f1')))}


def aggregate_localization(records):
    """micro 先累加残基计数；macro 则让每个有效案例的 F1 权重相同。"""
    valid=[r for r in records if r['evaluated_residues']]
    if not valid:
        return {'cases':0, 'evaluated_residues':0, 'precision':None,'recall':None,'f1':None,'macro_f1':None}
    if len({r['threshold'] for r in valid}) != 1:
        raise ValueError('不同阈值的定位结果不能直接汇总')
    counts={k:sum(r[k] for r in valid) for k in ('tp','fp','fn')}
    return {'cases':len(valid),'threshold':valid[0]['threshold'],
            'evaluated_residues':sum(r['evaluated_residues'] for r in valid),
            **counts, **_scores(**counts), 'macro_f1':statistics.mean(r['f1'] for r in valid)}


def paired_comparison(a, b):
    """输入两份 summary；只比较双方都已完成的相同 seed，负差表示 B 的 NLL 更低。"""
    indexed=[]
    for report in (a,b):
        rows=report['runs']
        if len({r['seed'] for r in rows}) != len(rows):
            raise ValueError('同组出现重复 seed，请先分开不同实验')
        indexed.append({r['seed']:r for r in rows if r['complete']})
    left,right=indexed
    seeds=sorted(left.keys() & right.keys())
    pairs=[{'seed':s,'a_token_nll':left[s]['token_nll'],'b_token_nll':right[s]['token_nll'],
            'delta_b_minus_a':right[s]['token_nll']-left[s]['token_nll']} for s in seeds]
    return {'paired_seeds':seeds,'unpaired_seeds':sorted(left.keys() ^ right.keys()),'pairs':pairs,
            'mean_delta_b_minus_a':statistics.mean(r['delta_b_minus_a'] for r in pairs) if pairs else None}


def write_review_csv(records, output):
    """保留原答案、参考和区域，留空语义判断；评审者填写 1/0 及理由。"""
    fields=['case_index','protein_id','region_positions','reference','answer','token_nll',
            'ligand_correct','role_correct','semantic_correct','reason']
    with open(output,'w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for i,r in enumerate(records):
            row={k:r.get(k,'') for k in fields}
            row.update(case_index=i,region_positions=json.dumps(r['region_positions']))
            writer.writerow(row)
