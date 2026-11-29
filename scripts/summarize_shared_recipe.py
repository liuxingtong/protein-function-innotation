"""从每个 seed 的最终验证日志汇总真实 token NLL，并对齐旧 correct 基线。"""
import argparse
import json
from pathlib import Path
import statistics


def summarize(root, old_results):
    """训练记录不参与汇总；未达到计划终点的运行标为 incomplete。"""
    old = json.loads(Path(old_results).read_text())
    references = {r['seed']:r['validation']['correct']['token_nll']
                  for r in old['records'] if r['variant']=='correct'}
    runs = []
    for directory in sorted(Path(root).glob('seed*')):
        metrics, manifest = directory/'metrics.jsonl', directory/'manifest.json'
        if not metrics.exists() or not manifest.exists():
            continue
        info = json.loads(manifest.read_text())
        reports = [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
        evaluations = [r for r in reports if r['event']=='eval' and 'token_nll' in r]
        if not evaluations:
            continue
        final = max(evaluations, key=lambda r:r['step'])
        cfg = info['config']
        seed = cfg['train']['seed']
        complete = final['step']==cfg['train']['steps']
        baseline = (cfg['model']['lora_rank']==0 and cfg['loss']['localize_weight']==0
                    and cfg['loss']['contrastive_weight']==0
                    and cfg['model'].get('shared_pooler_kind','mean')=='mean')
        entry = {'seed':seed,'step':final['step'],'complete':complete,
                 'token_nll':final['token_nll'],'lora_rank':cfg['model']['lora_rank'],
                 'localize_weight':cfg['loss']['localize_weight'],
                 'contrastive_weight':cfg['loss']['contrastive_weight'],
                 'directory':str(directory)}
        entry['pooling'] = cfg['model'].get('shared_pooler_kind','mean')
        qa = directory/'qa-cases.json'
        if qa.exists():
            case_report = json.loads(qa.read_text())
            cases = case_report['records']
            if 'localization' in case_report:
                entry['localization'] = case_report['localization']
            controlled = [c for c in cases if c.get('region_control',{}).get('available')]
            entry['region_control_cases'] = len(controlled)
            if controlled:
                entry['mean_control_nll_increase'] = statistics.mean(
                    c['region_control']['original_target_token_nll']-c['token_nll'] for c in controlled)
                entry['control_answer_changed_fraction'] = statistics.mean(
                    c['answer'].strip()!=c['region_control']['answer'].strip() for c in controlled)
        if complete and baseline and seed in references:
            entry['old_correct_token_nll'] = references[seed]
            entry['delta_vs_old_correct'] = final['token_nll']-references[seed]
        runs.append(entry)
    values = [r['token_nll'] for r in runs if r['complete']]
    return {'runs':runs, 'completed_seeds':len(values),
            'mean_token_nll':statistics.mean(values) if values else None,
            'std_token_nll':statistics.pstdev(values) if values else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', required=True)
    parser.add_argument('--old-results', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    result = summarize(args.runs, args.old_results)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
