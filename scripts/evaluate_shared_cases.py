"""从统一检查点导出验证案例：参考答案、自由生成和每例 token NLL。"""
import argparse
import json
from pathlib import Path

import torch

from pfi.config import Config
from pfi.infra.backends import resolve_backend
from pfi.infra.trainer import move_batch
from pfi.shared_recipe import build_recipe
from pfi.shared_data import region_control_index
from pfi.evaluation import localization_metrics, aggregate_localization, write_review_csv


def evaluate_cases(cfg, checkpoint, output, region_controls=False):
    """默认导出原 validation 的全部案例；不重新训练，不把参考答案用于自由生成。"""
    backend = resolve_backend(cfg.train.backend, cfg.train.device)
    try:
        backend.setup()
        if backend.world != 1:
            raise ValueError('案例导出使用单进程，避免重复写结果')
        model, objective, builder = build_recipe(cfg, backend.device)
        bundle = builder(cfg)
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if saved['data_fingerprint'] != bundle.fingerprint:
            raise ValueError('案例导出数据与训练检查点不一致')
        model.load_state_dict(saved['model'])
        model = model.to(backend.device).eval()
        source = builder.__self__
        records = []
        with torch.no_grad():
            for i in bundle.split['validation']:
                batch = move_batch(source.collate([i]), backend.device)
                result = model(batch)
                generated = model.generate_annotation(batch,
                    pad_token_id=source.tokenizer.pad_token_id,
                    eos_token_id=source.tokenizer.eos_token_id)
                row = source.rows[i]
                record = {'protein_id':row['protein_id'], 'region_positions':row['region_positions'],
                          'reference':row['text'],
                          'answer':source.tokenizer.decode(generated[0], skip_special_tokens=True),
                          'token_nll':float(result['nll_sum'].sum()/result['nll_count'].sum())}
                if model.region_pooling == 'attention':
                    _, weights = model.region_pooler(batch['features'],
                        batch['region_mask'].bool() & batch['feature_mask'].bool(), return_weights=True)
                    record['region_attention'] = [
                        {'position':p, 'weight':float(weights[0,p])} for p in row['region_positions']]
                if region_controls:
                    partner = region_control_index(source.rows, i)
                    record['region_control'] = {'available': partner is not None}
                    if partner is not None:
                        alternate = move_batch(source.collate([partner]), backend.device)
                        control = dict(batch)
                        # 均值基线读 region_features，注意力分支读 region_mask；两者一起换，
                        # 蛋白、指令、原目标文本都不换，避免把“换文字”误算成区域敏感性。
                        control['region_mask'] = alternate['region_mask']
                        control['region_features'] = alternate['region_features']
                        alt_result = model(control)
                        alt_generated = model.generate_annotation(control,
                            pad_token_id=source.tokenizer.pad_token_id,
                            eos_token_id=source.tokenizer.eos_token_id)
                        record['region_control'].update({
                            'region_positions': source.rows[partner]['region_positions'],
                            'control_reference': source.rows[partner]['text'],
                            'original_target_token_nll': float(alt_result['nll_sum'].sum()/alt_result['nll_count'].sum()),
                            'answer': source.tokenizer.decode(alt_generated[0], skip_special_tokens=True)})
                if 'loc_logits' in result:
                    length = int(batch['feature_mask'][0].sum())
                    record['localization_probabilities'] = result['loc_logits'][0,:length].sigmoid().float().cpu().tolist()
                    # 只在有监督的真实残基上评分；未标注位置不当作负例。
                    valid = batch['supervision_mask'][0,:length].bool() & batch['feature_mask'][0,:length].bool()
                    record['localization_metrics'] = localization_metrics(
                        record['localization_probabilities'],
                        batch['region_mask'][0,:length].cpu().tolist(), valid.cpu().tolist())
                    record['localization_evaluated_positions'] = valid.nonzero().flatten().cpu().tolist()
                records.append(record)
        report = {'checkpoint':str(checkpoint),'records':records}
        localized = [r['localization_metrics'] for r in records if 'localization_metrics' in r]
        if localized:
            report['localization'] = aggregate_localization(localized)
        Path(output).write_text(json.dumps(report,ensure_ascii=False,indent=2))
        write_review_csv(records, Path(output).with_suffix('.review.csv'))
    finally:
        backend.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--region-controls',action='store_true',help='同蛋白更换不重叠区域的对照')
    args = parser.parse_args()
    evaluate_cases(Config.load(args.config),args.checkpoint,args.out,args.region_controls)


if __name__ == '__main__':
    main()
