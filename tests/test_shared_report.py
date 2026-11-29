"""汇总工具须读取最终验证，不把训练损失误当成复现结果。"""
import importlib.util
import json
from pathlib import Path


def test_summary_compares_final_validation_for_each_seed(tmp_path):
    spec = importlib.util.spec_from_file_location('shared_report', Path(__file__).resolve().parents[1]/'scripts'/'summarize_shared_recipe.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    run = tmp_path/'seed11'
    run.mkdir()
    (run/'metrics.jsonl').write_text('\n'.join(json.dumps(x) for x in [
        {'event':'train','step':300,'token_nll':.1},
        {'event':'eval','step':300,'token_nll':2.3}]))
    (run/'manifest.json').write_text(json.dumps({'config':{'train':{'seed':11, 'steps':300},
        'model':{'lora_rank':0},'loss':{'localize_weight':0,'contrastive_weight':0}},
        'split':{'train':[0,1],'validation':[2]},'model_provenance':{}}))
    old = tmp_path/'old.json'
    old.write_text(json.dumps({'records':[{'seed':11,'variant':'correct','validation':{'correct':{'token_nll':2.2}}}]}))
    summary = module.summarize(tmp_path, old)
    assert summary['runs'][0]['token_nll'] == 2.3
    assert abs(summary['runs'][0]['delta_vs_old_correct']-.1) < 1e-8
