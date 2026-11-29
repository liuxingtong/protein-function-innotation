"""用已知答案验证评估口径，不需要 GPU。"""
import pytest
from pfi.evaluation import localization_metrics, aggregate_localization, paired_comparison, write_review_csv


def test_localization_ignores_unknown_and_reports_misses():
    result = localization_metrics([.9,.8,.9,.2], [1,0,0,1], [1,1,0,1])
    assert (result['tp'], result['fp'], result['fn']) == (1,1,1)
    assert result['f1'] == .5
    total = aggregate_localization([result, localization_metrics([.1], [1], [1])])
    assert total['recall'] == pytest.approx(1/3)
    assert total['macro_f1'] == .25


def test_empty_and_invalid_localization():
    assert localization_metrics([.1], [1], [1])['precision'] == 0
    assert localization_metrics([.1], [1], [0])['f1'] is None
    for probs, target, mask in [([float('nan')],[1],[1]), ([1.2],[1],[1]), ([.2],[1,0],[1])]:
        with pytest.raises(ValueError): localization_metrics(probs,target,mask)


def test_pairs_use_common_complete_seeds_only():
    a={'runs':[{'seed':11,'complete':True,'token_nll':2.}, {'seed':22,'complete':True,'token_nll':3.}]}
    b={'runs':[{'seed':11,'complete':True,'token_nll':1.5}, {'seed':22,'complete':False,'token_nll':1.}]}
    result=paired_comparison(a,b)
    assert result['paired_seeds']==[11]
    assert result['mean_delta_b_minus_a']==-.5
    assert result['unpaired_seeds']==[22]
    with pytest.raises(ValueError): paired_comparison(a, {'runs':b['runs']*2})
    assert paired_comparison({'runs':[]},{'runs':[]})['mean_delta_b_minus_a'] is None


def test_review_csv_preserves_text_and_leaves_judgment_blank(tmp_path):
    import csv
    path=tmp_path/'review.csv'
    write_review_csv([{'protein_id':'p','region_positions':[1,4], 'reference':'binds, metal',
                      'answer':'a\nb','token_nll':2.}],path)
    rows=list(csv.DictReader(path.open()))
    assert rows[0]['answer']=='a\nb'
    assert rows[0]['semantic_correct']==''
    assert rows[0]['reference']=='binds, metal'


def test_localization_checkpoint_exports_masked_metrics_and_review(tmp_path):
    import importlib.util
    import json
    from pathlib import Path
    from test_shared_data import fixture, tokenizer
    from test_shared_llm import backbone
    from pfi.infra.trainer import Trainer
    cfg=fixture(tmp_path)
    rows=json.loads(Path(cfg.data.cases_json).read_text())
    for row in rows:
        row['region_positions']=[0]
        row['negative_positions']=[1]
    Path(cfg.data.cases_json).write_text(json.dumps(rows))
    model_dir=tmp_path/'model'
    backbone().save_pretrained(model_dir)
    tokenizer().save_pretrained(model_dir)
    cfg.model.decoder_name=str(model_dir)
    cfg.train.recipe='shared_llm'
    cfg.train.device='cpu'
    cfg.train.bf16=False
    cfg.train.steps=1
    cfg.train.log_every=cfg.train.eval_every=1
    cfg.train.ckpt_dir=str(tmp_path/'run')
    cfg.loss.localize_weight=1
    cfg.loss.contrastive_weight=0
    Trainer(cfg).fit()
    spec=importlib.util.spec_from_file_location('eval_loc',Path(__file__).resolve().parents[1]/'scripts/evaluate_shared_cases.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output=tmp_path/'qa.json'
    module.evaluate_cases(cfg,tmp_path/'run/last.pt',output)
    report=json.loads(output.read_text())
    assert report['localization']['evaluated_residues']==4
    for row in report['records']:
        assert row['localization_evaluated_positions']==[0,1]
        assert row['localization_metrics']['evaluated_residues']==2
    assert output.with_suffix('.review.csv').exists()
