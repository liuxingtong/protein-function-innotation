"""区域注意力只读取选定残基，实验变化不能偷偷进入原均值基线。"""
import pytest
import torch


def test_zero_initialized_attention_is_masked_mean_and_ignores_outside():
    from pfi.modeling import AttentionRegionPooler
    pool=AttentionRegionPooler(2)
    features=torch.tensor([[[2.,0.],[0.,2.],[999.,999.]]])
    mask=torch.tensor([[True,True,False]])
    output,weights=pool(features,mask,return_weights=True)
    torch.testing.assert_close(output,torch.tensor([[1.,1.]]))
    assert weights.tolist()==[[.5,.5,0.]]
    features[0,2]=torch.tensor([-500.,400.])
    torch.testing.assert_close(pool(features,mask),output)
    with pytest.raises(ValueError,match='区域'):
        pool(features,torch.zeros_like(mask))


def test_attention_can_distinguish_equal_mean_regions_after_learning_scores():
    from pfi.modeling import AttentionRegionPooler
    pool=AttentionRegionPooler(2)
    with torch.no_grad():pool.score.weight[0,0]=1.
    features=torch.tensor([[[2.,0.],[0.,2.]],[[1.,1.],[1.,1.]]])
    assert torch.equal(features[0].mean(0),features[1].mean(0))
    result=pool(features,torch.ones(2,2,dtype=torch.bool))
    assert not torch.allclose(result[0],result[1])


def test_shared_attention_uses_residues_not_cached_mean_and_receives_gradients():
    pytest.importorskip('transformers')
    from test_shared_llm import backbone,batch
    from pfi.modeling import SharedProteinLLM,SharedObjective
    from pfi.config import LossConfig
    mean=SharedProteinLLM(backbone(),8,tokens=4,seed=11)
    att=SharedProteinLLM(backbone(),8,tokens=4,seed=11,region_pooling='attention')
    for k,v in mean.translator.state_dict().items():
        torch.testing.assert_close(v,att.translator.state_dict()[k],rtol=0,atol=0)
    assert not any(n.startswith('region_pooler') for n in mean.state_dict())
    data=batch();data['region_mask'][:,:2]=1
    data['region_features']=torch.full((2,8),float('nan')) # 注意力路径必须绕过缓存均值。
    first=att._region_prompt(data)
    data['features'][:,2:]+=1000 # 区域外变化不能影响提示。
    torch.testing.assert_close(att._region_prompt(data),first)
    loss,_=SharedObjective(LossConfig(localize_weight=0,contrastive_weight=0))(att(data),data)
    loss.backward()
    assert att.region_pooler.score.weight.grad.abs().sum()>0
    assert all(p.grad is None for p in att.llm.parameters())
    assert all(n.startswith(('translator.','region_pooler.')) for n,p in att.named_parameters() if p.requires_grad)
    data['region_mask']=torch.tensor([[0.,0,1,0,0],[0.,0,1,0,0]])
    assert not torch.allclose(att._region_prompt(data),first)


def test_shared_localization_remains_independent_of_region_labels():
    pytest.importorskip('transformers')
    from test_shared_llm import backbone,batch
    from pfi.modeling import SharedProteinLLM
    model=SharedProteinLLM(backbone(),8,tokens=4,seed=11,region_pooling='attention',localization=True).eval()
    data=batch();first=model.localize(data)['loc_logits']
    data.pop('region_mask');data.pop('supervision_mask')
    torch.testing.assert_close(model.localize(data)['loc_logits'],first,rtol=0,atol=0)


def test_region_control_is_same_protein_disjoint_and_same_split():
    from pfi.shared_data import region_control_index
    rows=[{'protein_id':'p','text':'zinc','split':'validation','region_positions':[0,1]},
          {'protein_id':'q','text':'calcium','split':'validation','region_positions':[2]},
          {'protein_id':'p','text':'calcium','split':'validation','region_positions':[1,2]},
          {'protein_id':'p','text':'calcium','split':'train','region_positions':[3]},
          {'protein_id':'p','text':'zinc','split':'validation','region_positions':[3]},
          {'protein_id':'p','text':'calcium','split':'validation','region_positions':[3]}]
    assert region_control_index(rows,0)==5
    assert region_control_index(rows[:5],0) is None


def test_attention_report_is_not_labeled_old_frozen_baseline(tmp_path):
    import importlib.util,json
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'scripts/summarize_shared_recipe.py'
    spec=importlib.util.spec_from_file_location('pool_report',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    run=tmp_path/'seed11';run.mkdir()
    (run/'manifest.json').write_text(json.dumps({'config':{'train':{'seed':11,'steps':300},
       'model':{'lora_rank':0,'shared_pooler_kind':'attention'},
       'loss':{'localize_weight':0,'contrastive_weight':0}}}))
    (run/'metrics.jsonl').write_text(json.dumps({'event':'eval','step':300,'token_nll':2.3}))
    (run/'qa-cases.json').write_text(json.dumps({'records':[{'token_nll':1.,'answer':'zinc',
       'region_control':{'available':True,'original_target_token_nll':1.5,'answer':'calcium'}}]}))
    old=tmp_path/'old.json';old.write_text(json.dumps({'records':[{'seed':11,'variant':'correct',
       'validation':{'correct':{'token_nll':2.2}}}]}))
    result=module.summarize(tmp_path,old)['runs'][0]
    assert 'delta_vs_old_correct' not in result
    assert result['pooling']=='attention'
    assert result['region_control_cases']==1
    assert result['mean_control_nll_increase']==.5


def test_attention_recipe_checkpoint_and_region_case_export(tmp_path):
    pytest.importorskip('transformers')
    import json,importlib.util
    from pathlib import Path
    from test_shared_data import fixture,tokenizer
    from test_shared_llm import backbone
    from pfi.infra.trainer import Trainer
    cfg=fixture(tmp_path)
    rows=json.loads(Path(cfg.data.cases_json).read_text())
    for i,row in enumerate(rows):row['region_positions']=[0,1] if i%2==0 else [2,3]
    Path(cfg.data.cases_json).write_text(json.dumps(rows))
    model_dir=tmp_path/'model';backbone().save_pretrained(model_dir);tokenizer().save_pretrained(model_dir)
    cfg.model.decoder_name=str(model_dir);cfg.model.shared_pooler_kind='attention';cfg.model.prompt_tokens=4
    cfg.train.recipe='shared_llm';cfg.train.device='cpu';cfg.train.bf16=False;cfg.train.steps=2
    cfg.train.ckpt_dir=str(tmp_path/'output');cfg.train.log_every=cfg.train.eval_every=1
    cfg.loss.localize_weight=cfg.loss.contrastive_weight=0
    Trainer(cfg).fit()
    path=tmp_path/'output/last.pt';saved=torch.load(path,weights_only=True)
    assert saved['model']['region_pooler.score.weight'].abs().sum()>0
    spec=importlib.util.spec_from_file_location('pool_cases',Path(__file__).resolve().parents[1]/'scripts/evaluate_shared_cases.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    output=tmp_path/'cases-out.json'
    module.evaluate_cases(cfg,path,output,region_controls=True)
    records=json.loads(output.read_text())['records']
    assert len(records)==2
    for r in records:
        assert len(r['region_attention'])==2
        assert abs(sum(p['weight'] for p in r['region_attention'])-1)<1e-6
        assert [p['position'] for p in r['region_attention']]==r['region_positions']
        assert r['region_control']['available']
        assert set(r['region_positions']).isdisjoint(r['region_control']['region_positions'])
        assert r['region_control']['control_reference']!=r['reference']
