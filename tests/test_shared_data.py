"""固定 split、真实 tokenizer 编号和缓存 ESM 的统一数据入口。"""
import json
import random

import pytest
import torch
pytest.importorskip('transformers')
pytest.importorskip('tokenizers')
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from pfi.config import Config


def tokenizer():
    core = Tokenizer(models.WordLevel({'[UNK]':0, '[EOS]':1, 'zinc':2, 'ion':3, 'calcium':4}, unk_token='[UNK]'))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=core, unk_token='[UNK]', eos_token='[EOS]', pad_token='[EOS]')


def fixture(tmp_path):
    cfg = Config()
    cfg.data.num_workers = 0
    cfg.data.batch_size = 2
    cfg.data.cases_json = str(tmp_path/'cases.json')
    cfg.data.cached_features = str(tmp_path/'features.pt')
    cfg.train.steps = 3
    cfg.train.seed = 11
    cfg.train.sampling = 'replacement'
    rows = [{'protein_id': pid, 'region_positions': [i], 'negative_positions': [4],
             'text': text, 'split': split}
            for pid, split in [('a', 'train'), ('b', 'validation')]
            for i, text in enumerate(('zinc ion', 'calcium'))]
    (tmp_path/'cases.json').write_text(json.dumps(rows))
    torch.save({'a':torch.randn(5,8), 'b':torch.randn(6,8)}, tmp_path/'features.pt')
    return cfg


def test_cached_loader_preserves_split_and_old_replacement_sequence(tmp_path):
    from pfi.shared_data import CachedPromptData
    cfg = fixture(tmp_path)
    data = CachedPromptData(cfg, tokenizer()).build(cfg, 0, 1)
    stream = [pid for b in data.train_loader for pid in b['text_keys']]
    expected = random.Random(10011).choices(['zinc ion', 'calcium'], k=6)
    assert stream == expected
    val = next(iter(data.val_loader))
    assert val['protein_ids'] == ['b', 'b']
    assert val['labels'][0, 0] == -100  # 指令不计入目标。
    assert (val['labels'][0] != -100).sum() == 3  # 两个答案 token + EOS。
    assert val['supervision_mask'][0].tolist() == [True, False, False, False, True, False]


def test_cached_data_rejects_leaked_protein_and_invalid_positions(tmp_path):
    from pfi.shared_data import CachedPromptData
    cfg = fixture(tmp_path)
    path = tmp_path/'cases.json'
    rows = json.loads(path.read_text())
    rows[-1]['protein_id'] = 'a'
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match='跨'):
        CachedPromptData(cfg, tokenizer())
    rows[-1]['protein_id'] = 'b'
    rows[0]['region_positions'] = [99]
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match='位置'):
        CachedPromptData(cfg, tokenizer())


def test_feature_changes_change_resume_fingerprint(tmp_path):
    from pfi.shared_data import CachedPromptData
    cfg = fixture(tmp_path)
    first = CachedPromptData(cfg, tokenizer()).build(cfg, 0, 1)
    features = torch.load(cfg.data.cached_features, weights_only=True)
    features['a'][0,0] += 1
    torch.save(features, cfg.data.cached_features)
    second = CachedPromptData(cfg, tokenizer()).build(cfg, 0, 1)
    assert first.fingerprint != second.fingerprint


def test_shared_recipe_trains_and_resumes_through_unified_trainer(tmp_path):
    from test_shared_llm import backbone
    from pfi.shared_data import CachedPromptData
    from pfi.shared_llm import SharedProteinLLM, SharedObjective
    from pfi.infra.trainer import Trainer
    cfg = fixture(tmp_path)
    cfg.train.recipe = 'shared_llm'
    cfg.train.device = 'cpu'
    cfg.train.bf16 = False
    cfg.train.grad_accum = 2
    cfg.train.lr_schedule = 'constant'
    cfg.train.decay_1d = True
    cfg.train.eval_every = cfg.train.save_every = cfg.train.log_every = 1
    cfg.train.ckpt_dir = str(tmp_path/'full')
    cfg.loss.localize_weight = cfg.loss.contrastive_weight = 0
    source = CachedPromptData(cfg, tokenizer())

    def trainer():
        return Trainer(cfg, SharedProteinLLM(backbone(), 8, tokens=2, seed=11),
                       SharedObjective(cfg.loss), data_builder=source.build)

    trainer().fit()
    cfg.train.ckpt_dir = str(tmp_path/'resumed')
    trainer().fit(max_updates=1)
    cfg.train.resume = str(tmp_path/'resumed'/'last.pt')
    trainer().fit()
    a = torch.load(tmp_path/'full'/'last.pt', weights_only=True)
    b = torch.load(tmp_path/'resumed'/'last.pt', weights_only=True)
    for key in a['model']:
        torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)
    log = [json.loads(line) for line in (tmp_path/'full'/'metrics.jsonl').read_text().splitlines()]
    assert all('token_nll' in r for r in log)
    assert [r['lr'] for r in log if r['event']=='train'] == [cfg.train.lr]*3


def test_shared_recipe_cli_runs_offline_with_saved_small_qwen(tmp_path):
    from test_shared_llm import backbone
    from pfi.cli import main
    import yaml
    cfg = fixture(tmp_path)
    model_dir = tmp_path/'model'
    backbone().save_pretrained(model_dir)
    tokenizer().save_pretrained(model_dir)
    cfg.model.decoder_name = str(model_dir)
    cfg.model.prompt_tokens = 2
    cfg.train.recipe = 'shared_llm'
    cfg.train.steps = 1
    cfg.train.device = 'cpu'
    cfg.train.bf16 = False
    cfg.train.ckpt_dir = str(tmp_path/'output')
    cfg.train.log_every = cfg.train.eval_every = 1
    cfg.loss.localize_weight = cfg.loss.contrastive_weight = 0
    path = tmp_path/'config.yaml'
    path.write_text(yaml.safe_dump(cfg.to_dict()))
    assert main(['train', '--config', str(path)]) == 0
    assert (tmp_path/'output'/'last.pt').exists()
    manifest = json.loads((tmp_path/'output'/'manifest.json').read_text())
    assert manifest['split']['train'] == [0, 1]
    assert manifest['model_provenance']['backbone'] == str(model_dir)
    # 用同一个软件测试检查点导出自由生成案例，检测训练和推理入口是否接得上。
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('evaluate_shared_cases',
        Path(__file__).resolve().parents[1]/'scripts'/'evaluate_shared_cases.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = tmp_path/'qa.json'
    module.evaluate_cases(cfg, tmp_path/'output'/'last.pt', output)
    cases = json.loads(output.read_text())['records']
    assert len(cases) == 2
    assert {c['protein_id'] for c in cases} == {'b'}


def test_replacement_sampler_replicates_across_tp_ranks():
    """TP 各 rank 必须看同一批数据；DP 下才按 rank 切开。"""
    from pfi.shared_data import ReplacementSampler, ReplicatedSampler

    # TP：world=2 但数据副本数=1，两个 rank 的顺序必须逐项相同。
    base = ReplacementSampler(size=118, draws=8, seed=11, rank=0, world=1)
    ranks = [list(ReplicatedSampler(base)) for _ in range(2)]
    assert ranks[0] == ranks[1] and len(ranks[0]) == 8

    # DP：两个 rank 各拿不同样本，拼起来长度是 2*draws。
    a = list(ReplacementSampler(size=118, draws=8, seed=11, rank=0, world=2))
    b = list(ReplacementSampler(size=118, draws=8, seed=11, rank=1, world=2))
    assert len(a) == len(b) == 8
    assert a != b
    merged = sorted(list(ReplacementSampler(size=118, draws=8, seed=11, rank=0, world=1)) +
                    list(ReplacementSampler(size=118, draws=8, seed=11, rank=1, world=1)))
    assert len(merged) == 16


def test_build_accepts_data_parallel_size_and_replicates_for_tp():
    """build() 的 dp 参数要在不改动 DP 行为的前提下，让 TP 各 rank 看到同一批。"""
    import torch
    from pfi.shared_data import CachedPromptData
    import pathlib, tempfile
    with tempfile.TemporaryDirectory() as tmp:
        cfg = fixture(pathlib.Path(tmp))
        cfg.train.sampling = 'replacement'
        cfg.train.steps = 2
        cfg.data.batch_size = 2
        d0 = CachedPromptData(cfg, tokenizer()).build(cfg, 0, 2, data_parallel_size=1)
        d1 = CachedPromptData(cfg, tokenizer()).build(cfg, 1, 2, data_parallel_size=1)
        b0 = [torch.tensor(b['input_ids'].shape) for b in d0.train_loader]
        b1 = [torch.tensor(b['input_ids'].shape) for b in d1.train_loader]
        assert torch.equal(torch.stack(b0), torch.stack(b1))
        # DP 下两 rank 仍各拿各的，长度之和 = world*draws
        e0 = CachedPromptData(cfg, tokenizer()).build(cfg, 0, 2)
        e1 = CachedPromptData(cfg, tokenizer()).build(cfg, 1, 2)
        assert len(e0.train_loader) + len(e1.train_loader) == len(d0.train_loader) * 2
