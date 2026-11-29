"""训练底座的行为测试：用真实数据对象和小线性模型，不下载模型。"""
import json
from dataclasses import replace

import pytest
import torch
from torch import nn

from pfi.config import Config
from pfi.data import ProteinSample


def samples():
    """六个独立蛋白组；用短序列让测试聚焦训练控制。"""
    return [ProteinSample(str(i), 'ACDEFGHIKLMNPQRSTVWY'[i:i+4], 0, 2, 'bind')
            for i in range(6)]


def config(tmp_path):
    cfg = Config()
    cfg.data.num_workers = 0
    cfg.data.batch_size = 2
    cfg.data.max_residues = 48
    cfg.data.max_text_tokens = 8
    cfg.train.steps = 3
    cfg.train.grad_accum = 2
    cfg.train.warmup_steps = 1
    cfg.train.bf16 = False
    cfg.train.device = 'cpu'
    cfg.train.eval_every = 1
    cfg.train.save_every = 1
    cfg.train.log_every = 1
    cfg.train.val_fraction = .3
    cfg.train.ckpt_dir = str(tmp_path)
    return cfg


class RegressionModel(nn.Module):
    """带随机 dropout 的真模型，用它检测恢复有没有丢随机状态。"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(.2), nn.Linear(1, 1))

    def forward(self, batch):
        return self.net(batch['residue_ids'].float().mean(1, keepdim=True))


def objective(outputs, batch, cfg):
    loss = (outputs - .5).square().mean()
    return loss, {'loss': float(loss.detach())}


def test_split_groups_protein_and_identical_sequence_without_leakage(tmp_path):
    from pfi.infra.data import build_loaders
    rows = samples()
    # 相同 pid 或序列经由中间样本连接，也必须放在同一集合。
    rows += [replace(rows[0], sequence='YYY'), replace(rows[1], sequence='YYY')]
    bundle = build_loaders(rows, config(tmp_path), rank=0, world=1)
    train = [bundle.train_loader.dataset[i] for i in range(len(bundle.train_loader.dataset))]
    val = [bundle.val_loader.dataset[i] for i in range(len(bundle.val_loader.dataset))]
    assert {s.protein_id for s in train}.isdisjoint(s.protein_id for s in val)
    assert {s.sequence for s in train}.isdisjoint(s.sequence for s in val)
    assert len(train) + len(val) == 8


def test_sampler_shards_validation_without_padding_and_advances_epoch(tmp_path):
    from pfi.infra.data import build_loaders
    cfg = config(tmp_path)
    first = build_loaders(samples(), cfg, 0, 2)
    second = build_loaders(samples(), cfg, 1, 2)
    a, b = list(first.val_loader.sampler), list(second.val_loader.sampler)
    assert set(a).isdisjoint(b)
    assert sorted(a+b) == list(range(len(first.val_loader.dataset)))
    before = list(first.train_loader.sampler)
    first.train_loader.sampler.set_epoch(1)
    assert before != list(first.train_loader.sampler)


def test_unknown_or_unimplemented_backend_cannot_silently_use_torch():
    from pfi.infra.backends import resolve_backend, TorchBackend
    from pfi.infra.megatron_backend import MegatronBackend
    for name in ('typo', 'fsdp2'):
        with pytest.raises((ValueError, NotImplementedError)):
            resolve_backend(name)
    # megatron 已有独立后端；配置 'auto' 表示要求 CUDA，显式 cpu 必须被拒绝
    assert isinstance(resolve_backend('megatron'), MegatronBackend)
    with pytest.raises(ValueError):
        resolve_backend('megatron', 'cpu')


def test_training_counts_updates_and_evaluates_with_small_dataset(tmp_path):
    from pfi.infra.trainer import Trainer
    cfg = config(tmp_path)
    cfg.data.batch_size = 100  # 不够一批也要前进。
    result = Trainer(cfg, model=RegressionModel(), objective=objective, dataset=samples()).fit()
    assert result['steps'] == 3
    assert result['micro_steps'] == 6
    reports = [json.loads(line) for line in (tmp_path/'metrics.jsonl').read_text().splitlines()]
    assert [r['step'] for r in reports if r['event']=='eval'] == [1, 2, 3]
    saved = torch.load(tmp_path/'last.pt', weights_only=True)
    assert saved['state']['step'] == 3
    assert saved['optimizer']['state']
    assert not (tmp_path/'last.pt.tmp').exists()


def test_resume_matches_uninterrupted_parameters_optimizer_and_data_position(tmp_path):
    from pfi.infra.trainer import Trainer
    cfg = config(tmp_path/'full')
    torch.manual_seed(10)
    Trainer(cfg, RegressionModel(), objective, samples()).fit()
    full = torch.load(tmp_path/'full'/'last.pt', weights_only=True)
    cfg.train.ckpt_dir = str(tmp_path/'resumed')
    torch.manual_seed(10)
    Trainer(cfg, RegressionModel(), objective, samples()).fit(max_updates=1)
    cfg.train.resume = str(tmp_path/'resumed'/'last.pt')
    Trainer(cfg, RegressionModel(), objective, samples()).fit()
    resumed = torch.load(tmp_path/'resumed'/'last.pt', weights_only=True)
    assert full['state'] == resumed['state']
    for key, tensor in full['model'].items():
        torch.testing.assert_close(tensor, resumed['model'][key], rtol=0, atol=0)
    for key, state in full['optimizer']['state'].items():
        for name, tensor in state.items():
            torch.testing.assert_close(tensor, resumed['optimizer']['state'][key][name], rtol=0, atol=0)


def test_resume_rejects_changed_data_and_training_recipe(tmp_path):
    from pfi.infra.trainer import Trainer
    cfg = config(tmp_path)
    Trainer(cfg, RegressionModel(), objective, samples()).fit(max_updates=1)
    cfg.train.resume = str(tmp_path/'last.pt')
    changed = samples()
    changed[0] = replace(changed[0], text='changed')
    with pytest.raises(ValueError, match='数据'):
        Trainer(cfg, RegressionModel(), objective, changed).fit()
    cfg.train.grad_accum = 3
    with pytest.raises(ValueError, match='配置'):
        Trainer(cfg, RegressionModel(), objective, samples()).fit()


@pytest.mark.parametrize('field,value', [('grad_accum', 0), ('steps', -1), ('log_every', 0)])
def test_invalid_training_configuration_fails_before_training(tmp_path, field, value):
    from pfi.infra.trainer import Trainer
    cfg = config(tmp_path)
    setattr(cfg.train, field, value)
    with pytest.raises(ValueError):
        Trainer(cfg, RegressionModel(), objective, samples()).fit()


def test_empty_or_single_group_validation_rejected(tmp_path):
    from pfi.infra.data import build_loaders
    for data in ([], [samples()[0]]):
        with pytest.raises(ValueError):
            build_loaders(data, config(tmp_path), 0, 1)


def test_real_protein_model_uses_unified_entrypoint(tmp_path):
    from pfi.train import train
    cfg = config(tmp_path)
    cfg.data.synthetic_size = 6
    cfg.train.steps = 1
    cfg.train.grad_accum = 1
    cfg.model.tiny_encoder_dim = 16
    cfg.model.text_dim = 16
    cfg.model.decoder_dim = 16
    cfg.model.localize_dim = 8
    cfg.model.tiny_encoder_layers = 1
    cfg.model.text_layers = 1
    cfg.model.decoder_layers = 1
    result = train(cfg)
    assert result['steps'] == 1
    log = [json.loads(s) for s in (tmp_path/'metrics.jsonl').read_text().splitlines()]
    assert {r['event'] for r in log} == {'train', 'eval'}
    assert {'loss', 'ce', 'ctr', 'loc', 'cycle'} <= set(log[0])


def test_disabled_objectives_do_not_require_their_model_outputs():
    from pfi.losses import compute_loss
    cfg = Config().loss
    cfg.contrastive_weight = 0
    cfg.cycle_weight = 0
    cfg.localize_weight = 0
    logits = torch.randn(2, 4, 256, requires_grad=True)
    loss, stats = compute_loss({'logits': logits}, {'text_ids': torch.ones(2, 4, dtype=torch.long)}, cfg)
    loss.backward()
    assert logits.grad.abs().sum() > 0
    assert stats['ctr'] == stats['loc'] == stats['cycle'] == 0


def test_absolute_jsonl_path_is_usable_by_training_data_layer(tmp_path):
    from pfi.data import build_dataset
    path = tmp_path/'cases.jsonl'
    path.write_text(json.dumps({'protein_id': 'one', 'sequence': 'ACDE',
                               'start': 0, 'end': 2, 'text': 'bind'}) + '\n')
    cfg = Config().data
    cfg.jsonl_glob = str(tmp_path/'*.jsonl')
    assert build_dataset(cfg)[0].protein_id == 'one'


def test_evaluation_does_not_change_training_random_stream(tmp_path):
    from pfi.infra.trainer import Trainer
    cfg = config(tmp_path/'eval')
    torch.manual_seed(10)
    Trainer(cfg, RegressionModel(), objective, samples()).fit()
    cfg.train.ckpt_dir = str(tmp_path/'no-eval')
    cfg.train.eval_every = 0
    torch.manual_seed(10)
    Trainer(cfg, RegressionModel(), objective, samples()).fit()
    a = torch.load(tmp_path/'eval'/'last.pt', weights_only=True)
    b = torch.load(tmp_path/'no-eval'/'last.pt', weights_only=True)
    for key in a['model']:
        torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)


class ScalarModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(()))

    def forward(self, batch):
        return self.weight * batch['residue_ids'].float().mean(1, keepdim=True)


def test_accumulation_weights_short_batch_by_actual_sample_count(tmp_path):
    from pfi.infra.trainer import Trainer
    cfg = config(tmp_path)
    cfg.train.val_fraction = 0
    cfg.train.steps = 1
    cfg.train.grad_clip = 0
    cfg.train.seed = 1
    rows = [ProteinSample(str(i), aa, 0, 1, 'bind') for i, aa in enumerate('ACD')]
    Trainer(cfg, ScalarModel(), objective, rows).fit()
    saved = torch.load(tmp_path/'last.pt', weights_only=True)
    # x 为 1、2、3，w=0、y=.5 时，每个样本的梯度是 -x，平均为 -2。
    # Adam beta1=.9，因此首次动量 = .1 * (-2) = -.2。
    momentum = next(iter(saved['optimizer']['state'].values()))['exp_avg']
    assert momentum.item() == pytest.approx(-.2)


def test_cpu_device_choice_is_explicit():
    from pfi.infra.backends import resolve_backend
    backend = resolve_backend('torch', device='cpu')
    try:
        backend.setup()
        assert backend.device == torch.device('cpu')
    finally:
        backend.close()
