"""默认训练只包含参考文档的三个目标，辅助 cycle 不参与反向传播。"""
from pathlib import Path

import torch

from pfa.config import Config
from pfa.losses import compute_loss


def test_default_loss_does_not_need_auxiliary_localization_output():
    cfg = Config().loss
    assert cfg.cycle_weight == 0
    outputs = {
        'logits': torch.randn(2, 4, 256, requires_grad=True),
        'z_region': torch.randn(2, 8, requires_grad=True),
        'z_text': torch.randn(2, 8, requires_grad=True),
        'loc_true': torch.randn(2, 5, requires_grad=True),
    }
    batch = {
        'text_ids': torch.ones(2, 4, dtype=torch.long),
        'text_keys': ['bind zinc', 'bind calcium'],
        'span_mask': torch.tensor([[1., 0, 0, 0, 0], [0., 1, 0, 0, 0]]),
        'residue_mask': torch.ones(2, 5, dtype=torch.bool),
    }
    # 故意不提供 loc_hat；默认损失不应再向辅助分支索要输出。
    loss, stats = compute_loss(outputs, batch, cfg)
    loss.backward()
    assert stats['cycle'] == 0
    assert all(tensor.grad is not None for tensor in outputs.values())


def test_all_shipped_training_configs_disable_cycle():
    root = Path(__file__).resolve().parents[1]
    for name in ('tiny.yaml', 'h200.yaml', 'infra-tiny.yaml'):
        assert Config.load(root/'configs'/name).loss.cycle_weight == 0, name
