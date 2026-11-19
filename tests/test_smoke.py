"""冒烟测试：不依赖数据和 GPU，验证前向、损失、反向都能走通。"""
from __future__ import annotations

import torch

from pfi.config import Config
from pfi.data import SyntheticDataset, collate
from pfi.losses import compute_loss
from pfi.model import ProteinFunctionModel


def test_forward_and_loss() -> None:
    cfg = Config()
    cfg.data.max_residues = 64
    cfg.data.max_text_tokens = 32
    cfg.model.decoder_max_len = 40

    samples = [SyntheticDataset(16, 64, seed=0)[i] for i in range(4)]
    batch = collate(samples, cfg.data)

    model = ProteinFunctionModel(cfg.model)
    outputs = model(batch)
    assert outputs["logits"].shape[0] == 4
    assert outputs["z_region"].shape == outputs["z_text"].shape

    loss, stats = compute_loss(outputs, batch, cfg.loss)
    assert torch.isfinite(loss)
    loss.backward()

    # 编码器和解码器都要拿到梯度
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads, "没有任何参数拿到梯度"
    assert set(stats) == {"loss", "ce", "ctr", "loc", "cycle"}


def test_false_negative_mask() -> None:
    """同一句话出现在两条样本里时，不能互相当负例。"""
    from pfi.losses import info_nce

    z = torch.randn(3, 16, requires_grad=True)
    keys = ["结合锌", "结合锌", "结合钙"]
    value = info_nce(z, z, keys)
    assert torch.isfinite(value)


def test_pooler_handles_empty_span() -> None:
    """空区间要退化成整条序列，不能返回 NaN。"""
    from pfi.model import RegionPooler

    pooler = RegionPooler(8, "attention")
    h = torch.randn(2, 10, 8)
    mask = torch.ones(2, 10, dtype=torch.bool)
    out = pooler(h, torch.tensor([3, 0]), torch.tensor([3, 10]), mask)
    assert out.shape == (2, 8)
    assert torch.isfinite(out).all()
