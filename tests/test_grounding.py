"""用小而真实的文件格式，检查位置集合、监督含义和模型接口。"""
from __future__ import annotations

import gzip
import json

import pytest
import torch

from pfa.config import Config
from pfa.data import collate
from pfa.losses import span_bce
from pfa.model import LocalizeHead, ProteinFunctionModel, RegionPooler


def write_shard(root, kind, rows, index=0):
    folder = root / kind
    folder.mkdir(exist_ok=True)
    with gzip.open(folder / f"{kind}_{index:05d}.jsonl.gz", "wt") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def site(protein, sid, residues, text, negative):
    return {"protein_id": protein, "site_id": sid, "residues": residues,
            "text": text, "negative": negative, "feature_type": "binding_site",
            "ligand": "Zn(2+)", "role": "", "hard_negatives": [],
            "text_confidence": "medium", "unlabeled_count": 2,
            "evidence": {"codes": [], "sources": []}}


def test_adapter_merges_same_semantics_without_filling_gaps(tmp_path):
    from pfa.protein1m import load_grounding_samples

    write_shard(tmp_path, "proteins", [
        {"protein_id": "P1", "sequence": "ACDEFG", "sequence_length": 6},
        {"protein_id": "P2", "sequence": "ACDEFG", "sequence_length": 6},
    ])
    write_shard(tmp_path, "sites", [
        site("P1", "P1_B1", [1], "锌结合", [3, 5]),
        site("P1", "P1_B2", [3], "锌结合（P1_B2）", [1, 5]),
    ])
    # 同一个蛋白的末条记录放在下一分片，不能因达到蛋白数量上限而漏掉。
    write_shard(tmp_path, "sites", [
        site("P1", "P1_A1", [5], "催化", [1, 3]),
        site("P2", "P2_B1", [2], "锌结合", []),
    ], 1)
    samples, audit = load_grounding_samples(tmp_path, max_proteins=1, max_residues=6)
    assert len(samples) == 2
    assert {s.protein_id for s in samples} == {"P1"}
    zinc = next(s for s in samples if s.text == "锌结合")
    assert zinc.region_positions == (0, 2)
    assert zinc.negative_positions == (4,)
    assert zinc.source_site_ids == ("P1_B1", "P1_B2")
    cfg = Config().data
    cfg.max_residues = 6
    batch = collate([zinc], cfg)
    assert batch["span_mask"].tolist() == [[1, 0, 1, 0, 0, 0]]
    assert batch["supervision_mask"].tolist() == [[True, False, True, False, True, False]]
    assert audit["merged_site_records"] == 1


def test_adapter_rejects_invalid_coordinates_and_skips_long_sequences(tmp_path):
    from pfa.protein1m import load_grounding_samples

    write_shard(tmp_path, "proteins", [{"protein_id": "P1", "sequence": "ACDEFG", "sequence_length": 6}])
    write_shard(tmp_path, "sites", [site("P1", "P1_B1", [7], "锌结合", [])])
    with pytest.raises(ValueError, match="position"):
        load_grounding_samples(tmp_path, max_proteins=1, max_residues=10)
    write_shard(tmp_path, "sites", [site("P1", "P1_B1", [6], "锌结合", [])])
    samples, audit = load_grounding_samples(tmp_path, max_proteins=1, max_residues=4)
    assert samples == []
    assert audit["skipped_long_proteins"] == 1


def test_unknown_positions_have_zero_localization_gradient():
    logits = torch.zeros(1, 4, requires_grad=True)
    loss = span_bce(logits, torch.tensor([[1., 0., 0., 0.]]),
                    torch.tensor([[True, False, True, False]]))
    loss.backward()
    assert logits.grad.tolist() == [[-0.25, 0.0, 0.25, 0.0]]


def test_pooler_respects_noncontiguous_region_mask():
    pooler = RegionPooler(1, "mean")
    h = torch.tensor([[[2.], [100.], [6.], [100.]]])
    out = pooler(h, torch.tensor([0]), torch.tensor([3]),
                 torch.ones(1, 4, dtype=torch.bool),
                 region_mask=torch.tensor([[True, False, True, False]]))
    assert out.tolist() == [[4.]]


def test_unequal_feature_widths_forward_loss_backward():
    from pfa.data import SyntheticDataset
    from pfa.losses import compute_loss

    cfg = Config()
    cfg.model.tiny_encoder_dim = 32
    cfg.model.text_dim = 16
    cfg.model.decoder_dim = 24
    cfg.model.localize_dim = 12
    cfg.model.tiny_encoder_layers = cfg.model.text_layers = cfg.model.decoder_layers = 1
    cfg.data.max_residues = 48
    cfg.data.max_text_tokens = 16
    batch = collate([SyntheticDataset(2, 48)[i] for i in range(2)], cfg.data)
    model = ProteinFunctionModel(cfg.model)
    out = model(batch)
    assert out["z_region"].shape == out["z_text"].shape == (2, 16)
    assert out["loc_true"].shape == batch["span_mask"].shape
    loss, _ = compute_loss(out, batch, cfg.loss)
    loss.backward()
    assert model.translator.net[-1].weight.grad is not None


def test_qformer_annotation_changes_when_only_region_changes():
    from pfa.data import ProteinSample

    cfg = Config()
    cfg.model.tiny_encoder_layers = cfg.model.text_layers = cfg.model.decoder_layers = 1
    cfg.model.translator_kind = "qformer"
    cfg.model.qformer_queries = 2
    model = ProteinFunctionModel(cfg.model).eval()
    a = collate([ProteinSample("P1", "ACDEFGHIK", 0, 2, "功能")], cfg.data)
    b = collate([ProteinSample("P1", "ACDEFGHIK", 5, 7, "功能")], cfg.data)
    with torch.no_grad():
        first, second = model(a)["logits"], model(b)["logits"]
    assert not torch.allclose(first, second, atol=1e-7)


def test_cosine_locator_is_invariant_to_feature_magnitude():
    torch.manual_seed(7)
    head = LocalizeHead(3, query_dim=2, hidden_dim=4, similarity="cosine")
    h, q = torch.randn(2, 5, 3), torch.randn(2, 2)
    first = head(h, q)
    assert torch.allclose(first, head(h * 9, q * 3), atol=1e-5)
    assert first.abs().max() <= 10.00001
    first.sum().backward()
    assert torch.isfinite(head.q.weight.grad).all()
