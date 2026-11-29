"""实验报告必须由实际预测计算，不能把 unknown 当作测试负例。"""
import torch


def test_metrics_ignore_unknown_predictions():
    from pfi.experiments import localization_metrics

    labels = torch.tensor([[1., 0., 0.]])
    known = torch.tensor([[True, True, False]])
    a = localization_metrics(torch.tensor([[4., -4., 100.]]), labels, known)
    b = localization_metrics(torch.tensor([[4., -4., -100.]]), labels, known)
    assert a == b
    assert a["f1_at_zero"] == 1.0
    assert a["average_precision"] == 1.0


def test_metrics_penalize_wrong_known_residue_and_handle_ties():
    from pfi.experiments import localization_metrics

    labels = torch.tensor([[1., 0.]])
    known = torch.ones_like(labels, dtype=torch.bool)
    bad = localization_metrics(torch.tensor([[-4., 4.]]), labels, known)
    assert bad["f1_at_zero"] == 0.0
    assert bad["average_precision"] == 0.5
    tied = localization_metrics(torch.zeros_like(labels), labels, known)
    assert tied["average_precision"] == 0.5


def test_unknown_label_does_not_affect_compute_loss():
    from pfi.config import LossConfig
    from pfi.losses import compute_loss

    outputs = {"logits": torch.zeros(1, 3, 4), "z_region": torch.ones(1, 2),
               "z_text": torch.ones(1, 2), "loc_true": torch.tensor([[1., -1., 2.]]),
               "loc_hat": torch.tensor([[1., -1., 2.]])}
    batch = {"text_ids": torch.tensor([[1, 2, 3]]), "text_keys": ["功能"],
             "span_mask": torch.tensor([[1., 0., 0.]]),
             "residue_mask": torch.ones(1, 3, dtype=torch.bool),
             "supervision_mask": torch.tensor([[True, True, False]])}
    first, _ = compute_loss(outputs, batch, LossConfig())
    outputs["loc_true"][0, 2] = -50.
    outputs["loc_hat"][0, 2] = -50.
    second, _ = compute_loss(outputs, batch, LossConfig())
    assert torch.equal(first, second)


def test_query_swap_excludes_overlapping_or_unsupervised_targets():
    from pfi.data import ProteinSample
    from pfi.experiments import swapped_indices

    samples = [
        ProteinSample("P", "ACDEFG", 0, 1, "A", region_positions=(0,), negative_positions=(2,)),
        ProteinSample("P", "ACDEFG", 2, 3, "B", region_positions=(2,), negative_positions=(0,)),
        ProteinSample("P", "ACDEFG", 0, 1, "overlap", region_positions=(0,), negative_positions=()),
        ProteinSample("Q", "ACDEFG", 1, 2, "alone", region_positions=(1,), negative_positions=(2,)),
    ]
    source, swapped = swapped_indices(samples)
    assert source == [0, 1]
    assert swapped == [1, 0]


def test_grouped_metrics_use_only_known_labels():
    from pfi.config import DataConfig
    from pfi.data import ProteinSample, collate
    from pfi.experiments import GroundingLocator, evaluate_locator

    samples = [
        ProteinSample("P1", "ACDEFG", 0, 1, "A", region_positions=(0,), negative_positions=(2,)),
        ProteinSample("P2", "ACDEFG", 5, 6, "B", region_positions=(5,), negative_positions=(2,)),
    ]
    batch = collate(samples, DataConfig())
    batch["h"] = torch.zeros(2, 6, 3)
    model = GroundingLocator(3)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    result, _ = evaluate_locator(model, batch, [0, 1], samples)
    assert result["macro_protein_ap"] == 0.5
    assert result["macro_function_ap"] == 0.5
    assert result["region_groups"]["single_residue"]["cases"] == 2
    assert result["region_groups"]["single_residue"]["macro_ap"] == 0.5
    assert 0 <= result["annotated_positive_recall_at_5"] <= 1
