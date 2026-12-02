"""定位排序指标：BCE 之外还要回答"最可能的残基找对没有"。"""
import torch

from pfa.modeling import ranking_metrics, SharedObjective
from pfa.config import LossConfig


def test_perfect_ranking_gives_ap_one_and_full_topk():
    scores = torch.tensor([5., 4., 3., 2., 1.])
    truth = torch.tensor([1., 1., 1., 0., 0.]).bool()
    m = ranking_metrics(scores, truth)
    assert m['loc_ap'] == 1.0
    # hit@k = 前 k 个位置里正例的比例，不是"前 k 个是否全都对"。
    assert m['loc_hit@1'] == 1.0
    assert abs(m['loc_hit@5'] - 0.6) < 1e-6   # 5 个位置含 3 个正例
    assert m['loc_positive_rate'] == 0.6
    assert m['loc_ap_random'] == 0.6  # 随机基线下界就是正例先验


def test_random_ranking_ap_approximates_positive_rate():
    torch.manual_seed(0)
    scores = torch.randn(2000)
    truth = torch.rand(2000) < 0.2
    m = ranking_metrics(scores, truth)
    # 随机分数下 AP 应贴近先验；给足容差以避开抽样波动。
    assert abs(m['loc_ap'] - m['loc_positive_rate']) < 0.06


def test_ties_are_scored_as_one_group_not_arbitrary_order():
    """同分候选不能让排序顺序虚增 AP。"""
    scores = torch.zeros(4)
    truth = torch.tensor([1., 1., 0., 0.]).bool()
    m = ranking_metrics(scores, truth)
    assert m['loc_positive_rate'] == 0.5
    assert abs(m['loc_ap'] - 0.5) < 1e-6


def test_no_positive_returns_rate_without_ap():
    m = ranking_metrics(torch.randn(10), torch.zeros(10).bool())
    assert 'loc_ap' not in m  # 无正例时 AP 无定义
    assert m['loc_positive_rate'] == 0.0


def test_objective_emits_ranking_metrics_through_finalize():
    """训练期不收集张量；finalize 合并各批后再算 AP。"""
    cfg = LossConfig(contrastive_weight=0, localize_weight=1)
    obj = SharedObjective(cfg)
    totals = {}
    from pfa.infra.trainer import accumulate
    for logits, mask, known in (
        (torch.tensor([[2., -1.]]), torch.tensor([[1., 0]]), torch.tensor([[True, True]])),
        (torch.tensor([[3., -2.]]), torch.tensor([[1., 0]]), torch.tensor([[True, True]])),
    ):
        outputs = {'nll_sum': torch.tensor([1.]), 'nll_count': torch.tensor([1]),
                   'loc_logits': logits}
        batch = {'region_mask': mask, 'supervision_mask': known,
                 'protein_ids': ['p'], 'text_keys': ['t']}
        _, stats = obj(outputs, batch)
        # 训练期张量是 list 元素，不会被当成标量求和
        assert isinstance(stats['_loc_scores'], torch.Tensor)
        accumulate(totals, stats, 1)
    merged = {k: v for k, v in totals.items() if not isinstance(v, list)}
    merged.update({k: v for k, v in totals.items() if isinstance(v, list)})
    out = obj.finalize(merged)
    assert '_loc_scores' not in out and '_loc_truth' not in out
    assert out['loc_ap'] == 1.0          # 两批都是正例排在最前
    assert out['loc_positions'] == 4
    assert out['loc_positive_rate'] == 0.5


def test_hit_at_k_is_computed_within_each_protein_not_globally():
    """展平所有蛋白再排序会让 hit@k 失去意义；必须按蛋白分组。"""
    import torch as T
    b, L = 8, 100
    scores = T.randn(b, L)
    truth = T.zeros(b, L, dtype=T.bool); truth[:, :10] = True
    groups = [f'p{i}' for i in range(b) for _ in range(L)]
    m = ranking_metrics(scores.flatten(), truth.flatten(), groups)
    # 每个蛋白长度相同、正例数相同，宏平均后应接近随机水平 ~0.1/0.2
    assert m['loc_groups'] == b
    assert m['loc_hit@5'] > 0.1        # 组内前5名，随机期望 0.5*... 但不会恰好等于全局混算
    assert m['loc_positive_rate'] == 0.1


def test_grouped_hit_matches_hand_computation():
    """单组内构造确定排名，验证 hit@k 是"组内前 k 名里正例比例"。"""
    scores = torch.tensor([[3., 2., 1., 0.]])      # 排名 0,1,2,3
    truth = torch.tensor([[1., 0., 1., 0.]]).bool() # 正例在位置 0 和 2
    m = ranking_metrics(scores.flatten(), truth.flatten(), ['p']*4)
    assert m['loc_hit@1'] == 1.0    # 第1名是正例
    assert 'loc_hit@5' not in m  # 只有4个位置，k=5 不计算
    # 排名为 [正,负,正,负]：第1名命中，但正例之间夹了负例，AP=0.83 而非 1.0。
    assert abs(m['loc_ap'] - (1/2)*(1/1 + 2/3)/2*2) < 1e-6


def test_groups_survive_accumulate_flattening():
    """accumulate 用 extend 摊平组 id；finalize 不能把 pid 字符串逐字符拆开。"""
    import torch as T
    from pfa.infra.trainer import accumulate
    from pfa.modeling import SharedObjective
    from pfa.config import LossConfig

    obj = SharedObjective(LossConfig(contrastive_weight=0, localize_weight=1))
    totals = {}
    # 多个 batch、多个不同蛋白，pid 是长字符串（这正是触发点）
    for pids in (['proteinA', 'proteinB'], ['proteinC', 'proteinD']):
        batch = {'region_mask': T.tensor([[1., 0, 0], [0, 1, 0]]),
                 'supervision_mask': T.ones(2, 3, dtype=T.bool),
                 'protein_ids': pids, 'text_keys': ['x', 'y']}
        outs = {'nll_sum': T.tensor([1.]), 'nll_count': T.tensor([1]),
                'loc_logits': T.randn(2, 3)}
        _, st = obj(outs, batch)
        accumulate(totals, st, 2)
    merged = {k: v for k, v in totals.items()}
    out = obj.finalize(merged)
    # 4 个不同蛋白 -> 必须报 4 组；若被逐字符拆开会退化成 1 组
    assert out['loc_groups'] == 4, out
