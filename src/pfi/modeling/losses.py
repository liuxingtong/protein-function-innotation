"""通用损失与标签工具。

causal_token_nll / span_bce 被 shared.py 与 legacy.py 共用；compute_loss 只服务
旧架构（legacy.py + Trainer 的 pfi 配方），新主线用 shared.SharedObjective。

注意两套 pad 约定并存，串错会静默把 padding 算进损失：
  causal_token_nll   用 ignore_index=-100（Qwen label；提示/指令/padding 已写 -100）
  annotation_ce      用 ignore_index=0   （旧字节编码，PAD_ID=0）
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from ..config import LossConfig

PAD_ID = 0


def causal_token_nll(logits: torch.Tensor, labels: torch.Tensor):
    """当前 Qwen 生成损失的基础计算，返回每条样本的错误总和与有效 token 数。

    logits [B,S,V]：每个位置预测下一 token 的候选分数。
    labels [B,S]：参考答案；提示、指令、padding 已写成 -100。
    logits[:, :-1] 与 labels[:, 1:] 错开一位，表示“用前面的内容预测下一个”。
    reduction='none' 先保留每个位置的错误，便于按真实 token 总数汇总 NLL。
    """
    target = labels[:, 1:]
    errors = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), target,
                             reduction='none', ignore_index=-100)
    return errors.sum(1), (target != -100).sum(1)


def annotation_ce(
    logits: torch.Tensor, text_ids: torch.Tensor, label_smoothing: float = 0.0
) -> torch.Tensor:
    """检查模型预测的“下一个文字编号”是否正确。

    logits 是每个候选编号的分数；text_ids 是正确文字的编号。
    第 i 个位置的预测，要与正确文本第 i+1 个位置比较。
    """
    # [:, :-1] 去掉最后一次预测；[:, 1:] 去掉第一个正确编号，两者错开一位。
    # reshape 把“样本数×文本长度”摊成一列位置，符合 cross_entropy 要求的形状。
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]),
        text_ids[:, 1:].reshape(-1),
        ignore_index=0,  # 不为补齐用的编号 0 计算文字损失。
        label_smoothing=label_smoothing,
    )


def info_nce(
    z_region: torch.Tensor,
    z_text: torch.Tensor,
    text_keys: list[str],
    temperature: float = 0.07,
) -> torch.Tensor:
    """检查一个区域是否更匹配自己的功能描述，而不是别人的描述。

    一批样本里的其他描述充当对照。重复描述不会互相当作错误答案。
    区域和文字的特征必须一样宽；这个函数本身没有做宽度转换。
    """
    # 先把每串特征缩放到长度为 1，让打分主要比较方向，而不是谁的数字更大。
    region = F.normalize(z_region.float(), dim=-1)
    text = F.normalize(z_text.float(), dim=-1)
    # @ 是矩阵相乘，.t() 交换行列；得到“每个区域与每段文字”的匹配分数表。
    # 温度是一个除数：越小，分数差距被放得越大。
    logits = region @ text.t() / temperature

    n = len(text_keys)
    # 两层 for 建一张表：第 i、j 条的原始文字相同时，这个格子为 True。
    same = torch.tensor(
        [[text_keys[i] == text_keys[j] for j in range(n)] for i in range(n)],
        device=logits.device,
    )
    # 对角线是正样本本身，必须保留，只 mask 掉「同一句话但不是自己」的位置
    same.fill_diagonal_(False)
    # 正确配对都在对角线上：区域 0 配文字 0，区域 1 配文字 1，以此类推。
    labels = torch.arange(n, device=logits.device)
    # -inf 表示排除这项候选。分别做“区域找文字”和“文字找区域”，最后取平均。
    return 0.5 * (
        F.cross_entropy(logits.masked_fill(same, float("-inf")), labels)
        + F.cross_entropy(logits.t().masked_fill(same, float("-inf")), labels)
    )


def _ap_one(s: torch.Tensor, t: torch.Tensor) -> float | None:
    """单个样本/单条蛋白内的 AP；同分候选合并处理，避免排序先后虚增。"""
    n = int(s.numel())
    total_pos = int(t.sum())
    if n == 0 or total_pos == 0:
        return None
    order = torch.argsort(s, descending=True, stable=True)
    sorted_scores, sorted_labels = s[order], t[order]
    # 相同分数的位置必须作为整体计入，否则并列候选的前后顺序会影响 AP。
    ends = torch.cat([torch.where(sorted_scores[:-1] != sorted_scores[1:])[0],
                      torch.tensor([n - 1])])
    cumulative_tp = sorted_labels.cumsum(0)[ends]
    recalls = cumulative_tp / total_pos
    increments = recalls - torch.cat([torch.zeros(1), recalls[:-1]])
    return float((increments * cumulative_tp / (ends + 1)).sum())


def ranking_metrics(scores, truth, groups=None) -> dict:
    """定位效果的排序指标。BCE 只说明概率校准，不回答"最可能的残基找对没有"。

    **必须按蛋白分组**。把所有残基展平成一条向量再排序，衡量的是"全局前 k 名里
    正例占多少"，而不同蛋白的长度、正例数各不相同，这样算出的 hit@k 没有意义
    （实测会得到 hit@1=1.0 这种不可能的数值）。因此：
      - AP 按组算再取宏平均（macro），与 experiments.py 的 macro_protein_ap 同口径；
      - hit@k 也是"该组前 k 名里正例的比例"再对组取平均。

    groups: 与 scores 等长的组标识（这里是 protein_id）。为 None 时视为单组。
    """
    s = scores.detach().float().flatten()
    t = truth.detach().float().flatten().bool()
    n = int(s.numel())
    if n == 0:
        return {}
    if groups is None:
        groups = ['_'] * n
    groups = list(groups)
    if len(groups) != n:
        raise ValueError(f'groups 长度 {len(groups)} 与残基数 {n} 不一致')

    index: dict = {}
    for i, g in enumerate(groups):
        index.setdefault(g, []).append(i)

    total_pos = int(t.sum())
    result = {'loc_positions': n, 'loc_positive_rate': total_pos / n,
              'loc_groups': len(index)}
    if total_pos == 0:
        return result

    aps, hits = [], {1: [], 5: [], 10: []}
    for g, idx in index.items():
        idx_t = torch.tensor(idx)
        gs, gt = s[idx_t], t[idx_t]
        ap = _ap_one(gs, gt)
        if ap is not None:
            aps.append(ap)
        # 组内排序后再看前 k 名，才是"这条蛋白的前 k 个猜测"。
        order = torch.argsort(gs, descending=True, stable=True)
        ordered = gt[order]
        for k in hits:
            if len(ordered) >= k:
                hits[k].append(float(ordered[:k].float().mean()))

    if aps:
        result['loc_ap'] = sum(aps) / len(aps)
        # 随机基线：每组全猜正例先验得到的期望 AP 就是该组正例比例，宏平均后
        # 约等于整体正例率。用它判断"是否比瞎猜好"。
        result['loc_ap_random'] = result['loc_positive_rate']
    for k, vals in hits.items():
        if vals:
            result[f'loc_hit@{k}'] = sum(vals) / len(vals)
    return result


def span_bce(
    loc_logits: torch.Tensor, span_mask: torch.Tensor, residue_mask: torch.Tensor
) -> torch.Tensor:
    """逐个氨基酸检查预测：该位置是否属于目标区域。

    loc_logits 是预测分数；span_mask 的 1/0 是正确答案；residue_mask 排除补齐。
    第三个参数是允许监督的位置标记；新数据会把 unknown 也排除。
    """
    # with_logits 版本直接接收分数，内部会转换为概率；none 表示先保留各位置的损失。
    loss = F.binary_cross_entropy_with_logits(loc_logits, span_mask, reduction="none")
    # 补齐位置乘 0；有效位置乘 1。to(...) 让标记变成与损失一样的数字类型。
    loss = loss * residue_mask.to(loss.dtype)
    # 所有位置的损失相加，再除以有效位置数；clamp 防止除数变成 0。
    return loss.sum() / residue_mask.sum().clamp(min=1)


def compute_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict,
    cfg: LossConfig,
    temperature: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """计算启用的损失；默认汇总生成、直接定位和语义对比三个目标。

    total 保留用于学习的计算关系；stats 只用来记日志，不能拿它反向训练。
    """
    tau = float(temperature) if temperature is not None else cfg.temperature

    weights = (cfg.ce_weight, cfg.contrastive_weight, cfg.localize_weight, cfg.cycle_weight)
    if any(w < 0 for w in weights) or not any(w > 0 for w in weights):
        raise ValueError("损失权重必须非负，且至少启用一个训练目标")
    # 权重为 0 时不计算该目标，也不要求模型返回它需要的输出。
    # 从任意已有张量建立同设备的零标量，避免写死某一种模型的输出名字。
    zero = next(value for value in outputs.values() if torch.is_tensor(value)).new_zeros(())
    ce = annotation_ce(outputs["logits"], batch["text_ids"], cfg.label_smoothing) if cfg.ce_weight else zero
    ctr = info_nce(outputs["z_region"], outputs["z_text"], batch["text_keys"], tau) if cfg.contrastive_weight else zero
    loc = cyc = zero
    if cfg.localize_weight or cfg.cycle_weight:
        supervised = batch["supervision_mask"] if "supervision_mask" in batch else batch["residue_mask"]
        if cfg.localize_weight:
            loc = span_bce(outputs["loc_true"], batch["span_mask"], supervised)
        if cfg.cycle_weight:
            cyc = span_bce(outputs["loc_hat"], batch["span_mask"], supervised)

    # 比重越大，这项错误对训练方向的影响越大；并不代表它本身预测更差。
    total = (
        cfg.ce_weight * ce
        + cfg.contrastive_weight * ctr
        + cfg.cycle_weight * cyc
    )
    total = total + cfg.localize_weight * loc

    # detach() 取出不再参与求导的结果；float() 转为便于打印的普通 Python 数字。
    stats = {
        "loss": float(total.detach()),
        "ce": float(ce.detach()),
        "ctr": float(ctr.detach()),
        "loc": float(loc.detach()),
        "cycle": float(cyc.detach()),
    }
    return total, stats

def shifted_labels(ids, mask, prefix):
    """建立目标表；计算损失时用前一位置 logits 预测后一 token，忽略提示和 padding。"""
    labels = ids.clone()
    labels[~mask.bool()] = -100
    labels[:, 0] = -100
    return torch.cat([torch.full((len(ids), prefix), -100, device=ids.device), labels], 1)

