"""损失层：三件事，注释对齐、区域-文本对比、循环自洽。

    L = w_ce * CE(logits, text)                 注释：给区域，写出功能文本
      + w_ctr * InfoNCE(z_region, z_text)       对齐：同一区域和文本要靠近
      + w_cyc * BCE(loc(z_text_hat), span)      循环：模型自己写出的文本，还要能定位回去

循环项是这套设计的关键：它逼着生成出来的文本必须「可定位」，
而不只是像 UniProt 注释。loc(z_text_hat) 用的是解码器隐状态，
不是真文本，所以梯度会一路回传到 translator 和解码器。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import LossConfig


def annotation_ce(
    logits: torch.Tensor, text_ids: torch.Tensor, label_smoothing: float = 0.0
) -> torch.Tensor:
    """下一个 token 预测。logits[:, i] 预测 text_ids[:, i+1]。"""
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]),
        text_ids[:, 1:].reshape(-1),
        ignore_index=0,
        label_smoothing=label_smoothing,
    )


def info_nce(
    z_region: torch.Tensor,
    z_text: torch.Tensor,
    text_keys: list[str],
    temperature: float = 0.07,
) -> torch.Tensor:
    """双向 InfoNCE。

    text_keys 用来剔除假负例：同一个功能描述出现在不同蛋白上时，
    它们不该互相当负例，否则对比学习会被拉歪。
    """
    region = F.normalize(z_region.float(), dim=-1)
    text = F.normalize(z_text.float(), dim=-1)
    logits = region @ text.t() / temperature

    n = len(text_keys)
    same = torch.tensor(
        [[text_keys[i] == text_keys[j] for j in range(n)] for i in range(n)],
        device=logits.device,
    )
    # 对角线是正样本本身，必须保留，只 mask 掉「同一句话但不是自己」的位置
    same.fill_diagonal_(False)
    labels = torch.arange(n, device=logits.device)
    return 0.5 * (
        F.cross_entropy(logits.masked_fill(same, float("-inf")), labels)
        + F.cross_entropy(logits.t().masked_fill(same, float("-inf")), labels)
    )


def span_bce(
    loc_logits: torch.Tensor, span_mask: torch.Tensor, residue_mask: torch.Tensor
) -> torch.Tensor:
    """逐残基二分类，只在有效残基上算。"""
    loss = F.binary_cross_entropy_with_logits(loc_logits, span_mask, reduction="none")
    loss = loss * residue_mask.to(loss.dtype)
    return loss.sum() / residue_mask.sum().clamp(min=1)


def compute_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict,
    cfg: LossConfig,
    temperature: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    tau = float(temperature) if temperature is not None else cfg.temperature

    ce = annotation_ce(outputs["logits"], batch["text_ids"], cfg.label_smoothing)
    ctr = info_nce(outputs["z_region"], outputs["z_text"], batch["text_keys"], tau)
    loc = span_bce(outputs["loc_true"], batch["span_mask"], batch["residue_mask"])
    cyc = span_bce(outputs["loc_hat"], batch["span_mask"], batch["residue_mask"])

    total = (
        cfg.ce_weight * ce
        + cfg.contrastive_weight * ctr
        + cfg.cycle_weight * cyc
    )
    # 定位监督本身也留着，权重不单独暴露，避免配置项爆炸
    total = total + 0.5 * loc

    stats = {
        "loss": float(total.detach()),
        "ce": float(ce.detach()),
        "ctr": float(ctr.detach()),
        "loc": float(loc.detach()),
        "cycle": float(cyc.detach()),
    }
    return total, stats
