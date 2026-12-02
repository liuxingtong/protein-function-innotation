"""优化器配置与学习率；step 始终表示已经完成的参数更新次数。"""
import math
import torch


def configure_optim(model, cfg):
    """只收集允许训练的参数，矩阵做 weight decay，一维参数不做。"""
    decay, no_decay = [], []
    for param in model.parameters():
        if param.requires_grad:
            (decay if cfg.train.decay_1d or param.dim() >= 2 else no_decay).append(param)
    if not decay and not no_decay:
        raise ValueError('没有可训练参数，请检查冻结设置')
    return torch.optim.AdamW([
        {'params': decay, 'weight_decay': cfg.train.weight_decay},
        {'params': no_decay, 'weight_decay': 0.}], lr=cfg.train.lr, betas=cfg.train.betas)


def lr_at(step, cfg):
    """先 warmup，再余弦降低；累积多少微批都不会改变学习率计划长度。"""
    warmup = cfg.train.warmup_steps
    if cfg.train.lr_schedule == 'constant':
        return cfg.train.lr
    if step < warmup:
        return cfg.train.lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, cfg.train.steps - warmup)
    return cfg.train.lr * .5 * (1 + math.cos(math.pi * min(1., progress)))
