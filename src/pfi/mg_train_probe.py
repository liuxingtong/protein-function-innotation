"""诊断 torch 与 Megatron TP1 训练轨迹的残差来源。

只跑前 5 步，每步记录：
  - 每个微批的 loss 标量
  - translator 关键参数（net.0.weight）的哈希与 L2 范数
  - 同参数的梯度哈希、L2 范数、被 clip 前的全局 grad norm
  - 参数更新前后的 delta 范数

用法（pod 内）：
    python -m pfi.mg_train_probe torch
    torchrun --nproc_per_node=1 -m pfi.mg_train_probe megatron
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch
import yaml

from .config import Config
from .infra.backends import resolve_backend, unwrap
from .infra.optim import configure_optim, lr_at


def digest(tensor):
    """取参数的稳定指纹：dtype + 形状 + 原始字节。"""
    t = tensor.detach().to('cpu', torch.float32).contiguous()
    h = hashlib.sha256(t.numpy().tobytes()).hexdigest()
    return {'sha': h[:16], 'l2': float(t.norm())}


def grad_norm(params):
    """对所有可训练参数的梯度求全局 L2，等价于 clip_grad_norm_ 的输入。"""
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += float(p.grad.detach().float().pow(2).sum())
    return total ** 0.5


def run(backend_name, config_path, out_path, steps=5):
    cfg = Config.load(config_path)
    backend = resolve_backend(cfg.train.backend, cfg.train.device)
    records = []
    try:
        backend.setup()
        torch.manual_seed(cfg.train.seed)
        from .shared_recipe import build_recipe
        model, objective, data_builder = build_recipe(cfg, backend.device, backend_name)
        data = data_builder(cfg, backend.rank, backend.world, backend.data_parallel_size)
        model = backend.prepare(model)
        raw = unwrap(model)
        optimizer = configure_optim(model, cfg)
        torch.manual_seed(cfg.train.seed + backend.rank)

        track = 'translator.net.0.weight'
        params = {n: p for n, p in raw.named_parameters() if p.requires_grad}
        watch = params[track]

        loader = data.train_loader
        loader.sampler.set_epoch(0)
        iterator = iter(loader)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        for step in range(1, steps + 1):
            for g in optimizer.param_groups:
                g['lr'] = lr_at(step - 1, cfg)
            before = digest(watch)
            window = [next(iterator) for _ in range(cfg.train.grad_accum)]
            weight = getattr(objective, 'weight', lambda b: len(b['protein_ids']))
            window_size = backend.total(sum(weight(b) for b in window))
            micro_losses = []
            for batch in window:
                batch = {k: v.to(backend.device) if torch.is_tensor(v) else v
                         for k, v in batch.items()}
                loss, _ = objective(raw(batch), batch, cfg.loss)
                # 关键：Trainer 会用 backend.world 缩放，这里原样复现以便比对。
                scaled = loss * (backend.world * weight(batch) / window_size)
                micro_losses.append({'raw': float(loss.detach()),
                                     'scaled': float(scaled.detach()),
                                     'world': backend.world,
                                     'window_size': float(window_size),
                                     'weight': int(weight(batch))})
                scaled.backward()
            pre_clip = grad_norm(raw.parameters())
            if cfg.train.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            post_clip = grad_norm(raw.parameters())
            g = digest(watch.grad) if watch.grad is not None else None
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            after = digest(watch)
            records.append({
                'step': step, 'backend': backend_name, 'world': backend.world,
                'data_parallel_size': backend.data_parallel_size,
                'micro': micro_losses,
                'param_before': before, 'param_after': after,
                'grad': g, 'grad_norm_pre_clip': pre_clip,
                'grad_norm_post_clip': post_clip,
                'update_l2': abs(after['l2'] - before['l2']),
            })
    finally:
        backend.close()
    Path(out_path).write_text(json.dumps(records, indent=2, ensure_ascii=False))
    print('WROTE', out_path, 'records =', len(records))


if __name__ == '__main__':
    name = sys.argv[1] if len(sys.argv) > 1 else 'torch'
    config = sys.argv[2] if len(sys.argv) > 2 else 'configs/shared-llm-frozen.yaml'
    out = sys.argv[3] if len(sys.argv) > 3 else f'/tmp/probe-{name}.json'
    run(name, config, out)
