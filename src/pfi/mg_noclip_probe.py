"""关裁剪对照：验证 torch 与 Megatron 后端在无梯度裁剪下的等价性。

背景：短跑配置 grad_clip=1.0 而实际梯度范数 76~1593，每步都被裁剪到 1.0，
有效步长只由梯度方向决定，对 fp32 方向噪声极敏感，掩盖了"是否真的等价"。
本脚本关掉裁剪、把 lr 降到 1e-6（使 lr*g 仍远小于参数尺度），
只跑 10 步，比较参数轨迹是否收敛到同一条。
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import torch, yaml

from .config import Config
from .infra.backends import resolve_backend, unwrap
from .infra.optim import configure_optim, lr_at


def digest(t):
    x = t.detach().to('cpu', torch.float32).contiguous()
    return hashlib.sha256(x.numpy().tobytes()).hexdigest()[:16]


def run(name, config_path, out_path, steps=10):
    cfg = Config.load(config_path)
    backend = resolve_backend(cfg.train.backend, cfg.train.device)
    recs = []
    try:
        backend.setup()
        torch.manual_seed(cfg.train.seed)
        from .shared_recipe import build_recipe
        model, objective, db = build_recipe(cfg, backend.device, name)
        data = db(cfg, backend.rank, backend.world, backend.data_parallel_size)
        model = backend.prepare(model)
        raw = unwrap(model)
        opt = configure_optim(model, cfg)
        torch.manual_seed(cfg.train.seed + backend.rank)
        watch = dict((n, p) for n, p in raw.named_parameters() if p.requires_grad)
        loader = data.train_loader
        loader.sampler.set_epoch(0)
        it = iter(loader)
        model.train()
        opt.zero_grad(set_to_none=True)
        for step in range(1, steps + 1):
            for g in opt.param_groups:
                g['lr'] = lr_at(step - 1, cfg)
            window = [next(it) for _ in range(cfg.train.grad_accum)]
            w = getattr(objective, 'weight', lambda b: len(b['protein_ids']))
            total = backend.total(sum(w(b) for b in window))
            for batch in window:
                batch = {k: v.to(backend.device) if torch.is_tensor(v) else v for k, v in batch.items()}
                loss, _ = objective(raw(batch), batch, cfg.loss)
                (loss * (backend.world * w(batch) / total)).backward()
            gn = sum(float(p.grad.detach().float().pow(2).sum())
                     for p in raw.parameters() if p.grad is not None) ** .5
            # 关键：这里不做 clip
            opt.step(); opt.zero_grad(set_to_none=True)
            recs.append({'step': step, 'backend': name, 'grad_norm': gn,
                         'shas': {k: digest(v) for k, v in sorted(watch.items())}})
    finally:
        backend.close()
    Path(out_path).write_text(json.dumps(recs, indent=2))
    print('WROTE', out_path)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], sys.argv[3])
