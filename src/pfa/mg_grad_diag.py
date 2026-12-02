"""诊断梯度范数为何高达 76（lr=1e-3 下 lr*g 远超参数尺度）。

只看第 1 步，把梯度按参数块拆开，并检查：
  1. 每层 grad norm 与 per-element 量级
  2. prompt embedding 区的 dL/dprompt（跨 token 求和会放大）
  3. 是否 bf16 autocast 影响
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import torch, yaml
from .config import Config
from .infra.backends import resolve_backend, unwrap
from .modeling import SharedObjective


def run(config_path, out_path):
    cfg = Config.load(config_path)
    backend = resolve_backend(cfg.train.backend, cfg.train.device)
    try:
        backend.setup()
        torch.manual_seed(cfg.train.seed)
        from .shared_recipe import build_recipe
        model, objective, db = build_recipe(cfg, backend.device, 'torch')
        data = db(cfg, backend.rank, backend.world, backend.data_parallel_size)
        model = backend.prepare(model)
        raw = unwrap(model)
        model.train()
        it = iter(data.train_loader)
        batch = {k: v.to(backend.device) if torch.is_tensor(v) else v
                 for k, v in next(it).items()}
        out = {}

        # 抓 prompt 的梯度：hook translator 的输出
        captured = {}
        def hook(mod, inp, output):
            captured['prompt'] = output
            output.retain_grad()
        h = raw.translator.register_forward_hook(hook)
        loss, stats = objective(raw(batch), batch, cfg.loss)
        h.remove()
        loss.backward()

        out['loss'] = float(loss)
        out['tokens'] = stats.get('tokens_per_sample')
        blocks = {}
        for n, p in raw.translator.named_parameters():
            if p.grad is None:
                continue
            blocks[n] = {'shape': list(p.shape), 'grad_norm': float(p.grad.norm()),
                         'per_elem': float(p.grad.norm() / p.numel() ** 0.5),
                         'param_norm': float(p.norm())}
        out['translator_blocks'] = blocks
        total = sum(v['grad_norm'] ** 2 for v in blocks.values()) ** 0.5
        out['total_grad_norm'] = total
        p = captured.get('prompt')
        if p is not None and p.grad is not None:
            g = p.grad
            out['prompt'] = {'shape': list(g.shape), 'grad_norm': float(g.norm()),
                             'per_elem': float(g.norm() / g.numel() ** 0.5),
                             'per_batch_elem': float(g.norm() / (g.shape[0] * g.numel() / g.shape[0]) ** 0.5)}
        # 对照：只看 ce，不含定位/对比
        Path(out_path).write_text(json.dumps(out, indent=2, ensure_ascii=False))
        print('WROTE', out_path)
        print(json.dumps(out, indent=2, ensure_ascii=False)[:2000])
    finally:
        backend.close()


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2])
