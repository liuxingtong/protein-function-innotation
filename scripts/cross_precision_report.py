"""bf16 迁移是否成立：用 HF fp32 作为共同基准，比较三种实现各自偏离多少。

判据不是"Megatron bf16 是否接近 HF fp32"（bf16 本身就达不到），而是
"Megatron bf16 相对 fp32 的误差是否与 HF bf16 相对 fp32 同量级"。
若两者相当，说明 bf16 下迁移没有引入额外误差，差异只是低精度本身。
"""
import json
import sys

import torch
from pathlib import Path


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def metrics(actual, reference):
    """相对 L2、余弦、RMS，以及按 fp32 容差计的离群比例。"""
    a = actual.double()
    b = reference.double()
    if a.shape != b.shape:
        return {'shape_mismatch': [list(a.shape), list(b.shape)]}
    delta = a - b
    ref_energy = float(b.square().sum())
    return {
        'max_abs': float(delta.abs().max()),
        'relative_l2': (float(delta.square().sum()) / ref_energy) ** .5 if ref_energy else None,
        'rms': (float(delta.square().sum()) / a.numel()) ** .5,
        'cosine': float((a * b).sum() / (a.square().sum().sqrt() * b.square().sum().sqrt())),
    }


def main():
    base = Path(sys.argv[1])
    keys = sys.argv[2:] or ['valid_logits', 'loss', 'prompt_grad']
    files = {
        'hf_fp32': base / 'fp32-hf.pt',
        'hf_bf16': base / 'bf16-hf.pt',
        'mg_bf16': base / 'bf16-mg-tp1.pt',
        'mg_fp32': base / 'fp32-mg-tp1.pt',
    }
    loaded = {}
    for name, path in files.items():
        if path.exists():
            loaded[name] = load(path)
        else:
            print(f'MISSING {name} {path}')
    if 'hf_fp32' not in loaded:
        raise SystemExit('需要 HF fp32 作为共同基准')

    ref = loaded['hf_fp32']
    report = {}
    for key in keys:
        if key not in ref:
            continue
        row = {'reference': 'hf_fp32'}
        if isinstance(ref[key], dict):
            for name, art in loaded.items():
                if name == 'hf_fp32' or key not in art:
                    continue
                worst = 0.
                per = {}
                for param in ref[key]:
                    if param in art[key]:
                        m = metrics(art[key][param], ref[key][param])
                        if 'relative_l2' in m and m['relative_l2'] is not None:
                            worst = max(worst, m['relative_l2'])
                            per[param] = m['relative_l2']
                row[name] = {'worst_relative_l2': worst, 'per_parameter': per}
        else:
            for name, art in loaded.items():
                if name == 'hf_fp32' or key not in art:
                    continue
                row[name] = metrics(art[key], ref[key])
        report[key] = row
    print('CROSS_PRECISION ' + json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
