"""兼容入口：共用损失的实现在 src/pfa/modeling/losses.py。

原来的 from pfa.losses import ... 仍然可用，导入的是同一个对象。
修改算法或设置断点请打开 src/pfa/modeling/losses.py。
"""
from .modeling import (
    annotation_ce,
    info_nce,
    span_bce,
    compute_loss,
    causal_token_nll,
    shifted_labels,
)

__all__ = ['annotation_ce', 'info_nce', 'span_bce', 'compute_loss',
           'causal_token_nll', 'shifted_labels']
