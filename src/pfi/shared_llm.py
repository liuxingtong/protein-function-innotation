"""兼容入口：当前主线的实现在 src/pfi/modeling/shared.py。

原来的 from pfi.shared_llm import ... 仍然可用，导入的是同一个对象。
修改算法或设置断点请打开 src/pfi/modeling/shared.py。
"""
from .modeling import (
    SharedProteinLLM,
    SharedObjective,
    local_contrastive,
    PromptTranslator,
    span_bce,
)

__all__ = ['SharedProteinLLM', 'SharedObjective', 'local_contrastive', 'PromptTranslator', 'span_bce']
