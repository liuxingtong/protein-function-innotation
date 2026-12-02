"""兼容入口：Megatron 适配的实现在 src/pfa/modeling/megatron.py。

原来的 from pfa.megatron_qwen import ... 仍然可用，导入的是同一个对象。
修改算法或设置断点请打开 src/pfa/modeling/megatron.py。
"""
from .modeling import (
    MegatronQwenAdapter,
    load_converted,
    build_megatron_qwen,
)

__all__ = ['MegatronQwenAdapter', 'load_converted', 'build_megatron_qwen']
