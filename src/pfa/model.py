"""兼容入口：旧架构归档的实现在 src/pfa/modeling/legacy.py。

原来的 from pfa.model import ... 仍然可用，导入的是同一个对象。
修改算法或设置断点请打开 src/pfa/modeling/legacy.py。
"""
from .modeling import (
    TinyEncoder,
    ESM2Encoder,
    TextTower,
    RegionPooler,
    MLPTranslator,
    QFormerTranslator,
    TinyDecoder,
    HFDecoder,
    MegatronDecoder,
    LocalizeHead,
    build_encoder,
    build_decoder,
    build_translator,
    ProteinFunctionModel,
    PAD_ID,
)

__all__ = ['TinyEncoder', 'ESM2Encoder', 'TextTower', 'RegionPooler', 'MLPTranslator', 'QFormerTranslator', 'TinyDecoder', 'HFDecoder', 'MegatronDecoder', 'LocalizeHead', 'build_encoder', 'build_decoder', 'build_translator', 'ProteinFunctionModel', 'PAD_ID']
