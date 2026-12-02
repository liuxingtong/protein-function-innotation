"""pfa 包的入口：把常用的配置类和模型类放到方便导入的位置。

因此其他代码可以写 from pfa import Config, ProteinFunctionModel。
这里导入模型时也会读取 PyTorch；不是启动训练。
"""
from .config import Config
from .model import ProteinFunctionModel

# 控制 from pfa import * 默认拿到哪些名字，不会禁止显式导入其他名字。
__all__ = ["Config", "ProteinFunctionModel"]
# 记录本项目版本，不是 PyTorch 或 Megatron 的版本。
__version__ = "0.1.0"
