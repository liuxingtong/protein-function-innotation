"""兼容原来的训练入口，具体训练控制移到 infra/。

阅读顺序：cli.py → train() → infra/trainer.py 的 Trainer.fit()。
模型仍在 model.py，损失仍在 losses.py；换研究模块不必重写训练循环。
"""
from .infra.optim import configure_optim, lr_at
from .infra.trainer import Trainer


def train(cfg):
    """按照 backend 配置训练；steps 现在明确表示优化器更新次数。"""
    return Trainer(cfg).fit()


def select_ckpt(reports, rule='last'):
    """从评估记录中选择一份；best_loss 最小化 loss，best_cycle 保留兼容。"""
    if not reports:
        raise ValueError('没有可选的 checkpoint')
    if rule == 'last':
        return reports[-1]
    if rule not in ('best_loss', 'best_cycle'):
        raise ValueError(f'未知检查点选择规则：{rule}')
    key = 'loss' if rule == 'best_loss' else 'cycle'
    if any(key not in report for report in reports):
        raise ValueError(f'评估记录缺少 {key}')
    return min(reports, key=lambda report: report[key])
