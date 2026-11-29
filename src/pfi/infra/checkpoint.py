"""检查点层：同时保存“模型学到什么”和“训练进行到哪里”。

文件采用版本号并通过临时文件替换，写到一半不会覆盖已有的 last.pt。
这里只实现同一 world size 下的完整 torch/DDP 恢复，不是分片重分布检查点。
"""
import copy
import os
from pathlib import Path
import random

import torch
import torch.distributed as dist

from .backends import unwrap


VERSION = 1


def capture_rng(device):
    """记住 Python、CPU 和当前 GPU 的随机数状态，恢复 dropout 等随机操作。"""
    return {'python': random.getstate(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None}


def restore_rng(state, device):
    """set_state 恢复随机数生成器的位置，而不是重新从种子开始。"""
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        if device.type != 'cuda':
            raise ValueError('GPU 检查点不能作为 CPU 精确恢复使用')
        torch.cuda.set_rng_state(state['cuda'], device)


def recipe(config):
    """提取影响训练数值的配置；日志位置和保存频率可以在恢复时改变。"""
    result = copy.deepcopy(config)
    for key in ('resume', 'ckpt_dir', 'log_every', 'eval_every', 'save_every'):
        result['train'].pop(key, None)
    return result


def save(path, model, optimizer, state, cfg, data, backend):
    """所有 rank 一起提交各自随机状态，只让 rank 0 原子写文件。"""
    local_rng = capture_rng(backend.device)
    rngs = [local_rng]
    if backend.world > 1:
        rngs = [None] * backend.world
        dist.all_gather_object(rngs, local_rng)
    if backend.rank != 0:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'version': VERSION, 'model': unwrap(model).state_dict(),
               'optimizer': optimizer.state_dict(), 'state': dict(state),
               'config': cfg.to_dict(), 'world': backend.world,
               'device_type': backend.device.type,
               'data_fingerprint': data.fingerprint, 'split': data.split, 'rngs': rngs}
    temporary = path.with_name(path.name + '.tmp')
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load(path, model, optimizer, cfg, data, backend):
    """核验训练配方和数据后恢复；不兼容时停止，避免悄悄换数据接着训。"""
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('version') != VERSION:
        raise ValueError('检查点版本不匹配；旧训练文件不能直接用于精确恢复')
    if saved['world'] != backend.world or saved['device_type'] != backend.device.type:
        raise ValueError('恢复要求相同进程数和设备类型')
    if recipe(saved['config']) != recipe(cfg.to_dict()):
        raise ValueError('训练配置发生变化；请保持训练计划一致，或重新开始实验')
    if saved['data_fingerprint'] != data.fingerprint or saved['split'] != data.split:
        raise ValueError('训练数据或切分发生变化，不能精确恢复')
    unwrap(model).load_state_dict(saved['model'])
    optimizer.load_state_dict(saved['optimizer'])
    restore_rng(saved['rngs'][backend.rank], backend.device)
    return saved['state']
