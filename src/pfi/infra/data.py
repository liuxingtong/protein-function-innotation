"""数据层：固定切分、分卡取样和构建批次。

这里按蛋白编号和完全相同的序列分组，避免同一对象同时进入训练和验证。
这不等于同源聚类切分；正式数据已有 cluster/split 时应由专用适配器读取。
"""
from dataclasses import asdict, dataclass
from functools import partial
import hashlib
import json
import random

import torch
from torch.utils.data import DataLoader, DistributedSampler, Subset

from ..data import collate


@dataclass
class DataBundle:
    """把两份加载器及其身份记录装在一起，供 Trainer 保存和恢复。"""
    train_loader: DataLoader
    val_loader: DataLoader | None
    fingerprint: str
    split: dict


def build_loaders(dataset, cfg, rank=0, world=1) -> DataBundle:
    """先按组切数据，再给各进程安排样本；返回可重复读取的加载器。"""
    if not 0 <= cfg.train.val_fraction < 1:
        raise ValueError('val_fraction 必须在 [0, 1) 内')
    if cfg.data.batch_size < 1 or cfg.data.num_workers < 0:
        raise ValueError('batch_size 必须为正数，num_workers 不能为负数')
    # 固定样本快照；相同编号不能在每个 epoch 变成不同的数据。
    rows = [dataset[i] for i in range(len(dataset))]
    if not rows:
        raise ValueError('数据集为空，无法开始训练')
    digest = hashlib.sha256(json.dumps([asdict(row) for row in rows],
                                      sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    # 并查集把“相同编号”和“相同序列”的间接连接也合并起来。
    parent = list(range(len(rows)))

    def find(i):
        """沿父节点找到组长，并压短路径，避免重复查找越来越慢。"""
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        for key in (('pid', row.protein_id), ('seq', row.sequence.upper())):
            if key[1]:
                if key in seen:
                    parent[find(i)] = find(seen[key])
                else:
                    seen[key] = i
    groups = {}
    for i in range(len(rows)):
        groups.setdefault(find(i), []).append(i)
    groups = list(groups.values())
    random.Random(cfg.train.seed).shuffle(groups)
    val_indices = []
    if cfg.train.val_fraction:
        if len(groups) < 2:
            raise ValueError('验证切分至少需要两个独立蛋白组；可将 val_fraction 设为 0')
        target = max(1, round(len(rows) * cfg.train.val_fraction))
        # 至少留下一整组用于训练，切分比例是近似值。
        for group in groups[:-1]:
            val_indices.extend(group)
            if len(val_indices) >= target:
                break
    val_set = set(val_indices)
    train_indices = [i for i in range(len(rows)) if i not in val_set]
    train = Subset(rows, train_indices)
    val = Subset(rows, sorted(val_indices))
    # 即使单进程也使用 epoch+seed 的采样方式，恢复时可以重建同一排列。
    sampler = DistributedSampler(train, num_replicas=world, rank=rank,
                                 seed=cfg.train.seed, shuffle=True, drop_last=False)
    common = dict(batch_size=cfg.data.batch_size, num_workers=cfg.data.num_workers,
                  collate_fn=partial(collate, cfg=cfg.data), drop_last=False,
                  pin_memory=cfg.train.device != 'cpu' and torch.cuda.is_available())
    # 独立 generator 防止“重新创建迭代器”消耗模型 dropout 使用的全局随机数。
    train_loader = DataLoader(train, sampler=sampler,
                              generator=torch.Generator().manual_seed(cfg.train.seed), **common)
    # 验证不补齐；最后一张卡可以没有样本，统一在验证结束后汇总。
    val_loader = (DataLoader(val, sampler=list(range(rank, len(val), world)),
                            generator=torch.Generator().manual_seed(cfg.train.seed + 1), **common)
                  if len(val) else None)
    split = {'train_indices': train_indices, 'val_indices': sorted(val_indices),
             'groups': len(groups), 'train_samples': len(train), 'val_samples': len(val),
             'train_padding_per_epoch': len(sampler) * world - len(train)}
    return DataBundle(train_loader, val_loader, digest, split)
