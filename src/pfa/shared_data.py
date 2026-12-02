"""复用已完成实验的 cases.json 与逐残基 ESM 缓存，保留原 split。

缓存使 ESM 明确保持冻结；用 Qwen tokenizer 处理文字，替代旧字节编号。
本阶段缓存与样本整体读入内存，后续上量再接分片读取。
"""
import hashlib
import json
from pathlib import Path
import random

import torch
from torch.utils.data import DataLoader, DistributedSampler, Sampler, Subset

from .infra.data import DataBundle


class ReplacementSampler(Sampler):
    """复现旧实验 random.Random(seed+10000).choices，有放回地抽取每个微批。

    数据副本数（data_parallel_size）与进程数不是一回事：
      DP  每个 rank 处理**不同**数据，梯度归约后等价于一个更大的 batch；
          分片 = 把抽出的 indices 按 rank 切开。
      TP  每个 rank 是**同一个模型**的张量分片，必须看到**完全相同**的数据；
          否则两个 rank 会用两份不同 batch 的梯度互相覆盖同一份参数（实测会发散）。
          此时所有 rank 都取 rank=0 的分片。

    历史教训：本类曾无条件按 rank 切分。TP=2 时 rank0 拿到
    [53,109,59,21,...]、rank1 拿到 [66,54,69,60,...]，训练 loss 由 5.36 单调升到 6.86。
    """
    def __init__(self, size, draws, seed, rank=0, world=1):
        self.size, self.draws, self.seed = size, draws, seed
        self.rank, self.world, self.epoch = rank, world, 0

    def set_epoch(self, epoch):
        """恢复时重新生成同一 epoch 的抽样顺序。"""
        self.epoch = epoch

    def __len__(self):
        # 每张卡（无论 DP 还是 TP）都只负责 draws 个样本，不是 draws*world。
        return self.draws

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        if self.world == 1:
            return iter(rng.choices(range(self.size), k=self.draws))
        # draws*world 个抽样再按 rank 切开：DP 下拼起来正好是 world 个各 draws 的批次。
        indices = rng.choices(range(self.size), k=self.draws*self.world)
        return iter(indices[self.rank::self.world])


class ReplicatedSampler(Sampler):
    """TP 用：每个 rank 返回同一批样本，顺序完全一致。"""
    def __init__(self, sampler):
        self.sampler = sampler

    def set_epoch(self, epoch):
        self.sampler.set_epoch(epoch)

    def __len__(self):
        return len(self.sampler)

    def __iter__(self):
        return iter(list(self.sampler))


def file_digest(path):
    """分块计算 SHA256；缓存任何内容变化都能被恢复检查发现。"""
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


class CachedPromptData:
    """整理 ESM 残基特征、区域/已知监督掩码以及两种方向的文本编号。"""
    def __init__(self, cfg, tokenizer):
        self.rows = json.loads(Path(cfg.data.cases_json).read_text())
        self.features = torch.load(cfg.data.cached_features, map_location='cpu', weights_only=True)
        self.tokenizer, self.cfg = tokenizer, cfg
        if not self.rows or tokenizer.eos_token_id is None:
            raise ValueError('样本不能为空，tokenizer 必须提供 EOS')
        tokenizer.pad_token = tokenizer.eos_token
        self.instruction = tokenizer.encode('请描述该蛋白区域的功能：', add_special_tokens=False)
        self.function_instruction = tokenizer.encode('请定位具有以下功能的残基：', add_special_tokens=False)
        seen = {}
        self.encoded = []
        dimensions = set()
        for row in self.rows:
            pid, split = row['protein_id'], row['split']
            if split not in ('train', 'validation'):
                raise ValueError(f'不支持的 split: {split}')
            if pid not in self.features:
                raise ValueError(f'缺少 ESM 缓存：{pid}')
            features = self.features[pid]
            if features.ndim != 2 or not torch.isfinite(features).all():
                raise ValueError(f'ESM 缓存必须为有限的 [L,D] 张量：{pid}')
            dimensions.add(features.shape[-1])
            # 原 cases 未必有 sequence；有时额外检查完全相同序列，始终检查 pid。
            keys = [('pid', pid)]
            if row.get('sequence'):
                keys.append(('sequence', row['sequence'].upper()))
            for key in keys:
                if key in seen and seen[key] != split:
                    raise ValueError('同一蛋白或相同序列跨训练/验证集')
                seen[key] = split
            positive = row['region_positions']
            negative = row.get('negative_positions')
            if features.shape[0] > cfg.data.max_residues:
                raise ValueError(f'蛋白长度超过 max_residues，禁止悄悄截断：{pid}')
            if (not positive or any(p < 0 or p >= len(features) for p in positive)
                    or (negative is not None and any(p < 0 or p >= len(features) for p in negative))):
                raise ValueError(f'残基位置无效：{pid}')
            if set(positive) & set(negative or []):
                raise ValueError(f'正负位置重叠：{pid}')
            answer = tokenizer.encode(row['text'], add_special_tokens=False)
            ids = self.instruction + answer + [tokenizer.eos_token_id]
            if not answer or len(ids) > cfg.data.max_text_tokens:
                raise ValueError('答案为空或超过 max_text_tokens，禁止静默截断')
            labels = [-100]*len(self.instruction) + answer + [tokenizer.eos_token_id]
            function = self.function_instruction + answer
            self.encoded.append((ids, labels, function))
        if len(dimensions) != 1:
            raise ValueError('缓存特征宽度不一致')
        if {r['split'] for r in self.rows} != {'train', 'validation'}:
            raise ValueError('冻结复现配方要求同时提供 train 和 validation')
        self.source_dim = dimensions.pop()
        # 与旧脚本一致，统一使用全体案例的最大文本宽度。
        self.text_width = max(len(x[0]) for x in self.encoded)
        self.function_width = max(len(x[2]) for x in self.encoded)
        self.fingerprint = hashlib.sha256((file_digest(cfg.data.cases_json)
                                          + file_digest(cfg.data.cached_features)
                                          + json.dumps(tokenizer.get_vocab(), sort_keys=True)
                                          + str(self.encoded)).encode()).hexdigest()

    def collate(self, indices):
        """选中案例并补齐；unknown 位置不进入定位监督。"""
        batch_size = len(indices)
        length = max(len(self.features[self.rows[i]['protein_id']]) for i in indices)
        pad = self.tokenizer.pad_token_id
        ids = torch.full((batch_size, self.text_width), pad, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        text_mask = torch.zeros_like(ids)
        function = torch.full((batch_size, self.function_width), pad, dtype=torch.long)
        function_mask = torch.zeros_like(function)
        features = torch.zeros(batch_size, length, self.source_dim)
        mask = torch.zeros(batch_size, length, dtype=torch.bool)
        region = torch.zeros(batch_size, length)
        supervised = torch.zeros(batch_size, length, dtype=torch.bool)
        for j, i in enumerate(indices):
            row = self.rows[i]
            tensor = self.features[row['protein_id']]
            features[j, :len(tensor)] = tensor
            mask[j, :len(tensor)] = True
            region[j, row['region_positions']] = 1
            negative = row.get('negative_positions')
            if negative is None:
                supervised[j, :len(tensor)] = True
            else:
                supervised[j, row['region_positions'] + negative] = True
            a, b, c = self.encoded[i]
            ids[j, :len(a)] = torch.tensor(a)
            labels[j, :len(b)] = torch.tensor(b)
            text_mask[j, :len(a)] = 1
            function[j, :len(c)] = torch.tensor(c)
            function_mask[j, :len(c)] = 1
        return {'features': features, 'feature_mask': mask, 'region_mask': region,
                'generation_ids': torch.tensor(self.instruction, dtype=torch.long).expand(batch_size, -1),
                'region_features': torch.stack([self.features[self.rows[i]['protein_id']][
                    self.rows[i]['region_positions']].mean(0) for i in indices]),
                'supervision_mask': supervised, 'input_ids': ids, 'labels': labels,
                'attention_mask': text_mask, 'function_ids': function, 'function_mask': function_mask,
                'protein_ids': [self.rows[i]['protein_id'] for i in indices],
                'text_keys': [self.rows[i]['text'] for i in indices]}

    def build(self, cfg, rank=0, world=1, data_parallel_size=None):
        """DataBundle 接入统一 Trainer，不再随机重划原实验数据。

        data_parallel_size 是**真正分摊数据**的副本数，默认为 world（纯 DP）。
        Megatron TP 下 world 个进程其实是同一模型的张量分片，必须传 1：
        否则训练各 rank 看到不同 batch，验证也会被切碎导致某些 rank 无批次，
        并在 backend.average() 的集合通信处失配。
        """
        dp = world if data_parallel_size is None else data_parallel_size
        if not 0 <= dp <= world or (dp and world % dp):
            raise ValueError(f'data_parallel_size={dp} 必须整除 world={world}')
        split = {s: [i for i, row in enumerate(self.rows) if row['split'] == s]
                 for s in ('train', 'validation')}
        train, val = split['train'], split['validation']
        if cfg.train.sampling == 'replacement':
            base = ReplacementSampler(len(train),
                                      cfg.train.steps*cfg.train.grad_accum*cfg.data.batch_size,
                                      cfg.train.seed+10000, 0, dp)
            sampler = ReplicatedSampler(base) if dp == 1 else ReplacementSampler(
                len(train), cfg.train.steps*cfg.train.grad_accum*cfg.data.batch_size,
                cfg.train.seed+10000, rank, dp)
        else:
            sampler = DistributedSampler(train, num_replicas=max(dp, 1),
                                         rank=rank if dp > 1 else 0,
                                         seed=cfg.train.seed, shuffle=True)
        common = dict(batch_size=cfg.data.batch_size, num_workers=cfg.data.num_workers,
                      collate_fn=self.collate, drop_last=False)
        train_loader = DataLoader(train, sampler=sampler,
                                  generator=torch.Generator().manual_seed(cfg.train.seed), **common)
        # 验证集同样按数据副本切分：TP 下每个 rank 必须跑完整验证集，否则批次不一致。
        val_loader = DataLoader(val, sampler=list(range(rank if dp > 1 else 0, len(val), max(dp, 1))),
                                generator=torch.Generator().manual_seed(cfg.train.seed+1), **common)
        return DataBundle(train_loader, val_loader, self.fingerprint, split)


def region_control_index(rows, index):
    """找同蛋白、同 split、不同描述且残基集合不重叠的区域，缺少对照则返回 None。"""
    original = rows[index]
    selected = set(original['region_positions'])
    for j, row in enumerate(rows):
        if (row['protein_id'] == original['protein_id'] and row['split'] == original['split']
                and row['text'] != original['text']
                and selected.isdisjoint(row['region_positions'])):
            return j
    return None
