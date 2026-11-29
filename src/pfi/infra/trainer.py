"""训练层：统一调度数据、模型、损失、优化器、评估和检查点。

研究模型只负责 forward；objective 负责把输出变成损失。
Trainer 负责什么时候更新、什么时候验证、从哪里继续。
"""
import json
from pathlib import Path
import random

import torch

from ..data import build_dataset
from ..modeling import compute_loss
from ..modeling import ProteinFunctionModel
from .backends import resolve_backend, unwrap
from .checkpoint import capture_rng, restore_rng, save, load
from .data import build_loaders
from .optim import configure_optim, lr_at


def move_batch(batch, device):
    """只把张量搬到设备；蛋白编号、原始文本等列表仍保留原样。"""
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def accumulate(totals, stats, size):
    """标量按样本数累加；张量与内部列表原样收集，供 finalize 合并后算排序指标。

    排序指标不能按批平均，所以张量既不能求和也不能除，只能保留原有顺序。
    以下划线开头的键是 objective 内部中间量（如定位分数、分组 id），同样不参与数值汇总。
    """
    for key, value in stats.items():
        if torch.is_tensor(value):
            totals.setdefault(key, []).extend([value])
        elif isinstance(value, list):
            totals.setdefault(key, []).extend(value)
        else:
            totals[key] = totals.get(key, 0.) + value * size


def evaluate(model, loader, cfg, backend, objective=compute_loss):
    """只计算验证损失；恢复原来的模式和随机状态，不影响后续训练。"""
    was_training = model.training
    rng = capture_rng(backend.device)
    totals, count = {}, 0
    # 验证不经过 DDP，避免某张卡没有验证批次却被别的卡等待广播。
    raw = unwrap(model)
    model.eval()
    try:
        with torch.no_grad():
            if loader is not None:
                for batch in loader:
                    batch = move_batch(batch, backend.device)
                    with torch.autocast(backend.device.type, dtype=torch.bfloat16,
                                        enabled=cfg.train.bf16 and backend.device.type == 'cuda'):
                        _, stats = objective(raw(batch), batch, cfg.loss)
                    accumulate(totals, stats, len(batch['protein_ids']))
                    count += len(batch['protein_ids'])
        # 张量类统计（定位分数）不能跨卡数值归约，由 finalize 在本卡合并计算；
        # 只把标量交给 average。
        scalar = {k: v for k, v in totals.items() if not isinstance(v, list)}
        merged = backend.average(scalar, count)
        merged.update({k: v for k, v in totals.items() if isinstance(v, list)})
        stats = merged
        return objective.finalize(stats) if hasattr(objective, 'finalize') else stats
    finally:
        model.train(was_training)
        restore_rng(rng, backend.device)


class Trainer:
    """默认训练蛋白模型；也可以传入别的模型、损失和 ProteinSample 数据。"""
    def __init__(self, cfg, model=None, objective=None, dataset=None, data_builder=None):
        self.cfg = cfg
        self.model = model
        self.objective = objective if objective is not None else compute_loss
        self.dataset = dataset
        self.data_builder = data_builder

    def _validate(self):
        """在创建通信组和读模型之前，检查会让循环不前进或数值异常的配置。"""
        train = self.cfg.train
        for name in ('steps', 'grad_accum', 'log_every'):
            if getattr(train, name) < 1:
                raise ValueError(f'{name} 必须为正数')
        for name in ('eval_every', 'save_every', 'warmup_steps', 'grad_clip'):
            if getattr(train, name) < 0:
                raise ValueError(f'{name} 不能为负数')
        # 原 data.collate 是字节编号；不能把它直接当作 Qwen tokenizer 的输出。
        if train.recipe not in ('pfi', 'shared_llm'):
            raise ValueError('recipe 只能是 pfi 或 shared_llm')
        if train.lr_schedule not in ('constant', 'cosine') or train.sampling not in ('epoch', 'replacement'):
            raise ValueError('学习率或采样策略无效')
        if train.recipe == 'pfi' and train.sampling != 'epoch':
            raise ValueError('replacement 采样当前用于 shared_llm 复现配方')
        if train.recipe == 'pfi' and self.model is None and self.cfg.model.decoder_kind != 'tiny':
            raise ValueError('pfi 配方支持 tiny 解码器；HF 生成请使用 train.recipe=shared_llm，'
                             'Megatron 请先用 megatron-parity 验证')

    def fit(self, max_updates=None):
        """执行训练；max_updates 只用于在既定训练计划中提前保存退出，不改学习率计划。"""
        self._validate()
        if max_updates is not None and max_updates < 1:
            raise ValueError('max_updates 必须为正数')
        backend = resolve_backend(self.cfg.train.backend, self.cfg.train.device)
        try:
            backend.setup()
            return self._fit(backend, max_updates)
        finally:
            backend.close()

    def _fit(self, backend, max_updates):
        """完成准备和训练。try/finally 由 fit() 保证错误退出时也释放进程组。"""
        cfg = self.cfg
        torch.manual_seed(cfg.train.seed)
        random.seed(cfg.train.seed)
        if cfg.train.recipe == 'shared_llm' and self.model is None:
            from ..shared_recipe import build_recipe
            self.model, self.objective, self.data_builder = build_recipe(
                cfg, backend.device, cfg.train.backend)
        if self.data_builder is not None:
            # 数据副本数与进程数不同：Megatron TP 下多个进程必须看到同一批数据。
            data = self.data_builder(cfg, backend.rank, backend.world,
                                     backend.data_parallel_size)
        else:
            dataset = self.dataset if self.dataset is not None else build_dataset(cfg.data, cfg.train.seed)
            data = build_loaders(dataset, cfg, backend.rank, backend.world)
        model = self.model if self.model is not None else ProteinFunctionModel(cfg.model)
        model = backend.prepare(model)
        optimizer = configure_optim(model, cfg)
        # 各卡模型参数相同，dropout 使用各卡自己的随机流。
        torch.manual_seed(cfg.train.seed + backend.rank)
        random.seed(cfg.train.seed + backend.rank)
        state = {'step': 0, 'micro_steps': 0, 'epoch': 0, 'batch_offset': 0}
        if cfg.train.resume:
            state = load(cfg.train.resume, model, optimizer, cfg, data, backend)
        directory = Path(cfg.train.ckpt_dir)
        if backend.rank == 0:
            directory.mkdir(parents=True, exist_ok=True)
            (directory/'manifest.json').write_text(json.dumps({
                'config': cfg.to_dict(), 'world': backend.world,
                'data_fingerprint': data.fingerprint, 'split': data.split,
                'torch_version': str(torch.__version__),
                'trainable_parameters': [n for n,p in unwrap(model).named_parameters() if p.requires_grad],
                'model_provenance': getattr(unwrap(model), 'provenance', {}),
                'counter_unit': 'optimizer_updates'}, ensure_ascii=False, indent=2))
        loader = data.train_loader
        loader.sampler.set_epoch(state['epoch'])
        iterator = iter(loader)
        # 从保存的 epoch 排列里跳过已经处理的批。样本本身须为确定性读取。
        for _ in range(state['batch_offset']):
            next(iterator)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        target = min(cfg.train.steps, max_updates) if max_updates is not None else cfg.train.steps
        while state['step'] < target:
            current_lr = lr_at(state['step'], cfg)
            for group in optimizer.param_groups:
                group['lr'] = current_lr
            totals, count = {}, 0
            window = []
            for micro in range(cfg.train.grad_accum):
                try:
                    batch = next(iterator)
                except StopIteration:
                    state['epoch'] += 1
                    state['batch_offset'] = 0
                    loader.sampler.set_epoch(state['epoch'])
                    iterator = iter(loader)
                    batch = next(iterator)
                # 先取齐本次更新的微批，才能知道尾批在总样本中应占多少。
                window.append(batch)
                state['batch_offset'] += 1
            # 生成配方按答案 token 数加权；普通研究损失维持样本均值。
            weight = getattr(self.objective, 'weight', lambda b: len(b['protein_ids']))
            window_size = backend.total(sum(weight(batch) for batch in window))
            if window_size <= 0:
                raise ValueError('本次更新没有有效监督目标')
            for micro, batch in enumerate(window):
                size = len(batch['protein_ids'])
                batch = move_batch(batch, backend.device)
                synchronize = micro == cfg.train.grad_accum - 1
                # no_sync 必须包住 forward 和 backward，两者缺一不可。
                with backend.accumulation_context(model, synchronize):
                    with torch.autocast(backend.device.type, dtype=torch.bfloat16,
                                        enabled=cfg.train.bf16 and backend.device.type == 'cuda'):
                        loss, stats = self.objective(model(batch), batch, cfg.loss)
                        # DDP 会再除以 world；先乘 world，得到全局监督量的正确均值。
                        loss = loss * (backend.world * weight(batch) / window_size)
                    backend.check_finite(loss)
                    loss.backward()
                accumulate(totals, stats, size)
                count += size
                state['micro_steps'] += 1
            if cfg.train.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            state['step'] += 1
            step = state['step']
            if step % cfg.train.log_every == 0:
                scalar = {k: v for k, v in totals.items() if not isinstance(v, list)}
                stats = backend.average(scalar, count)
                stats.update({k: v for k, v in totals.items() if isinstance(v, list)})
                if hasattr(self.objective, 'finalize'):
                    stats = self.objective.finalize(stats)
                self._record(directory, backend, event='train', step=step,
                             micro_steps=state['micro_steps'], lr=current_lr, **stats)
            if data.val_loader is not None and cfg.train.eval_every and step % cfg.train.eval_every == 0:
                stats = evaluate(model, data.val_loader, cfg, backend, self.objective)
                self._record(directory, backend, event='eval', step=step, **stats)
            if cfg.train.save_every and step % cfg.train.save_every == 0:
                save(directory/f'step_{step}.pt', model, optimizer, state, cfg, data, backend)
        save(directory/'last.pt', model, optimizer, state, cfg, data, backend)
        self.model = unwrap(model)
        return {**state, 'steps': state['step'], 'checkpoint': str(directory/'last.pt')}

    @staticmethod
    def _record(directory, backend, **record):
        """rank 0 同时打印与写 JSONL，每行是一条独立记录，方便之后画图。"""
        if backend.rank == 0:
            line = json.dumps(record, ensure_ascii=False, allow_nan=False)
            with (directory/'metrics.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(line + '\n')
            print(line, flush=True)
