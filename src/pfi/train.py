"""训练层：优化器、学习率、训练循环、checkpoint。

设计原则：能单卡跑，也能 torchrun 多卡跑；Megatron 的 TP/PP 不在这里，
它走 megatron_backend.py，属于第二阶段。
"""
from __future__ import annotations

import math
import os
import time
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import Config
from .data import build_dataset, collate
from .losses import compute_loss
from .model import ProteinFunctionModel


# --------------------------------------------------------------------------- #
# 优化器与学习率
# --------------------------------------------------------------------------- #
def configure_optim(model: torch.nn.Module, cfg: Config):
    """权重衰减只作用在 2 维以上的参数上（矩阵），bias/LayerNorm 不衰减。"""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (decay if param.dim() >= 2 else no_decay).append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.train.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.train.lr,
        betas=cfg.train.betas,
    )


def lr_at(step: int, cfg: Config) -> float:
    """线性 warmup + cosine 衰减。"""
    warmup = max(1, cfg.train.warmup_steps)
    if step < warmup:
        return cfg.train.lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, cfg.train.steps - warmup)
    return cfg.train.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


# --------------------------------------------------------------------------- #
# 训练循环
# --------------------------------------------------------------------------- #
def _move(batch: dict, device: torch.device) -> dict:
    return {
        k: (v.to(device) if torch.is_tensor(v) else v)
        for k, v in batch.items()
    }


def evaluate(model: torch.nn.Module, loader: DataLoader, cfg: Config) -> dict[str, float]:
    was_training = model.training
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    with torch.no_grad():
        for batch in loader:
            batch = _move(batch, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
            outputs = model(batch)
            _, stats = compute_loss(outputs, batch, cfg.loss)
            for k, v in stats.items():
                totals[k] = totals.get(k, 0.0) + v
            count += 1
    model.train(was_training)
    return {k: v / max(1, count) for k, v in totals.items()}


def train(cfg: Config) -> dict[str, float]:
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world > 1

    if distributed and not torch.distributed.is_initialized():
        torch.distributed.init_process_group("nccl", init_method="env://")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")

    torch.manual_seed(cfg.train.seed + rank)

    dataset = build_dataset(cfg.data, seed=cfg.train.seed)
    loader = DataLoader(
        dataset,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        collate_fn=partial(collate, cfg=cfg.data),
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
    )

    model = ProteinFunctionModel(cfg.model).to(device)
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank] if device.type == "cuda" else None
        )

    optim = configure_optim(model, cfg)
    use_amp = cfg.train.bf16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and not cfg.train.bf16)

    ckpt_dir = Path(cfg.train.ckpt_dir)
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    step = 0
    running: dict[str, float] = {}
    started = time.time()
    model.train()

    while step < cfg.train.steps:
        for batch in loader:
            if step >= cfg.train.steps:
                break
            batch = _move(batch, device)

            for group in optim.param_groups:
                group["lr"] = lr_at(step, cfg)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                outputs = model(batch)
                loss, stats = compute_loss(outputs, batch, cfg.loss)
                loss = loss / cfg.train.grad_accum

            if use_amp and not cfg.train.bf16:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % cfg.train.grad_accum == 0:
                if cfg.train.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                if use_amp and not cfg.train.bf16:
                    scaler.step(optim)
                    scaler.update()
                else:
                    optim.step()
                optim.zero_grad(set_to_none=True)

            for k, v in stats.items():
                running[k] = running.get(k, 0.0) + v
            step += 1

            if rank == 0 and step % cfg.train.log_every == 0:
                avg = {k: v / cfg.train.log_every for k, v in running.items()}
                elapsed = time.time() - started
                print(
                    f"step {step:5d} | loss {avg['loss']:.4f} "
                    f"| ce {avg['ce']:.4f} | ctr {avg['ctr']:.4f} "
                    f"| loc {avg['loc']:.4f} | cyc {avg['cycle']:.4f} "
                    f"| lr {lr_at(step, cfg):.2e} | {elapsed / step * 1000:.0f} ms/step",
                    flush=True,
                )
                running = {}

            if rank == 0 and step % cfg.train.eval_every == 0:
                save_checkpoint(ckpt_dir / f"step_{step}.pt", model, optim, step, cfg.to_dict())

    if rank == 0:
        save_checkpoint(ckpt_dir / "last.pt", model, optim, step, cfg.to_dict())
        print(f"done: {step} steps, ckpt -> {ckpt_dir}", flush=True)

    if distributed:
        torch.distributed.destroy_process_group()
    return {"steps": step}


def save_checkpoint(path: Path, model, optim, step: int, config: dict) -> None:
    raw = model.module if hasattr(model, "module") else model
    torch.save(
        {"model": raw.state_dict(), "optim": optim.state_dict(), "step": step, "config": config},
        path,
    )


def select_ckpt(reports: list[dict], rule: str = "last") -> dict:
    """默认拿最后一个；rule='best_cycle' 时按循环损失挑。"""
    if not reports:
        raise ValueError("没有可选的 checkpoint")
    if rule == "best_cycle":
        return min(reports, key=lambda r: r.get("cycle", float("inf")))
    return reports[-1]
