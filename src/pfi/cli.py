"""命令行入口：

    pfi smoke          最小闭环，30 秒内跑完，不需要数据和 GPU
    pfi inspect        打印每个模块的参数量，用来确认冻结范围
    pfi train          正式训练
    pfi megatron-smoke 在 H 集群上验证 Megatron-Core 能建模型
"""
from __future__ import annotations

import argparse
import sys

from .config import Config


def _cmd_smoke(args: argparse.Namespace) -> int:
    from .train import train

    cfg = Config.load(args.config)
    cfg.data.jsonl_glob = ""
    cfg.data.synthetic_size = args.size
    cfg.data.batch_size = 8
    cfg.data.num_workers = 0
    cfg.train.steps = args.steps
    cfg.train.warmup_steps = 2
    cfg.train.log_every = 1
    cfg.train.eval_every = 10**9
    cfg.train.ckpt_dir = "runs/smoke"
    train(cfg)
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    from .model import ProteinFunctionModel

    cfg = Config.load(args.config)
    model = ProteinFunctionModel(cfg.model)
    total = 0
    print(f"{'module':<24}{'params':>14}{'trainable':>14}")
    print("-" * 52)
    for name, child in model.named_children():
        n = sum(p.numel() for p in child.parameters())
        t = sum(p.numel() for p in child.parameters() if p.requires_grad)
        total += n
        print(f"{name:<24}{n:>14,}{t:>14,}")
    print("-" * 52)
    print(f"{'total':<24}{total:>14,}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from .train import train

    cfg = Config.load(args.config)
    if args.data:
        cfg.data.jsonl_glob = args.data
    if args.proteins:
        cfg.data.proteins_jsonl = args.proteins
    if args.steps:
        cfg.train.steps = args.steps
    if args.ckpt_dir:
        cfg.train.ckpt_dir = args.ckpt_dir
    train(cfg)
    return 0


def _cmd_megatron(args: argparse.Namespace) -> int:
    from .megatron_backend import smoke

    smoke()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pfi", description="蛋白功能注释模型骨架")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("smoke", help="最小闭环")
    p.add_argument("--config", default=None)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--size", type=int, default=256)
    p.set_defaults(func=_cmd_smoke)

    p = sub.add_parser("inspect", help="打印参数量")
    p.add_argument("--config", default=None)
    p.set_defaults(func=_cmd_inspect)

    p = sub.add_parser("train", help="正式训练")
    p.add_argument("--config", required=True)
    p.add_argument("--data", default="")
    p.add_argument("--proteins", default="")
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--ckpt-dir", default="")
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("megatron-smoke", help="验证 Megatron-Core")
    p.set_defaults(func=_cmd_megatron)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
