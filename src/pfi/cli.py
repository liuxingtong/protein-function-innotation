"""你在终端输入 pfi 命令后，程序从这里开始决定做什么。

    pfi smoke          用程序生成的假数据试跑几步，检查流程能不能运行
    pfi inspect        看模型每个部分有多少个参数，哪些参数会参与学习
    pfi train          按指定配置开始训练
    pfi megatron-smoke 检查 Megatron 能不能建立模型并完成一次计算

建议先读文件下面的 main()，再看它选择的 _cmd_xxx() 函数。
例如输入 pfi train --config configs/h200.yaml 后：
    main() 读懂命令 → _cmd_train() 准备设置 → train() 开始训练

这里主要负责“接收命令、准备设置、调用函数”。
模型怎么计算在 model.py；训练怎么一步步进行在 train.py。
"""
# 让 Python 先记下函数旁边的类型说明，不在导入文件时立即计算这些说明。
from __future__ import annotations

import argparse  # 帮我们读懂终端输入，比如 --steps 20。
import sys       # 用来在程序结束时告诉终端：这次是否成功。

# 从旁边的 config.py 取出 Config，它负责读取和保存模型、训练等设置。
from .config import Config


def _cmd_smoke(args: argparse.Namespace) -> int:
    """执行 pfi smoke：先用假数据训练几步，看看程序能不能跑通。

    args 装着你在终端提供的选项。例如 --steps 20 会变成 args.steps = 20。
    这个函数准备好试跑设置，再把设置交给 train()。
    最后返回 0，表示正常完成；如果中途出错，程序会报告错误。
    """
    # 用到训练功能时，才读取 train.py；仅查看命令帮助时就不必加载它。
    from .train import train

    # 如果给了 --config，就读取那个配置文件；没给就用程序自带的设置。
    cfg = Config.load(args.config)
    # 不去找真实数据文件，改用程序临时生成的假蛋白质和功能描述。
    # build_dataset() 看到这里是空字符串 ""，就会走生成假数据的分支。
    cfg.data.jsonl_glob = ""
    cfg.data.protein1m_root = ""  # smoke 始终使用合成数据，不继承真实数据入口。
    cfg.train.resume = ""        # smoke 从头检查，不意外接着旧实验跑。
    # --size 指定生成多少条假样本。
    cfg.data.synthetic_size = args.size
    # 每次把 8 条样本一起交给模型处理。
    cfg.data.batch_size = 8
    # 由当前进程自己准备数据，不另外启动帮忙读取数据的进程。
    cfg.data.num_workers = 0
    # --steps 指定更新几次参数；每次可以累积 grad_accum 批。
    cfg.train.steps = args.steps
    # 前两次更新逐渐升高学习率。
    cfg.train.warmup_steps = 2
    # 每更新一次参数，就打印一次训练情况。
    cfg.train.log_every = 1
    # 试跑关闭周期验证和周期保存，结束时仍保留 last.pt。
    cfg.train.eval_every = 0
    cfg.train.save_every = 0
    cfg.train.val_fraction = 0
    # 试跑结束后，把模型等训练记录保存到这个目录。
    cfg.train.ckpt_dir = "runs/smoke"
    # 把上面准备好的设置交给训练函数。这里才真正开始训练。
    # 模型仍由配置决定；当前统一训练入口使用 tiny 解码器做功能检查。
    train(cfg)
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    """执行 pfi inspect：看看模型每个部分有多大，哪些部分会学习。

    参数就是模型内部的数字；训练时，程序会调整其中允许修改的数字。
    params 显示数字总数，trainable 显示允许训练调整的数字数量。
    这里只建立模型、统计数量，不开始训练；建立模型时仍可能下载或读取权重。
    """
    from .modeling import ProteinFunctionModel

    cfg = Config.load(args.config)
    # 只拿设置里的“模型部分”来建立模型；此时还没有把样本送进去计算。
    model = ProteinFunctionModel(cfg.model)
    total = 0
    # 打印表头。<24 表示左对齐并预留 24 个字符；>14 表示右对齐并预留 14 个。
    print(f"{'module':<24}{'params':>14}{'trainable':>14}")
    # "-" * 52 会得到连续 52 个横线，用来分隔表头和数据。
    print("-" * 52)
    # 逐个取出模型的大部件，例如 encoder、decoder。
    # name 是部件名字，child 是那个部件；两者一起从 named_children() 中取出。
    for name, child in model.named_children():
        # 遍历这个部件里的参数，数出每个参数含多少个数字，再全部加起来。
        # p.numel() 负责计数，sum() 负责相加；这里统计的是数字个数，不是内存大小。
        n = sum(p.numel() for p in child.parameters())
        # 只统计 requires_grad 为 True 的参数，也就是允许训练调整的参数。
        # 不允许修改的参数仍会计入上面的 n，但不会计入这里的 t。
        t = sum(p.numel() for p in child.parameters() if p.requires_grad)
        total += n
        # 打印这个部件的统计结果。数字格式里的逗号会把 10000 显示成 10,000。
        print(f"{name:<24}{n:>14,}{t:>14,}")
    print("-" * 52)
    print(f"{'total':<24}{total:>14,}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    """执行 pfi train：先读配置，再根据终端输入的选项修改设置，最后训练。

    比如配置文件写了训练 100 步，但你又输入 --steps 20，就改成 20 步。
    没有额外指定的设置，继续使用配置文件里的值。
    """
    from .train import train

    cfg = Config.load(args.config)
    # 如果输入了 --data，就用它指定的数据路径；没输入就保留配置文件里的路径。
    # if 后面放字符串时：空字符串表示“不满足”，有内容的字符串表示“满足”。
    if args.data:
        cfg.data.jsonl_glob = args.data
    # 如果输入了 --proteins，就从这个文件查找样本对应的蛋白质序列。
    if args.proteins:
        cfg.data.proteins_jsonl = args.proteins
    # 如果输入了非零的 --steps，就改用这个步数；没输入时默认是 0，不修改。
    # 注意：负数也不等于 0，所以这里没有拦住负数，并不是在检查步数是否合法。
    if args.steps:
        cfg.train.steps = args.steps
    # 如果输入了 --ckpt-dir，就改用这个保存目录。
    # 终端里的名字是 --ckpt-dir，在 Python 中会变成 args.ckpt_dir。
    if args.ckpt_dir:
        cfg.train.ckpt_dir = args.ckpt_dir
    if args.resume:
        # 恢复的步数、数据位置和优化器状态由检查点层一起读取。
        cfg.train.resume = args.resume
    train(cfg)
    return 0


def _cmd_megatron(args: argparse.Namespace) -> int:
    """执行 pfi megatron-smoke：检查 Megatron 模型能否建立并计算一次。

    具体检查写在 megatron_backend.py，这里只负责调用。
    它不做完整训练，也不读取训练配置文件；需要可用的 GPU 等运行条件。
    args 虽然没用到，但仍保留，让它和其他命令一样都能用 func(args) 调用。
    """
    from .megatron_backend import smoke

    smoke()
    return 0


def _cmd_backends(args: argparse.Namespace) -> int:
    """列出每个后端真实可用的能力，区分训练入口与并行正确性检查。"""
    import json
    from .infra.backends import BACKENDS
    print(json.dumps(BACKENDS, ensure_ascii=False, indent=2))
    return 0


def _cmd_parity(args: argparse.Namespace) -> int:
    """交给已验证的 Megatron TP 对齐检查；需要用 torchrun 在 GPU 环境启动。"""
    from .megatron_parity import main as parity
    parity(['--out', args.out])
    return 0


def main(argv: list[str] | None = None) -> int:
    """读懂你输入的命令，再调用对应的函数。

    平时输入 pfi train ... 时，不用自己传 argv，程序会从终端读取。
    也可以在 Python 中调用 main(["inspect"])，相当于输入 pfi inspect。
    list[str] | None 说明 argv 可以是文字列表，也可以不提供。
    -> int 说明这个函数最后返回一个整数：这里用 0 表示正常完成。
    """
    # 建一个读命令的工具：帮助信息里用 pfi 作为名字，并显示后面的说明文字。
    parser = argparse.ArgumentParser(prog="pfi", description="蛋白功能注释模型骨架")
    # 允许用户在 pfi 后面选择 smoke、inspect、train 等命令。
    # dest="cmd" 会把选择记在 args.cmd 里；required=True 表示必须选一个。
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 开始规定 smoke 命令可以接收哪些选项。
    # 后面重复使用变量 p，是为了给其他命令分别设置选项。
    p = sub.add_parser("smoke", help="最小闭环")
    # --config 用来提供配置文件路径；default=None 表示没输入时就记为 None。
    p.add_argument("--config", default=None)
    # type=int 把终端中的文字 "20" 转成数字 20；没输入 --steps 就默认用 20。
    p.add_argument("--steps", type=int, default=20)
    # 没输入 --size 时，默认生成 256 条假样本。
    p.add_argument("--size", type=int, default=256)
    # 记住：用户选择 smoke 时，就交给 _cmd_smoke 处理。
    # 此处没有括号，所以只是记住这个函数，现在还不会运行它。
    p.set_defaults(func=_cmd_smoke)

    # inspect 允许提供配置文件；没提供时就查看默认配置对应的模型。
    p = sub.add_parser("inspect", help="打印参数量")
    p.add_argument("--config", default=None)
    p.set_defaults(func=_cmd_inspect)

    # train 必须提供配置文件；其余选项可以不填，继续用文件里的设置。
    p = sub.add_parser("train", help="正式训练")
    p.add_argument("--config", required=True)
    p.add_argument("--data", default="")
    p.add_argument("--proteins", default="")
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--ckpt-dir", default="")
    p.add_argument("--resume", default="", help="从同配置、同数据的检查点继续")
    p.set_defaults(func=_cmd_train)

    # 这个检查命令没有额外选项，选它以后直接交给 _cmd_megatron 处理。
    p = sub.add_parser("megatron-smoke", help="验证 Megatron-Core")
    p.set_defaults(func=_cmd_megatron)

    p = sub.add_parser("backends", help="查看各训练后端的接入进度")
    p.set_defaults(func=_cmd_backends)

    p = sub.add_parser("megatron-parity", help="检查 Megatron TP1/TP2 数值和梯度对齐")
    p.add_argument("--out", required=True)
    p.set_defaults(func=_cmd_parity)

    # 真正读取命令，把每个选项存进 args，例如 args.steps、args.config。
    # 输入格式不对时会在这里报错；输入 --help 时会显示帮助，然后结束。
    args = parser.parse_args(argv)
    # 前面已经记住每个命令该找谁处理，现在运行它，并把 args 交给它。
    # 例如选择 train，这句就相当于执行 _cmd_train(args)。
    # 函数名前的 _cmd_ 只是方便人辨认的名字，没有额外的 Python 功能。
    return args.func(args)


# 直接用 python -m pfi.cli 运行这个文件时，执行下面这行。
# 如果其他文件只是 import 它，就先不自动开始运行 main()。
# 安装后直接输入 pfi，则由 pyproject.toml 中登记的入口找到 main()。
if __name__ == "__main__":
    # main() 返回 0，终端就知道程序正常结束；非零通常表示出了问题。
    sys.exit(main())
