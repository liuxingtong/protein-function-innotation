"""后端层：把设备、进程组和同步规则与研究模型分开。

第一阶段提供 torch 单卡/CPU/DDP。FSDP2 和 Megatron 完整训练仍在接入清单，
选中它们会明确报错，避免配置写了一个后端却实际运行另一个。
"""
import os
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


BACKENDS = {
    'torch': {'training': True, 'parallel': ['single', 'ddp'], 'status': 'ready'},
    'fsdp2': {'training': False, 'parallel': ['fsdp'], 'status': 'planned'},
    # TP1/TP2 训练循环已与 torch 后端对齐：关裁剪 10 步梯度相对差 ≤6e-4（多数 1e-6）。
    # 数据分片按 data_parallel_size 而非进程数切分，TP 各 rank 共享同一批数据。
    # 注意 grad_clip 应与梯度范数匹配：强裁剪使更新幅度只由梯度方向决定，
    # 会把 fp32 方向噪声经 AdamW 二阶归一化放大成宏观轨迹分叉。
    'megatron': {'training': True, 'parallel': ['tp'], 'status': 'accepted-tp1-tp2-fp32'},
}


def resolve_backend(name, device='auto'):
    """把配置中的名字变成后端；拼错或未接通时在加载数据前报错。"""
    if name not in BACKENDS:
        raise ValueError(f'未知后端 {name}，可选：{list(BACKENDS)}')
    if not BACKENDS[name]['training']:
        raise NotImplementedError(f'{name} 完整训练尚未接通')
    if name == 'megatron':
        from .megatron_backend import MegatronBackend
        return MegatronBackend(device)
    return TorchBackend(device)


class TorchBackend:
    """管理普通 PyTorch 模型；每个 DDP 进程仍持有完整模型。"""
    def __init__(self, device='auto'):
        if device not in ('auto', 'cpu', 'cuda'):
            raise ValueError('device 只能是 auto、cpu 或 cuda')
        self.requested_device = device
        self.owns_group = False
        self.rank = 0
        self.world = 1
        self.device = torch.device('cpu')

    @property
    def data_parallel_size(self):
        """真正分摊数据的副本数；torch 后端每个进程都是独立数据副本。"""
        return self.world

    def setup(self):
        """torchrun 提供 rank 环境变量；只有本后端创建的进程组才由它销毁。"""
        self.world = int(os.environ.get('WORLD_SIZE', 1))
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        if self.requested_device == 'cuda' and not torch.cuda.is_available():
            raise ValueError('指定了 cuda，但当前环境没有可用的 CUDA')
        if self.requested_device != 'cpu' and torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            self.device = torch.device('cuda', local_rank)
        if self.world > 1 and not dist.is_initialized():
            dist.init_process_group('nccl' if self.device.type == 'cuda' else 'gloo')
            self.owns_group = True
        if dist.is_initialized():
            self.rank, self.world = dist.get_rank(), dist.get_world_size()

    def prepare(self, model):
        """先搬设备，再套 DDP；CPU 测试不提供 GPU 编号。"""
        model = model.to(self.device)
        if self.world > 1:
            model = DistributedDataParallel(model, find_unused_parameters=True, device_ids=[self.device.index]
                                           if self.device.type == 'cuda' else None)
        return model

    def accumulation_context(self, model, synchronize):
        """累积前几批先不通信，最后一批 backward 再一次同步全部梯度。"""
        return model.no_sync() if self.world > 1 and not synchronize else nullcontext()

    def average(self, totals, count):
        """汇总各卡统计和样本数；空验证分片也会参加这一次通信。"""
        keys = sorted(totals)
        if self.world > 1:
            all_keys = [None] * self.world
            dist.all_gather_object(all_keys, keys)
            keys = sorted({key for part in all_keys for key in part})
        values = torch.tensor([totals.get(k, 0.) for k in keys] + [count],
                              dtype=torch.float64, device=self.device)
        if self.world > 1:
            dist.all_reduce(values)
        if values[-1] == 0:
            return {}
        return {k: float(values[i] / values[-1]) for i, k in enumerate(keys)}

    def check_finite(self, loss):
        """有一张卡的损失为 NaN/Inf 时，全体一起停止，避免其余卡等待梯度通信。"""
        valid = torch.isfinite(loss.detach()).all().to(device=self.device, dtype=torch.int32)
        if self.world > 1:
            dist.all_reduce(valid, op=dist.ReduceOp.MIN)
        if not valid.item():
            raise FloatingPointError('至少一个进程的损失为 NaN 或 Inf，停止本次训练')

    def total(self, count):
        """得到所有 rank 的监督总量，避免长短答案在多卡上被等权平均。"""
        value = torch.tensor(float(count), dtype=torch.float64, device=self.device)
        if self.world > 1:
            dist.all_reduce(value)
        return float(value)

    def close(self):
        """退出时释放自己创建的通信组，不破坏调用方已经建立的组。"""
        if self.owns_group and dist.is_initialized():
            dist.destroy_process_group()
            self.owns_group = False


def unwrap(model):
    """只剥掉 DDP 包装，取出真正的模型；不按任意 module 属性猜测。"""
    return model.module if isinstance(model, DistributedDataParallel) else model
