"""Megatron TP 训练后端：把 Megatron 的并行生命周期包成 Trainer 认识的接口。

与 TorchBackend 的区别：
- 参数被 TP 切分，不能套 torch DDP，因此 prepare() 不做包装；
- 进程组、model parallel、Megatron RNG 的顺序必须固定；
- 统计归约只在 DP 维度做；TP 组内各 rank 看到的是同一批数据，不能重复累加。

只在 TP=1/2、PP=1、单节点时启用；其它组合明确报错，不做隐式降级。
"""
import os

import torch
import torch.distributed as dist
from contextlib import nullcontext


class MegatronBackend:
    """Megatron 模型的并行管理；模型本身在 shared_recipe 里用适配器构建。"""

    def __init__(self, device='auto', tp=None):
        if device not in ('auto', 'cuda'):
            raise ValueError('Megatron 后端只支持 cuda（模型 kernel 需要 GPU）')
        # 'auto' 是配置默认值；Megatron 没有 CPU 路径，等价于要求 CUDA。
        self.device = torch.device('cuda', 0)
        self.rank = 0
        self.world = 1
        self.tp = tp
        self.owns_group = False
        self.parallel = None

    @property
    def data_parallel_size(self):
        """TP 的每个进程是同一模型的张量分片，必须看到同一批数据；当前无 DP 维。

        setup() 已强制 tp == world，所以这里恒为 1。将来接入 TP×DP 时，
        应返回 world // tp，并让 DP 组内按 dp_rank 切分数据。
        """
        return 1

    def setup(self):
        """顺序固定：init_process_group → initialize_model_parallel → Megatron RNG。"""
        if not torch.cuda.is_available():
            raise ValueError('Megatron 后端需要 CUDA')
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        torch.cuda.set_device(local_rank)
        self.device = torch.device('cuda', local_rank)
        self.world = int(os.environ.get('WORLD_SIZE', 1))
        # Megatron 的 initialize_model_parallel 要求进程组已初始化，TP=1 也不例外。
        if not dist.is_initialized():
            dist.init_process_group('nccl')
            self.owns_group = True
        if dist.is_initialized():
            self.rank, self.world = dist.get_rank(), dist.get_world_size()
        tp = self.tp if self.tp is not None else self.world
        if tp != self.world:
            raise ValueError(f'当前只支持 TP=DP 世界大小（tp={tp}, world={self.world}）；'
                             'TP 与 DP 混合需要额外的数据切分')
        if tp not in (1, 2):
            raise ValueError('当前只验收过 TP=1/2')
        from megatron.core import parallel_state
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        if not parallel_state.model_parallel_is_initialized():
            parallel_state.initialize_model_parallel(tensor_model_parallel_size=tp,
                                                     pipeline_model_parallel_size=1)
        model_parallel_cuda_manual_seed(1234)
        self.parallel = parallel_state

    def prepare(self, model):
        """TP 参数形状各 rank 不同，不能套 torch DDP；直接搬到设备。"""
        return model.to(self.device)

    def accumulation_context(self, model, synchronize):
        """TP 下梯度同步由 Core 的 linear 层自己完成，不需要 no_sync。"""
        return nullcontext()

    def average(self, totals, count):
        """TP 组内各 rank 是同一批数据的副本，平均即可；不做 all_reduce 以免重复累加。"""
        if count == 0:
            return {}
        return {key: float(value / count) for key, value in sorted(totals.items())}

    def check_finite(self, loss):
        valid = torch.isfinite(loss.detach()).all().to(device=self.device, dtype=torch.int32)
        if self.world > 1:
            dist.all_reduce(valid, op=dist.ReduceOp.MIN)
        if not valid.item():
            raise FloatingPointError('至少一个进程的损失为 NaN 或 Inf，停止本次训练')

    def total(self, count):
        """TP 组里每张卡看到同样的监督量，直接返回，不求和。"""
        return float(count)

    def close(self):
        if self.parallel is not None and self.parallel.model_parallel_is_initialized():
            self.parallel.destroy_model_parallel()
            self.parallel = None
        if self.owns_group and dist.is_initialized():
            dist.destroy_process_group()
            self.owns_group = False
