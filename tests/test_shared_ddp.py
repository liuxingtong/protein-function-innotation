"""两卡文本长度不一致时，梯度应按全局 token 数加权。"""
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler

from pfa.config import Config
from pfa.infra.trainer import Trainer
from pfa.infra.data import DataBundle


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(()))

    def forward(self, batch):
        return self.w * batch['x']


class Objective:
    def __call__(self, output, batch, cfg):
        loss = (output-.5).square().mean()
        return loss, {'loss':float(loss.detach())}

    def weight(self, batch):
        return int(batch['tokens'].sum())


def _worker(rank, root):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method=f'file://{root}/rdv',rank=rank,world_size=2)
    try:
        cfg = Config()
        cfg.train.steps = cfg.train.grad_accum = cfg.train.log_every = 1
        cfg.train.device = 'cpu'
        cfg.train.bf16 = False
        cfg.train.grad_clip = 0
        cfg.train.eval_every = cfg.train.save_every = 0
        cfg.train.ckpt_dir = f'{root}/out'

        def build(cfg, rank, world, data_parallel_size=None):
            # 本测试是纯 DP，数据副本数等于进程数；签名需接受 Trainer 传入的第三个参数。
            rows = [{'x':torch.tensor(1.), 'tokens':1, 'protein_ids':'a'},
                    {'x':torch.tensor(3.), 'tokens':3, 'protein_ids':'b'}]
            loader = DataLoader(rows,batch_size=1,sampler=DistributedSampler(
                rows,num_replicas=data_parallel_size or world,rank=rank,shuffle=False))
            return DataBundle(loader,None,'fixture',{})

        Trainer(cfg,Model(),Objective(),data_builder=build).fit()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_unequal_token_counts_use_global_mean_gradient(tmp_path):
    mp.spawn(_worker,args=(str(tmp_path),),nprocs=2,join=True)
    saved = torch.load(Path(tmp_path)/'out'/'last.pt',weights_only=True)
    momentum = next(iter(saved['optimizer']['state'].values()))['exp_avg'].item()
    # 两个 rank 梯度 -1/-3，token 数 1/3；全局均值 -2.5，首次 Adam 动量 -.25。
    assert momentum == pytest.approx(-.25)
