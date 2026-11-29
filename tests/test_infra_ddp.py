"""两个真实 CPU/Gloo 进程验证 DDP，包含验证样本少于进程数的情况。"""
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank, rendezvous, directory):
    # pytest 把 tests/ 加进 sys.path，spawn 子进程会继承这份搜索路径。
    from test_infra import RegressionModel, config, objective, samples
    from pfi.infra.trainer import Trainer
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=2)
    try:
        import pytest
        from pfi.infra.backends import resolve_backend
        backend = resolve_backend('torch', device='cpu')
        backend.setup()
        # 只有 rank 1 出现 NaN 时，两张卡都应报错，不能让另一张卡卡在 backward。
        with pytest.raises(FloatingPointError):
            backend.check_finite(torch.tensor(float('nan') if rank else 1.))
        root = Path(directory)
        cfg = config(root/'full')
        cfg.train.val_fraction = .15  # 仅一个验证样本，其中一个 rank 不处理验证批。
        torch.manual_seed(10)
        result = Trainer(cfg, RegressionModel(), objective, samples()).fit()
        cfg.train.ckpt_dir = str(root/'resumed')
        torch.manual_seed(10)
        Trainer(cfg, RegressionModel(), objective, samples()).fit(max_updates=1)
        cfg.train.resume = str(root/'resumed'/'last.pt')
        resumed = Trainer(cfg, RegressionModel(), objective, samples())
        resumed.fit()
        # DDP 最后每张卡持有完全一致的完整参数。
        params = torch.cat([p.detach().flatten() for p in resumed.model.parameters()])
        peers = [torch.empty_like(params) for _ in range(2)]
        dist.all_gather(peers, params)
        torch.testing.assert_close(peers[0], peers[1], rtol=0, atol=0)
        assert result['micro_steps'] == 6
        dist.barrier()
        if rank == 0:
            full = torch.load(root/'full'/'last.pt', weights_only=True)
            partial = torch.load(root/'resumed'/'last.pt', weights_only=True)
            assert full['state'] == partial['state']
            for key in full['model']:
                torch.testing.assert_close(full['model'][key], partial['model'][key], rtol=0, atol=0)
        # 再让真实蛋白模型只启用 CE，检测未使用分支会不会让 DDP 第二轮卡住。
        cfg = config(root/'protein-ce')
        cfg.train.steps = 2
        cfg.train.val_fraction = .15
        cfg.model.tiny_encoder_dim = cfg.model.text_dim = cfg.model.decoder_dim = 16
        cfg.model.localize_dim = 8
        cfg.model.tiny_encoder_layers = cfg.model.text_layers = cfg.model.decoder_layers = 1
        cfg.loss.contrastive_weight = cfg.loss.cycle_weight = cfg.loss.localize_weight = 0
        Trainer(cfg, dataset=samples()).fit()
    finally:
        dist.destroy_process_group()


def test_two_rank_training_empty_validation_shard_and_resume(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path/'rendezvous'), str(tmp_path)), nprocs=2, join=True)


def test_cli_lists_actual_backend_capabilities(capsys):
    import json
    from pfi.cli import main
    assert main(['backends']) == 0
    data = json.loads(capsys.readouterr().out)
    assert data['torch']['training'] is True
    # Megatron 已通过 TP1/TP2 fp32 验收，但只覆盖冻结注释方向
    assert data['megatron']['training'] is True
    assert data['megatron']['parallel'] == ['tp']
    assert data['fsdp2']['training'] is False
