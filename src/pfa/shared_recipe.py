"""把预训练共享 LLM、缓存 ESM 数据和目标函数交给统一 Trainer。"""
import inspect
from pathlib import Path

import torch

from .shared_data import CachedPromptData, file_digest
from .modeling import SharedProteinLLM, SharedObjective


def build_recipe(cfg, device, backend_name='torch'):
    """仅从本地模型目录加载；集群实验不依赖在线下载或账号登录。

    backend_name='megatron' 时用 Megatron GPTModel 承载冻结 Qwen 权重，
    软提示仍由 fp32 Translator 生成；其余路径与 HF 版完全一致。
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__
    if not cfg.data.cases_json or not cfg.data.cached_features:
        raise ValueError('shared_llm 需要 cases_json 和 cached_features')
    if cfg.model.lora_rank < 0 or cfg.model.prompt_tokens < 1:
        raise ValueError('lora_rank 不能为负数，prompt_tokens 必须为正数')
    if cfg.model.shared_pooler_kind not in ('mean', 'attention'):
        raise ValueError('shared_pooler_kind 只能是 mean 或 attention')
    if cfg.loss.cycle_weight or cfg.loss.ce_weight != 1:
        raise ValueError('当前共享配方要求 ce_weight=1、cycle_weight=0')
    if any(w < 0 for w in (cfg.loss.localize_weight, cfg.loss.contrastive_weight)):
        raise ValueError('定位与对比权重不能为负数')
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.decoder_name, local_files_only=True)
    data = CachedPromptData(cfg, tokenizer)
    dtype = torch.bfloat16 if cfg.train.bf16 and device.type == 'cuda' else torch.float32
    if backend_name == 'megatron':
        return _build_megatron_recipe(cfg, device, data, dtype)
    # transformers 4.56 起用 dtype 取代 torch_dtype，5.x 已不再保证旧名可用；按签名选择参数名。
    accepted = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    load_kwargs = {'attn_implementation': 'sdpa', 'local_files_only': True}
    load_kwargs['dtype' if 'dtype' in accepted else 'torch_dtype'] = dtype
    llm = AutoModelForCausalLM.from_pretrained(cfg.model.decoder_name, **load_kwargs)
    model = SharedProteinLLM(llm, data.source_dim, tokens=cfg.model.prompt_tokens,
                             localization=bool(cfg.loss.localize_weight or cfg.loss.contrastive_weight),
                             lora_rank=cfg.model.lora_rank, seed=cfg.train.seed,
                             prompt_fp32=cfg.model.prompt_fp32,
                             region_pooling=cfg.model.shared_pooler_kind)
    directory = Path(cfg.model.decoder_name)
    model.provenance = {'backbone': str(directory), 'transformers': __version__,
                        'features_sha256': file_digest(cfg.data.cached_features),
                        'cases_sha256': file_digest(cfg.data.cases_json),
                        'frozen_esm': 'cached features; inspect source cache provenance',
                        'weights_sha256': {p.name: file_digest(p) for p in sorted(directory.glob('*.safetensors'))}}
    return model, SharedObjective(cfg.loss), data.build


def _build_megatron_recipe(cfg, device, data, dtype):
    """用真实 Qwen 权重建 Megatron GPTModel，再交给 SharedProteinLLM 的注释路径。"""
    from transformers import AutoConfig, __version__
    from .modeling import build_megatron_qwen
    from .qwen_conversion import QwenSpec
    from .qwen_convert_cli import load_hf_weights
    from . import parallel_state_helper as psh

    tp, rank = psh.tensor_parallel_size(), psh.tensor_parallel_rank()
    config = AutoConfig.from_pretrained(cfg.model.decoder_name, local_files_only=True)
    spec = QwenSpec.from_config(config)
    state = load_hf_weights(cfg.model.decoder_name)[0]
    adapter, audit = build_megatron_qwen(state, spec, tp, rank, dtype)
    model = SharedProteinLLM(adapter, data.source_dim, tokens=cfg.model.prompt_tokens,
                             localization=bool(cfg.loss.localize_weight or cfg.loss.contrastive_weight),
                             lora_rank=cfg.model.lora_rank, seed=cfg.train.seed,
                             prompt_fp32=cfg.model.prompt_fp32,
                             region_pooling=cfg.model.shared_pooler_kind)
    model.provenance = {'backbone': str(cfg.model.decoder_name), 'transformers': __version__,
                        'engine': 'megatron', 'tp': tp,
                        'weight_match_max_abs': audit['weight_match_max_abs'],
                        'loaded_parameters': audit['loaded_parameters'],
                        'features_sha256': file_digest(cfg.data.cached_features),
                        'cases_sha256': file_digest(cfg.data.cases_json)}
    return model, SharedObjective(cfg.loss), data.build
