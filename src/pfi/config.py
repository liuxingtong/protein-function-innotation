"""配置：全部用 dataclass，支持从 YAML 覆盖。

改动任何一个字段都只需要在 YAML 里写，不用碰代码。
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    # 真实数据：tasks.jsonl 分片目录；为空则用合成数据
    jsonl_glob: str = ""
    proteins_jsonl: str = ""          # 可选，序列单独存时用
    max_residues: int = 512           # 蛋白最长残基数（ESM-2 上限 1022）
    max_text_tokens: int = 96         # 文本最长 token 数
    batch_size: int = 8
    num_workers: int = 2
    synthetic_size: int = 2048        # 合成数据条数


@dataclass
class ModelConfig:
    # --- 蛋白编码器 ---
    encoder_kind: str = "tiny"        # tiny | esm2
    encoder_name: str = "facebook/esm2_t33_650M_UR50D"
    encoder_dim: int = 1280           # esm2-650M 的隐层维度
    tiny_encoder_dim: int = 128
    tiny_encoder_layers: int = 2
    tiny_encoder_heads: int = 4
    freeze_encoder: bool = True

    # --- 文本塔（对比学习用） ---
    text_vocab: int = 256             # 字节级，中文也能编码
    text_dim: int = 128
    text_layers: int = 2
    text_heads: int = 4

    # --- Region Pooler ---
    pooler_kind: str = "attention"    # attention | mean | max

    # --- Translator（编码器 → LLM 空间） ---
    translator_kind: str = "mlp"      # mlp | qformer
    translator_layers: int = 2
    translator_dropout: float = 0.0
    qformer_queries: int = 8

    # --- 解码器（LLM） ---
    decoder_kind: str = "tiny"        # tiny | hf | megatron
    decoder_name: str = "Qwen/Qwen2.5-0.5B"
    decoder_dim: int = 128
    decoder_layers: int = 2
    decoder_heads: int = 4
    decoder_vocab: int = 256          # tiny 用字节词表
    decoder_max_len: int = 128        # 解码器最长 token 数

    # --- 定位头 ---
    localize_dim: int = 128


@dataclass
class LossConfig:
    ce_weight: float = 1.0
    contrastive_weight: float = 0.5
    cycle_weight: float = 0.5
    temperature: float = 0.07
    label_smoothing: float = 0.0


@dataclass
class TrainConfig:
    lr: float = 3e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    grad_accum: int = 1
    steps: int = 200
    warmup_steps: int = 20
    bf16: bool = True
    log_every: int = 10
    eval_every: int = 100
    ckpt_dir: str = "runs/tiny"
    seed: int = 1234
    backend: str = "torch"            # torch | megatron


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        cfg = cls()
        if path is None:
            return cfg
        raw = yaml.safe_load(Path(path).read_text()) or {}
        for group in ("data", "model", "loss", "train"):
            sub = getattr(cfg, group)
            for key, value in (raw.get(group) or {}).items():
                if not hasattr(sub, key):
                    raise KeyError(f"未知配置项 {group}.{key}")
                if key == "betas":
                    value = tuple(value)
                setattr(sub, key, value)
        return cfg

    def to_dict(self) -> dict[str, Any]:
        out = {}
        for group in ("data", "model", "loss", "train"):
            out[group] = {f.name: getattr(getattr(self, group), f.name)
                          for f in fields(getattr(self, group))}
        return out
