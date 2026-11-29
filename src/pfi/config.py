"""把数据、模型、损失和训练需要的设置集中放在这里。

先使用下面写好的默认值，再用 YAML 文件里的同名设置替换。
注意：写在这里不代表功能已经接好；有些选项目前还没有被其他代码使用。
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    """告诉程序去哪里找数据、每次读多少条，以及最多保留多长。"""

    # @dataclass 会帮忙生成创建对象的代码，因此可以直接写 DataConfig()。
    # 冒号后面说明值的类型；等号后面是在你没有另行设置时采用的值。
    # 真实文件的路径规则，例如 data/tasks/*.jsonl；空字符串表示用假数据。
    jsonl_glob: str = ""
    proteins_jsonl: str = ""          # 如果任务里没有序列，就到这个文件或目录查找。
    cases_json: str = ""              # shared_llm 配方：带固定 split 的案例列表。
    cached_features: str = ""         # shared_llm 配方：冻结 ESM 的逐残基缓存。
    max_residues: int = 512           # 每条序列最多留多少个氨基酸，多的会被截掉。
    max_text_tokens: int = 96         # pfi 字节长度上限；shared_llm 为 tokenizer 编号长度上限。
    batch_size: int = 8               # 每批一起处理几条样本。
    num_workers: int = 2              # 额外用几个进程准备数据；0 表示不额外启动。
    synthetic_size: int = 2048        # 用假数据试跑时，提供多少条样本。
    protein1m_root: str = ""          # 新格式数据根目录；非空时优先读 sites/proteins 分片。
    protein1m_max_proteins: int = 128  # 首轮实验只读开头若干完整蛋白组。


@dataclass
class ModelConfig:
    """选择模型各部分的种类和大小；dim 指一串特征包含多少个数字。"""

    # --- 蛋白编码器 ---
    encoder_kind: str = "tiny"        # tiny 是自己搭的小模型；esm2 是加载预训练模型。
    encoder_name: str = "facebook/esm2_t33_650M_UR50D"
    encoder_dim: int = 1280           # 记录 ESM-2 的特征宽度；实际宽度仍从模型读取。
    tiny_encoder_dim: int = 128       # Tiny 给每个氨基酸输出多少个数字。
    tiny_encoder_layers: int = 2      # Tiny 中重复叠几层处理。
    tiny_encoder_heads: int = 4       # 注意力分成几组计算；特征宽度通常须能被它整除。
    freeze_encoder: bool = True      # True：ESM-2 的原有参数不参加训练更新。

    # --- 文本塔（对比学习用） ---
    text_vocab: int = 256             # 文字编号表的大小，允许的编号是 0～255。
    text_dim: int = 128               # TextTower 最终给一段文字输出多少个数字。
    text_layers: int = 2              # 文字处理层数。
    text_heads: int = 4               # 文字注意力的分组数。

    # --- Region Pooler ---
    pooler_kind: str = "attention"    # attention：学着加权；mean：直接平均。max 尚未实现。

    # --- Translator（编码器 → LLM 空间） ---
    translator_kind: str = "mlp"      # mlp 转换区域摘要；qformer 用几个可学习向量读取序列。
    translator_layers: int = 2        # MLP 的层数设置，具体搭法见 MLPTranslator。
    translator_dropout: float = 0.0   # 训练时随机丢掉部分中间数值的比例；0 表示不丢。
    prompt_tokens: int = 4            # 共享 LLM 使用几个蛋白提示向量。
    prompt_fp32: bool = True          # 旧实验在 fp32 下算提示；关闭后提示也走 bf16 autocast。
    shared_pooler_kind: str = "mean"  # 共享 LLM 的区域摘要：mean 旧基线；attention 学习残基权重。
    lora_rank: int = 0                # 0 冻结 Qwen；正数启用独立 LoRA 对照。
    qformer_queries: int = 8          # QFormer 用几个查询向量，也就输出几个提示向量。

    # --- 解码器（LLM） ---
    decoder_kind: str = "tiny"        # tiny 小模型；hf 加载现成语言模型；megatron 建 GPT。
    decoder_name: str = "Qwen/Qwen2.5-0.5B"  # HF 分支加载的模型名；Megatron 不读取它。
    decoder_dim: int = 128            # Tiny/Megatron 的特征宽度；HF 从加载的模型读取。
    decoder_layers: int = 2           # Tiny/Megatron 的层数。
    decoder_heads: int = 4            # Tiny/Megatron 的注意力分组数。
    decoder_vocab: int = 256          # Tiny/Megatron 的文字编号表大小。
    decoder_max_len: int = 128        # Tiny/Megatron 建模时设置的最长文本长度。

    # --- 定位头 ---
    localize_dim: int = 128           # 两侧特征共同转换到这个宽度后再比较。
    localize_similarity: str = "dot"  # dot 原始点积；cosine 先归一化，再以固定倍数打分。


@dataclass
class LossConfig:
    """决定各种预测错误在总损失中占多大比重；数值越大，越重视这一项。"""

    ce_weight: float = 1.0            # 文字预测错误的比重。
    contrastive_weight: float = 0.5   # 区域与文字匹配错误的比重。
    cycle_weight: float = 0.0         # 辅助定位实验开关；默认关闭，不计入三个主训练目标。
    localize_weight: float = 0.5      # 正确文本定位的损失比重；0 表示关闭这一目标。
    temperature: float = 0.07        # 除数越小，对比打分越容易拉开差距。
    label_smoothing: float = 0.0      # 大于 0 时，不把文字正确答案的目标概率全压在 1 上。


@dataclass
class TrainConfig:
    """控制训练跑多久、怎样更新模型，以及在哪里保存结果。"""

    lr: float = 3e-4                  # 学习率：控制每次参数调整的幅度，3e-4 就是 0.0003。
    recipe: str = "pfi"               # pfi 原小模型；shared_llm 共享预训练语言模型。
    lr_schedule: str = "cosine"       # constant 可保留旧生成实验的恒定学习率。
    sampling: str = "epoch"           # replacement 复现旧实验的有放回抽样。
    decay_1d: bool = False            # True 保留旧 AdamW 对所有 Translator 参数做 decay。
    weight_decay: float = 0.01        # 给部分参数增加向较小数值收缩的约束。
    betas: tuple[float, float] = (0.9, 0.95)  # AdamW 用多大程度保留过去的调整记录。
    grad_clip: float = 1.0            # 限制一次调整方向的整体大小，防止突然过大。
    grad_accum: int = 1               # 累积几批数据的调整方向，才真正更新一次参数。
    steps: int = 200                  # 优化器更新次数；每次更新会处理 grad_accum 批。
    warmup_steps: int = 20            # 前几次参数更新逐渐增大学习率。
    bf16: bool = True                 # GPU 上让部分计算用较省显存的 bfloat16 数值格式。
    log_every: int = 10               # 每几次参数更新打印日志。
    eval_every: int = 100             # 每几次更新评估验证集；0 表示关闭。
    save_every: int = 100             # 每几次更新保存检查点；0 表示仅保存 last.pt。
    val_fraction: float = 0.2         # 按蛋白组预留的验证比例，0 表示不建立验证集。
    resume: str = ""                  # 已有检查点路径；空字符串表示从头训练。
    ckpt_dir: str = "runs/tiny"        # 保存模型和训练记录的目录。
    seed: int = 1234                  # 随机数的起点，便于重复实验。
    backend: str = "torch"            # 实际选择后端；尚未接通的后端会明确报错。
    device: str = "auto"              # auto 自动选 CUDA/CPU；也可明确指定 cpu 或 cuda。


@dataclass
class Config:
    """把四类设置装在同一个对象里，例如 cfg.data.batch_size。"""

    # default_factory 表示每次创建 Config，都重新创建一套独立设置。
    # 这样修改 cfg1.data，不会顺手把 cfg2.data 也改了。
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        """先建默认设置；提供文件时，再用文件里的设置逐项替换。"""
        # @classmethod 让你直接写 Config.load(...)；cls 指 Config 这个类。
        cfg = cls()
        if path is None:
            return cfg
        # Path 把路径变成文件对象；read_text 读文字；safe_load 读懂 YAML 格式。
        # 空文件可能读成 None，or {} 把它替换为空字典，便于后面统一处理。
        raw = yaml.safe_load(Path(path).read_text()) or {}
        for group in ("data", "model", "loss", "train"):
            # getattr(cfg, "data") 等价于 cfg.data；这里名字会随循环改变。
            sub = getattr(cfg, group)
            # .items() 同时取出设置名和值，例如 ("batch_size", 32)。
            for key, value in (raw.get(group) or {}).items():
                # 不认识的设置名直接报错，避免拼错名字却一直用默认值。
                if not hasattr(sub, key):
                    raise KeyError(f"未知配置项 {group}.{key}")
                if key == "betas":
                    # YAML 中是列表，这个设置希望保存成两个数的元组。
                    value = tuple(value)
                # setattr(sub, "batch_size", 32) 就相当于 sub.batch_size = 32。
                setattr(sub, key, value)
        return cfg

    def to_dict(self) -> dict[str, Any]:
        """把设置对象转成普通字典，保存模型时可以一起记录下来。"""
        out = {}
        for group in ("data", "model", "loss", "train"):
            # fields 列出 dataclass 的各个设置名；字典里的每项是“名字:当前值”。
            out[group] = {f.name: getattr(getattr(self, group), f.name)
                          for f in fields(getattr(self, group))}
        return out
