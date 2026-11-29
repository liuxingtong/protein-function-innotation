"""为以后接入 Megatron 留下模型建立函数和一个最小检查。

第一阶段只做两件事：
  1) 用 Megatron-Core 建 GPTModel，验证 H 集群上模型能建、能前向；
  2) 给出把「软提示 + 蛋白编码器」接进 TP/PP 的接口位。

TP 是多张卡合算一层里的矩阵；PP 是把前后几层分给不同卡接力计算。
这里还没有接好完整训练。蛋白侧如果在各卡拿到相同样本并完整计算，
区域特征已经完整，不应因为启用 TP 就盲目再求和；通信方式要按具体分工决定。
"""
from __future__ import annotations

import torch


def build_gpt(hidden: int, layers: int, heads: int, max_len: int, vocab: int):
    """按指定大小新建 GPT；这里是随机初始化，不会自动加载 Qwen 权重。

    hidden 是特征宽度，layers 是层数，heads 是注意力分组数，vocab 是编号表大小。
    当前打算先用一张卡跑通；建立前需要先准备好 Megatron 的运行环境。
    """
    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.transformer.transformer_config import TransformerConfig

    # 把普通数字参数整理成 Megatron 认识的模型设置。
    cfg = TransformerConfig(
        num_layers=layers,
        hidden_size=hidden,
        num_attention_heads=heads,
        num_query_groups=heads,
        ffn_hidden_size=hidden * 4,
        bf16=True,
        params_dtype=torch.bfloat16,
        gated_linear_unit=True,
        add_bias_linear=False,
        attention_backend="local",
        transformer_impl="local",
    )
    # local spec 选择本地层实现；rope 用旋转位置编码告诉模型文字的先后位置。
    return GPTModel(
        config=cfg,
        transformer_layer_spec=get_gpt_layer_local_spec(),
        vocab_size=vocab,
        max_sequence_length=max_len,
        position_embedding_type="rope",
    )


def gather_soft_prompt(z_region: torch.Tensor, tp_group=None) -> torch.Tensor:
    """暂时保留的区域提示接口，目前没有实现多卡之间的数据处理。

    tp_group 是准备一起计算的卡所组成的通信组。
    没有提供组就原样返回；提供组就明确报错，避免误以为多卡功能已实现。
    """
    if tp_group is None:
        return z_region
    raise NotImplementedError("TP>1 的 soft prompt 聚合还没接，先按 TP=1 跑")


def smoke() -> None:
    """生成一小批随机文字编号，检查 GPT 能否完成一次计算。

    这里只测试程序运行，不检验生成质量，也不进行训练。
    注意：当前没有先调用 init_process_group；单独运行时还需补齐初始化。
    """
    from megatron.core import parallel_state

    # 两个 1 分别表示先不拆矩阵，也不把前后层拆到不同卡。
    parallel_state.initialize_model_parallel(1, 1)
    model = build_gpt(hidden=256, layers=2, heads=4, max_len=64, vocab=1024).cuda()
    # 建一条长 16 的假文本，编号随机取 0～1023，直接放在 GPU 上。
    ids = torch.randint(0, 1024, (1, 16), device="cuda")
    # arange(16) 是 0～15；unsqueeze(0) 把它变成“1 条文本×16 个位置”的表。
    pos = torch.arange(16, device="cuda").unsqueeze(0)
    # 建立与 ids 一样大的全 1 表；具体 mask 形状和含义仍需按 Megatron 版本核对。
    mask = torch.ones_like(ids)
    logits = model(input_ids=ids, position_ids=pos, attention_mask=mask)
    print("megatron ok:", tuple(logits.shape), flush=True)
    # 检查结束后释放 Megatron 建立的并行组。
    parallel_state.destroy_model_parallel()
