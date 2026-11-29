"""读取 Megatron 模型并行状态的薄封装。

单独成文件，是为了让 shared_recipe 在 torch 后端下完全不导入 megatron。
"""
def tensor_parallel_size():
    from megatron.core import parallel_state
    return parallel_state.get_tensor_model_parallel_world_size()


def tensor_parallel_rank():
    from megatron.core import parallel_state
    return parallel_state.get_tensor_model_parallel_rank()
