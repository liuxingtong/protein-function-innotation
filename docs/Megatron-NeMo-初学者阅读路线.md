# 从 pfa 出发，读懂 Megatron、Bridge 和 NeMo

本文依据 `reference/` 中实际下载的版本阅读，不把不同年代的 API 混在一起。这里提供阅读路线和解释，不改上游源码，也不声称这些副本已组成可运行环境。

## 1. 先分清：它们各自替你做什么

把一次训练想成四件事：读数据、运行模型、计算错误、更新参数。pfa 现在自己把四件事都写好了。框架的作用，是让这些操作能够在多张卡上正确、有序地执行。

| 名称 | 先用一句话理解 | 对 pfa 最有用的内容 |
|---|---|---|
| Megatron-Core | 负责模型怎样在多张卡上共同计算 | GPT、矩阵分片、前后层接力、梯度通信 |
| Megatron-LM | 包含 Core，也有现成语言模型训练程序 | 训练调度、配置到模型的构建流程 |
| Megatron-Bridge | 把 HF 模型接入 Megatron，并组织训练 | Qwen 权重/配置转换、训练配置、自定义训练步 |
| NeMo 2.6 | 用 Lightning 的训练接口包装 Megatron | 理解 configure_model/data_step/training_step 的分工 |
| 这次下载的 NeMo main | 当前这个仓库主要提供语音相关功能 | 暂时不是你的蛋白—Qwen 项目主线 |

不需要把 NeMo 2.6 再套进 Bridge，才能使用 Core。先选择一套训练组织方式，避免把旧 NeMo 的类和新 Bridge 的类混用。

官方也把 Bridge 描述为提供 HF 与 Megatron 转换、训练和微调能力的 PyTorch 原生库：[Bridge 官方说明](https://docs.nvidia.com/nemo/megatron-bridge/latest/)。旧 NeMo 到 Bridge 有专门迁移说明，意味着两者不是同一套接口的简单改名。

## 2. 第一站：从与你完全相同的 Qwen 配置开始

文件：`reference/Megatron-Bridge/src/megatron/bridge/recipes/qwen/h100/qwen2.py`。

先找 `qwen25_500m_sft_1gpu_h100_bf16_config()`，本地第 1335 行开始。不要先读这个几千行文件里的其他模型配置。

函数里的几个设置对应你已熟悉的写法：

| 框架里的名字 | 人话 | pfa 里相近的东西 |
|---|---|---|
| cfg.model | 语言模型长什么样、分给几张卡 | ModelConfig、build_decoder |
| cfg.tokenizer | 文字用哪一套编号规则 | HFDecoder.tokenizer，仍需接数据层 |
| cfg.dataset | 数据怎样构造成语言模型训练输入 | DataConfig、collate，但蛋白字段要自己扩展 |
| cfg.train.train_iters | 做多少轮参数更新 | 当前 train.py 里的步数计划，计数规则要核对 |
| cfg.optimizer | 怎么调整参数 | configure_optim |
| cfg.scheduler | 学习率怎样随训练变化 | lr_at |
| cfg.validation | 多久检查一次验证数据 | evaluate 和真正的验证调度 |
| cfg.checkpoint | 读哪份模型、保存到哪里 | save_checkpoint，以及尚待完善的恢复逻辑 |

recipe 可以先读成“一次实验的设置单”。调用 recipe 函数主要是拿到设置，不是已经训练完，也不代表预训练权重都已装进模型。

本地函数的 docstring 对 GPU 数量描述与函数名有不一致之处；阅读时以实际 TP/PP 设置和启动进程数为准，不能只看注释猜卡数。

读完应能回答：模型名在哪里？数据在哪里设置？哪些参数决定训练次数？TP/PP 当前是多少？

## 3. 第二站：建出一个模型，与装入训练好的参数，是两件事

依次看：

1. `models/conversion/auto_bridge.py` 的 `get_model_config()`（2267 行）。
2. `models/qwen/qwen2_bridge.py` 的 `Qwen2Bridge`、`hf_config_to_model_config_kwargs()`、`mapping_registry()`。
3. `models/gpt/model_config.py` 的 `BridgeGPTModelConfig`。
4. `models/gpt/gpt_builder.py` 的 `GPTModelBuilder.build_model()`。

以上相对路径均在 `reference/Megatron-Bridge/src/megatron/bridge/` 下。

可以把流程理解成：

```text
HF 的 config.json：模型的尺寸和结构说明
    → Bridge 翻译这些设置
    → Builder 按设置建立 Megatron 模型

HF 的权重文件：模型已经学到的数字
    → Bridge 按转换规则搬运、合并或重新排列
    → 放进 Megatron 对应的参数
```

这段图是讲解流程，不是可执行代码。原始函数通过上面的文件定位。

`get_model_config()` 的源码明确说明：它不加载权重、不初始化分布式环境，也不建立模型。想确认真的加载了权重，还要继续追训练 setup/checkpoint 路径，或查看实际使用的转换 API。

`Qwen2Bridge.mapping_registry()` 为什么不只是改个名字？例如 HF 分别存 q_proj/k_proj/v_proj，Megatron 可能将它们合并存放。转换时既要找对参数，也要保持正确的排列方式。

对 pfa 的意义：当前 MegatronDecoder 新建随机 GPT，不会因 decoder_name 写了 Qwen 就自动获得 Qwen 的能力。以后迁移必须同时核对结构、编号器、权重映射和同输入下的输出。

这份 Bridge 新代码对 Qwen 已使用 ModelConfig/Builder。旧 Provider API 仍然存在，但不应把阅读 Provider 当作唯一入口。

## 4. 第三站：蛋白特征怎样真正进入语言模型

先看 `reference/Megatron-LM/megatron/core/models/gpt/gpt_model.py` 中：

- `GPTModel._preprocess()`（368 行）：如果给了 decoder_input，就使用它；否则才从文字编号查 embedding。
- `GPTModel.forward()`：在输入准备好后，调用内部 Transformer，再处理输出。

再看 `reference/Megatron-LM/megatron/core/models/multimodal/llava_model.py`，重点是 `language_model_kwargs`（1851 行附近）中的 `decoder_input=combined_embeddings`。

LLaVA 是图像模型，但你可以借鉴它的“外部特征接语言模型”方式：

| 图像模型的部件 | 你的蛋白模型中相近的角色 |
|---|---|
| 图像编码器 | ESM2Encoder |
| 图像特征转换层 | MLPTranslator / QFormerTranslator |
| 合并图像提示和文字特征 | 合并蛋白/区域提示和文字特征 |
| language_model | Qwen 对应的 Megatron GPT |

这里只借鉴接口，不应直接复制图像位置编码、图像切片和分辨率处理。

最先核对五件事：

1. 提示是否真的进入模型；换 region 是否能改变注释结果。
2. 特征按 `[B,T,D]` 还是 `[T,B,D]` 排列：B 是样本数，T 是位置数，D 是特征宽度。
3. 增加提示位置后，position_ids、attention_mask、labels 和 loss_mask 是否一起对齐。
4. 返回的是内部特征 hidden，还是词表候选分数 logits；定位头需要的是前者。
5. 定位任务有没有误读正确区域：正确位置应只用于算损失，不能偷偷作为输入条件。

`packed_seq_params` 用来描述打包后各条序列的边界和相关并行信息，不负责把蛋白向量注入 Qwen。先接好普通输入，再考虑打包提速。

## 5. 第四站：你的损失应从哪里接进框架

文件：`reference/Megatron-Bridge/src/megatron/bridge/training/gpt_step.py`，看 `forward_step()`（702 行）和 `_create_loss_function()`（727 行）。

核心返回值是 `output, loss_function`。这表示你交给框架两样东西：

- 这批数据经过模型后的结果。
- 等框架需要时，如何根据结果算错误。

为什么返回一个函数，而不是马上把所有训练工作做完？因为框架还要安排多批小数据和不同流水线阶段的前向、反向顺序。它需要在合适时刻调用这个算损失的函数。

`partial()` 你在 pfa 里已经用过：预先记住一部分参数，之后只补剩下的参数。例如框架提前记住 loss_mask，以后拿到 output 就能算损失。

默认 GPT step 只认识文字任务。你的新 step 还要保留 protein features、region mask、supervision mask 等字段，并把注释、定位和对比的计算接到正确的模型输出上。不能只把 compute_loss 塞进去而丢掉这些标签。

多任务平均也要有约定：文字损失按答案 token 数、定位损失按允许监督的位置数、对比损失按配对案例数计算。跨卡时要汇总正确的分子和分母，不能随意把三种数量混成一个除数。

随后看 `training/train.py` 的 `train_step()`（872 行）：它负责清梯度、调用 forward/backward 调度、更新参数和调整学习率。这一层大多应复用，先不要复制上千行改成自己的循环。

## 6. 第五站：现在才读多卡分工

先理解三种分工，不必立即读懂所有通信实现：

| 名字 | 怎样分工 | 各卡是否应看同一批样本 |
|---|---|---|
| DP 数据并行 | 各卡有相同模型，学习不同样本，再同步调整方向 | 不同 DP 副本分配不同数据 |
| TP 张量并行 | 各卡持有同一层矩阵的不同部分，共同计算 | 同一 TP 模型内保持对应的输入一致 |
| PP 流水线并行 | 前面的卡算前几层，后面的卡算后几层 | 同一个小批次的特征沿阶段传下去 |

先读 Bridge `training/initialize.py` 的进程组初始化和随机数设置；再查 Core 的 `ProcessGroupCollection`，把它理解成“哪些卡需要互相通信”的通讯录。

之后再看 `tensor_parallel/layers.py` 中 `ColumnParallelLinear`（1107 行）与 `RowParallelLinear`（1531 行），理解一层的输出怎样交给下一层。具体是否需要 gather/reduce，取决于输入输出是否已经分片和所用配置；不要只背“每层固定几次 all-reduce”。

对 pfa 的起步建议：

- ESM 主干先冻结、保留普通模块的实现，先把区域条件正确接到语言模型。
- Pooler、Translator 和 LocalizeHead 可以先保持小型复制模块；但有可训练参数的复制模块仍需正确同步梯度。
- 当语言模型确实需要拆分时优先处理它的 TP；PP 放在单卡/DP/TP 接口核对后再接。
- 不必为了使用 Megatron 就把 ESM 的每个 Linear 全部改掉，也不必立即将小 MLP 改为 TP。

## 7. NeMo 2.6 放在后面，当作训练接口的对照

文件：`reference/NeMo-2.6/nemo/collections/llm/gpt/model/base.py`，重点看 `GPTModel`（558 行）以下的几个方法：

| 方法 | 人话 | 对应 pfa 的哪件事 |
|---|---|---|
| configure_model | 按设置真正建立里面的模型 | ProteinFunctionModel(cfg.model) |
| data_step | 从加载器取数据，准备成所需格式 | DataLoader / collate / _move 的部分工作 |
| forward_step | 把一批数据交给模型计算 | model(batch) 及相应输入选择 |
| training_step | Lightning 每次训练调用的入口 | 训练循环中处理一批数据的入口 |
| training_loss_reduction | 规定损失怎样统计、平均 | compute_loss 及跨卡统计的约定 |

注意这份 NeMo 的 training_step 主要转发 forward_step，并不等于在这个方法里手写 backward/optimizer.step；其他框架组件负责安排那些操作。

理解这些接口后，再去看 MegatronStrategy、MegatronParallel 才更容易。先知道它们负责什么，再研究它们如何实现。

## 8. 阅读现有地图时应修正的几处印象

- “迁移时 ESM 必须内部 TP 化”：不是起步要求。是否切取决于规模、吞吐和实现成本。
- “Translator 必须 Column/Row 成对切”：这是可选实现方式，不是所有提示器的唯一合法形式。
- “packed_seq_params 就是拼蛋白和文字的接口”：不是。真正的特征输入要看 decoder_input 和多模态包装。
- “通用输出头可以直接当定位头”：`models/common/heads.py` 提供调用格式和序列并行处理的参考，不知道你的 region query、逐残基 H 和 unknown 标签含义。
- “下载四个仓库后可以直接混着装”：Bridge 子模块固定 Core 为 `1d63d58...`，旁边下载的 Core 是 `ccbf656`。阅读可以对照，运行必须先选择匹配版本。
- “旧镜像里 decoder_input 会被覆盖，所以任何版本都只能 monkey patch”：本次 Core 源码明确优先接受非空 decoder_input；必须以实际运行版本为准。

## 9. 初学者今天只做这四个阅读任务

1. 在 Qwen 0.5B recipe 中找出模型、编号器、训练次数和 TP/PP。
2. 在 GPT `_preprocess()` 中找到 decoder_input 非空时的分支，解释为什么它能接外部特征。
3. 在 Bridge `forward_step()` 中找到两个返回值，解释 output 和 loss_function 分别由谁使用。
4. 回到 pfa，标出将来保留自己的部分（蛋白、区域、标签含义、研究损失）和准备交给框架的部分（并行调度、优化器、保存恢复）。

做到这四件事，就能开始讨论“我的模型应该接到哪里”，不必先通读通信内核、CUDA Graph、MoE、FP8 或几千行配置项。
