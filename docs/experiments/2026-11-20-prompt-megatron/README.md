# 2026-11-20 蛋白提示生成对照与 Megatron 接入实验

## 为什么做这两件事

- 生成对照回答：语言模型到底有没有使用蛋白区域信息。
- 并行对齐回答：同一计算拆到两张 GPU 后，结果和更新是否一致。

## 已完成：Megatron TP1 / TP2

镜像使用项目原有 `slime:v0`；实际 Core 为 0.16.0rc0。
两个随机初始化的微型 GPT 层，hidden=64、4 个注意力头、词表128，FP32，关闭 dropout。
固定同一份完整权重，再按参数分片属性分给 TP2。输入为两位置的模拟蛋白提示与六位置文字特征；没有在此实验中加载 Qwen 权重。
顺序是 init_process_group → initialize_model_parallel → model_parallel_cuda_manual_seed → 建模。
使用显式 decoder_input，经一次交叉熵反向和 SGD 更新后保存并恢复本地 rank checkpoint。

| 项目 | TP1 与 TP2 rank0 最大绝对差 |
|---|---:|
| 模型输出 | 5.96e-8 |
| loss | 0 |
| 提示梯度 | 1.00e-11 |
| 模型参数梯度 | 1.49e-8 |
| 更新后参数 | 1.86e-9 |
| checkpoint 恢复前后输出 | 0 |

两种并行下 loss 均为 4.853317737579346；TP2 两个 rank 全部断言通过，作业 SUCCEED。
两个 rank 的数值均已从原始日志提取，rank1 的梯度和更新误差分别约 2.24e-8、3.73e-9。

结论：显式提示能够把梯度传回上游，TP2 的输出和权重更新与单卡对齐。这支持继续走显式 decoder_input 接入方式。
本项只覆盖 TP、PP=1、无重计算、小随机模型、普通 rank checkpoint；尚未验证 PP、多任务跨卡归约、Qwen 权重转换、Bridge 调度或分布式 checkpoint 重分片。

作业：`pfi-megatron-parity-1120-62669331`。
代码：`src/pfi/megatron_parity.py`。原始日志与数值在同目录。

## 生成实验配置

复用上轮 39 个训练蛋白 / 118 案例、9 个验证蛋白 / 33 案例与冻结的 ESM2 8M 残基特征。
只对正确区域取均值，不用整个蛋白平均替代；区域索引均已验证在特征范围内。
冻结 Qwen2.5-0.5B，训练 LayerNorm → Linear(320,256) → GELU → Linear(256,4×896) 提示映射。
使用 Qwen tokenizer；固定指令为“请描述该蛋白区域的功能：”；仅监督目标文本与 EOS，不监督蛋白提示、指令或 padding。

三种条件：正确提示、错误配对提示、零向量提示。零提示保留 4 个位置，以比较提示内容而不是序列长度。
错配采用 split 内一一匹配，同时排除相同蛋白和相同功能描述；训练与验证不互换样本。
各条件使用种子11/22/33、相同初始化与随机抽样次序，300次更新、batch8、AdamW lr1e-3。
每个模型在验证集交叉测试三种提示干预，并抽取六条案例自由生成。
指标为 token 平均 NLL（越低越好），并保存每条案例 NLL。

解释规则：正确条件应在验证集优于错配/零提示；同一个训练好模型换错提示后变差，才更支持“使用蛋白信息”的判断。
训练损失下降或样例文字流畅本身不足以作此判断。样本量小、未按同源性隔离，结论用于指导下一轮。

代码：`src/pfi/prompt_experiment.py`；输入指纹见 `inputs-sha256.json`。

## 环境与验证记录

- 本机 CUDA 不可用，GPU 实验在集群执行。
- 首次下载 Hugging Face 官方站超时；第二次改镜像仍停留模型准备阶段，两个作业均主动停止。
- 已改为本机获取完整模型后随包上传，以离线模式执行。
- 本项目测试：19 passed。默认 pytest 原本会误收集 reference 的 GPU 测试，已将 testpaths 限制为 tests/ 并配置 src 路径。

## 目录迁移（用户要求）

用户要求所有实验放在 liuxingtong 目录。离线生成作业在目录要求到达时已提交，现已停止（平台确认 Stopped），该次片段不计入正式三组实验结果。
集群输入、Qwen 权重与打包临时文件已从 /root/pfi-experiments 移至 /root/liuxingtong/pfi-experiments；已完成的 TP 数值与日志也已复制到该目录的 2026-11-20/results/。
当前暂存位置为 /root/liuxingtong/pfi-experiments/2026-11-20/。用户指定的 liuxingtong 完整路径尚待确认，确认后同时修改作业内工作目录、结果和 checkpoint 路径再启动正式生成实验。


### 用户指定的正式目录

- pod：`/mnt/shared-storage-gpfs2/beam-gpfs02/gaozhangyang/liuxingtong/protein-function-innotation/`
- 登录容器暂存：`/mnt/shared-storage-user/gaozhangyang/liuxingtong/protein-function-innotation/`
- 提交必须带：`--mount=gpfs://gpfs2/beam-gpfs02:/mnt/shared-storage-gpfs2/beam-gpfs02`。

之前没有挂载 GPFS 的 pod 不能用于判断共享目录是否存在。正式 runner 检查 mountpoint 后，将代码、模型、案例与特征写入指定项目目录；所有训练输出与 checkpoint 使用该目录下的绝对路径。TP 实验也在该目录重新执行，并将 rank checkpoint 保存至共享存储。


### 共享目录执行记录

GPU pod 已实际确认既有目录 `/mnt/shared-storage-gpfs2/beam-gpfs02/gaozhangyang/liuxingtong`，mtime 为 11月19日。
Megatron 共享目录重跑作业 `pfi-parity-liuxingtong-1120-71535389` 已 SUCCEED；日志 `parity-shared.log` 记录真实工作目录与三个 rank 结果。
生成作业 `pfi-prompt-liuxingtong-1120-39274047` 已提交，使用 `scripts/run_prompt_shared.sh`，目标输出为项目目录的 `results/generation-2026-11-20/`。


## 两项正式实验的结论

两项共享目录作业均 Succeeded。生成实验完成 3 条件 × 3 种子 × 300 更新，完整表见 generation-summary.md。
正确训练、正确提示 NLL=2.2483±0.0710；错配训练、错配提示 NLL=2.5554±0.1504；零提示冻结基线 NLL=4.8581。
正确训练模型的提示改错后 NLL=2.8712±0.1772，支持模型使用区域输入；也说明仅有训练损失下降不足以判断功能对齐。
按验证蛋白聚合的错配减正确案例 NLL 差=0.6810，9 蛋白重采样95%区间[0.1984,1.1738]；这不是同源隔离的泛化证据。

生成样例：部分 NAD(+) / Proton acceptor 描述能匹配目标，但钠结合被说成 L-arginine、L-phenylalanine 等，部分回答存在重复或编造。
自由生成每种条件只抽取验证列表前六个案例，均来自同一蛋白，代表性有限；定量 NLL 使用全部33个验证案例。
零提示条件下 Translator 输出乘零，ESM/Qwen 又冻结，因此没有可学习信号；它是冻结语言模型基线，不能当作一个同样在学习的文本模型。
固定错配一一映射可能被小数据记忆；下一轮考虑每个 epoch 重新错配，并加入可学习常量提示作为匹配训练能力的对照。

当前修改方向：保留显式蛋白提示与正确区域监督。先增加生成内容准确性评估、同蛋白不同区域干预、可学习常量提示对照、同源隔离的数据划分，再决定是否上 LoRA 和更大训练规模。
Core TP 接入已获数值证据，接下来将真实 Translator 接入 Core 并处理复制参数梯度归约；Qwen 权重转换与多任务并行仍分别验证。

正式共享结果位置：
- `results/generation-2026-11-20/`：九个提示映射/优化器 checkpoint、完整 results.json。
- `results/generation-2026-11-20.log`：训练日志。
- `results/parity-2026-11-20/`：初始权重、单卡参考、各 rank 的 checkpoint 与数值 JSON。

本地 generation-results.json 从九条完整 RESULT JSON 日志恢复；GPFS 的原始 results.json 另含全部配置与错配映射。
