# 统一科学模型训练底座：第一阶段

用户已选择在现有项目中渐进抽取接口并授权直接推进。

## 目标与范围
统一 Data / Model / Objective / Trainer / Checkpoint 接口，第一阶段让现有蛋白模型的 PyTorch 单进程和 DDP 训练、评估、恢复共用一条训练循环。保留已验证的 Megatron TP 对齐检查，并明确完整训练能力尚待接入，不能把 torch DDP 当成 Megatron TP。FSDP2、Bridge 及重分片检查点进入后续阶段。

## 方案选择
采用在现有 pfa 内新增聚焦模块并保留 CLI 入口的方案。替代方案是另建独立通用框架后迁移；其迁移成本更高且当前没有第二个模型作为接口依据。

## 接口
- Data：按 protein_id 和相同序列连通分组切训练/验证；持久化数据指纹；epoch 确定性采样，DDP 只对训练样本作等长补齐，验证无重复。
- Model：现有 ProteinFunctionModel 作为默认模块；Trainer 可注入其他 nn.Module。
- Objective：可调用对象 (outputs,batch,loss_config)->(loss,stats)，默认复用 compute_loss。
- Backend：torch 管理进程初始化、设备、DDP、指标汇总与生命周期；未知后端或尚未接入的后端立即报错，不回退。
- Trainer：steps 是优化器更新次数，每次更新累积 grad_accum 批；评估和保存分别配置；记录 JSONL。
- Checkpoint：版本化原子写入，保存参数/AdamW/随机状态/epoch/批偏移/微批次数/配置/数据指纹；恢复检查配置及数据兼容性。仅保证相同 world size 和确定性样本处理的更新边界恢复。

## 约束
不修改只读 reference；不使用 protein_train_curated 新数据；所有远程实验在 /mnt/shared-storage-gpfs2/beam-gpfs02/gaozhangyang/liuxingtong/protein-function-innotation/。本地仅做软件测试；不更改现有科学目标和实验结论。

## 验收
真实小 nn.Module 完成多次 AdamW 更新、评估、保存和恢复；分段恢复与不中断训练参数一致；小于 batch_size 的数据也能前进；分组切分不泄漏；DDP 两个 CPU 进程验证采样、汇总和恢复。完整现有测试继续通过。
