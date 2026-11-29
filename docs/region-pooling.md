# 先完善区域信息：均值与注意力池化对照

本轮只完善区域摘要模块，代码在 `src/pfi/modeling/shared.py`，新增 `AttentionRegionPooler`。新数据 `protein_train_curated` 继续待用。

| 实验 | 区域怎么汇总 | 更新的参数 | 保持相同 |
|---|---|---|---|
| A：mean | 所选残基等权平均 | Translator | 旧数据、种子、300 次更新、4 个提示、冻结 ESM/Qwen、关闭 LoRA/cycle |
| B：attention | 学习每个所选残基的权重，再加权汇总 | 区域池化器＋同结构 Translator | 同左 |

对于当前 320 维 ESM 特征，B 多 960 个可训练参数；比较的是加入注意力池化模块的收益，而非参数量完全一致的纯算法比较。两个 Translator 同种子初始化一致。score 零初始化，所以 B 起点为均匀权重；之后权重可以学习。原 mean 路径和参数键保持不变。

## 怎么读代码

- `AttentionRegionPooler.forward(features, mask)`：逐残基 LayerNorm → score → 区域内 softmax → 加权和。
- `SharedProteinLLM._region_prompt()`：由 `region_pooling` 选择旧缓存均值或新注意力摘要。
- `return_weights=True`：返回每个位置的权重，区域外和 padding 权重为 0；空区域报错。
- `localize()` 仍然只读完整蛋白和功能文字，未把目标区域塞进定位输入。

这仍然把区域压成单个向量，再由原 MLP 变成 4 个提示，并非 QFormer。它检验的是“学习残基重要性是否有帮助”，不能保证恢复全部残基顺序信息。

## 配置与运行

两份配置：

- `configs/shared-llm-pool-mean.yaml`
- `configs/shared-llm-pool-attention.yaml`

新参数是 `model.shared_pooler_kind: mean/attention`，与旧小模型的 `pooler_kind` 分开，避免改变原基线。

在已挂载 GPFS 的 GPU pod 中同步完整源码后运行：

```bash
bash scripts/run_shared_recipe.sh pool-mean
bash scripts/run_shared_recipe.sh pool-attention
```

两组各跑 seeds 11/22/33。源码在 liuxingtong 项目下独立的 `infra-region-pooling-2026-11-25`，结果在 `results/shared-llm-pool-{mean,attention}-2026-11-25/seed*/`，不覆盖旧实验。先用 Torch/HF 后端评估模型变化，Megatron 另行验收。

## 这次怎样判断有没有用

1. 看最终验证 token NLL，两组按同种子比较。
2. 看 qa-cases.json 中参考功能与自由生成的配体/角色是否准确，不把 loss 下降当作语义正确。
3. 新增同蛋白换区域对照：寻找同 split、不同文字且不重叠的区域，只换 region_mask 和 region_features，保持完整蛋白、指令、原目标文本不变。记录控制区域对应的参考文字，方便判断新答案是否跟区域正确变化。
4. `mean_control_nll_increase`：换区域后，原答案 NLL 的平均变化；用于观察区域条件敏感性，不是准确率。
5. `control_answer_changed_fraction`：答案发生变化的比例；变化本身不能证明答对。
6. 注意力组导出 `region_attention`：原始 0-based 残基位置和权重，便于学习调试；权重不是已证实的生物学解释。

旧验证集 33 个案例中，32 个有符合条件的区域对照；剩下的明确标 `available: false`，不偷偷换成其他蛋白或训练样本。

## 本轮实际完成与结果边界

已完成软件测试：初始均值、区域掩码、区域外扰动不影响提示、同均值不同组成可区分、池化器梯度、Qwen 冻结、定位无区域标签泄漏、注意力检查点加载及问答案例导出。

本轮完整测试结果：76 passed（8.74 秒）；启动脚本语法检查和 diff 空白检查通过。独立代码审查未发现阻塞问题。

本轮尝试 `ssh pjlab` 返回 Connection closed，未同步新代码到 pod，未运行新的真实 ESM/Qwen 效果实验。当前不能判断注意力是否优于均值，需上卡得到两组 NLL 与案例评审后再下结论。
