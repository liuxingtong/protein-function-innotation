# 怎样看懂这次模型的效果

这次只完善评估，不改变模型、训练损失或训练数据。平均池化与注意力池化仍按原计划对照。

## 功能回答：人来判断意思

运行 `scripts/evaluate_shared_cases.py` 后，除原 `qa-cases.json`，会同时得到 `qa-cases.review.csv`。用表格软件打开，逐条读 reference（参考）与 answer（模型回答）。

- ligand_correct：配体是否说对，填写 1 或 0；没有相关信息时留空。
- role_correct：功能角色是否说对，填写 1 或 0；无法判断时留空。
- semantic_correct：整体意思是否准确，填写 1 或 0。
- reason：写判断理由。换一种说法但意思相同可以算对；漏掉关键功能、配体混淆或编造内容不能算对。

这些判断初始全部留空，没有自动当成错误。统计语义准确率时，只统计已完成 semantic_correct 判断的案例，并同时报告已评审数/总案例数；当前 CSV 是人工评审输入，程序没有自动语义裁判。比较两组最好打乱案例、遮住组名再评，使用同一套判断口径。

## 位置预测：用残基来计数

有定位头的配置会在 JSON 增加每例 localization_metrics、localization_evaluated_positions 和全组 localization。没有定位头的池化配方继续只评估生成功能，不产生定位分数。

固定概率阈值为 0.5：概率大于等于 0.5 就预测这个位置属于该功能。

| 字段 | 人话 |
|---|---|
| tp | 找到了，而且这个残基确实属于目标功能 |
| fp | 找到了，但标注说它不属于 |
| fn | 标注说属于，但模型漏掉了 |
| precision | 找到的位置中，有多少找对了 |
| recall | 应该找到的位置中，找到了多少 |
| f1 | 综合考虑找得准和找得全 |
| macro_f1 | 先算每个案例 F1，再平均 |

全组 precision/recall/f1 是 micro：先把所有案例计数相加再算。较长蛋白可能贡献更多计数，所以同时保留 macro_f1。没有预测时 precision 记 0；没有可评估残基时分数为空，且不参与 macro 平均。

只统计 feature_mask 与 supervision_mask 的交集。未标注残基与 padding 排除，不能当作负例。因此部分标注数据的分数只描述“有监督位置”的效果。JSON 中位置从 0 开始计数，展示给人类时需要加 1。多个功能案例中的同一残基按各自功能分别计数。

## 按相同种子比较池化 A/B

在已挂载共享目录的 pod 中运行（先完成两组训练和原摘要步骤）：

```bash
ROOT=/mnt/shared-storage-gpfs2/beam-gpfs02/gaozhangyang/liuxingtong/protein-function-innotation
cd "$ROOT/infra-region-pooling-2026-11-25"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python scripts/compare_shared_recipes.py \
  --a "$ROOT/results/shared-llm-pool-mean-2026-11-25/summary.json" \
  --b "$ROOT/results/shared-llm-pool-attention-2026-11-25/summary.json" \
  --out "$ROOT/results/pooling-comparison-2026-11-25.json"
```

工具只配对双方都完成的相同 seed；输出每对 NLL 差值与平均差。`delta_b_minus_a` 小于零表示 B 的 NLL 更低。未配对的 seed 单独列出，重复 seed 报错。它不自动证明两组数据和训练预算相同，运行前使用本项目配套 A/B 配方。

NLL 衡量参考答案的预测难度；最终还要看人工语义评审、同蛋白换区域对照。三种子的小样本结果只用来决定下一步研究方向。

本轮 GPU 检查：SSH 在握手阶段超时，未执行新的真实模型实验。

软件验证：完整测试 81 项通过（9.63 秒）；其中包含小模型训练、保存检查点、加载并导出定位与评审表的集成检查。独立代码审查未发现重要问题。此结果属于软件验证，不代表真实蛋白任务准确率。
