# pfi — 蛋白功能注释模型骨架

**学习和调试模型/loss，从 [src/pfi/modeling/](src/pfi/modeling/) 开始。**
实现已按「是否还在训练路径上」拆成四个模块（原单文件 1000+ 行已归档）：

| 模块 | 内容 | 状态 |
|---|---|---|
| `modeling/shared.py` | `SharedProteinLLM` / `PromptTranslator` / `SharedObjective` | **当前主线** |
| `modeling/losses.py` | `causal_token_nll` / `span_bce`（共用）、`compute_loss`（旧架构） | 部分在用 |
| `modeling/legacy.py` | `ProteinFunctionModel` 及零件、`GroundingLocator`、失效的 `MegatronDecoder` | 历史归档 |
| `modeling/megatron.py` | `MegatronQwenAdapter` / `build_megatron_qwen` / `load_converted` | 单步已验收 |

当前主线先读 `SharedProteinLLM.forward → annotate/localize → SharedObjective`。
`pfi.model` / `pfi.losses` / `pfi.shared_llm` / `pfi.megatron_qwen` 仍是兼容导入，指向同一批对象。

训练底座已抽到 `src/pfi/infra/`：当前接通 PyTorch 单进程/DDP、评估与断点续训。
使用方法、后端能力及阅读顺序见 [统一训练底座](docs/training-infra.md)。

> 一句话：给定蛋白序列和一个区域，模型写得出功能文本（annotation）；
> 给定一段功能文本，模型指得回是哪些残基（localization）；
> 联合训练功能注释、直接定位和区域语义对比三个目标。

## 当前共享 LLM 架构

`train.recipe: shared_llm` 使用 `modeling/shared.py` 的实现：

- `PromptTranslator`：把冻结 ESM 的区域特征变成蛋白提示向量。
- `SharedProteinLLM`：同一个 Qwen 做功能生成和文字条件定位。
- `SharedObjective`：汇总生成、直接定位、局部语义对比三个目标。

### 保留的小模型与旧基线对照

下面的 TextTower 结构属于 `ProteinFunctionModel` 旧基线，用于教学与对照；当前共享 LLM 没有独立 TextTower。

```
residue_ids ──► Encoder ──────────────► H [B,L,D]          残基级隐状态
                  │
                  ├─► RegionPooler ───► z_region [B,D]     区间 → 一个向量
                  │
text_ids ────────► TextTower ─────────► z_text   [B,D]     对比学习用
                  │
z_region ─► Translator ─► memory ─► Decoder ─► 文本 logits + 生成隐状态 z_text_hat
                                                        │
H, z_text ─────► LocalizeHead ─► loc_true [B,L]         │
H, z_text_hat ─► LocalizeHead ─► loc_hat  [B,L] ◄───────┘  循环项
```

默认启用的三项损失：

| 损失 | 作用 | 代码位置 |
|---|---|---|
| `CE` | 给区域，写出功能文本 | `modeling.causal_token_nll`（当前）；`annotation_ce`（旧基线） |
| 对比损失 | 区域向量和文本向量靠近 | `modeling.local_contrastive`（当前）；`info_nce`（旧基线） |
| `localize` | 根据给定文本定位区域 | `modeling.span_bce` |

`cycle_weight` 默认设为 0，辅助分支代码保留供后续对照实验。
该分支使用读入参考文本时的内部特征，并受到原区域提示影响。
“生成新文本 → 重新编码 → 定位”的真正循环属于后续研究模块。

## 目录

```
src/pfi/
  config.py            四组 dataclass，YAML 覆盖
  data.py              读 jsonl / 合成数据 / collate
  modeling/            模型与损失：shared 主线 / losses 共用 / legacy 归档 / megatron 适配
  model.py / losses.py / shared_llm.py / megatron_qwen.py 兼容旧导入路径
  train.py             兼容训练入口
  infra/               数据切分 / 后端 / Trainer / 优化器 / checkpoint
  megatron_backend.py  Megatron-Core 适配（第二阶段）
  cli.py               smoke / inspect / train / megatron-smoke
configs/tiny.yaml      不用 GPU、不用数据
configs/h200.yaml      ESM-2 650M + Qwen2.5-0.5B
tests/test_smoke.py    前向、损失、反向、空区间、假负例
```

## 跑起来

```bash
pip install -e .

# 1) 最小检查：合成数据，更新参数 20 次，检查训练通路
pfi smoke --steps 20

# 2) 看每个模块多少参数、哪些被冻住
pfi inspect --config configs/h200.yaml

# 3) 真实数据
pfi train --config configs/tiny.yaml \
  --data "/path/to/tasks/*.jsonl" \
  --ckpt-dir /path/to/runs
```

在 H 集群（H200）上：

```bash
bash scripts/submit_rjob.sh smoke
```

## 数据格式

每行一个 JSON，`(蛋白, 区域, 文本)` 三元组：

```json
{"protein_id": "P0A877", "sequence": "MSTN...", "start": 12, "end": 20,
 "text": "该位点结合 Zn(2+)", "task": "annotation"}
```

- `start/end` 是 0-based、左闭右开
- 没有 `sequence` 时用 `proteins_jsonl` 按 `protein_id` 补齐
- 一条样本同时参与三组损失，不需要按 `task` 分流（分流是下一步）

## 怎么扩展

四个可替换点都已经拆成类，改 YAML 里的 `xxx_kind` 就行，不用动主模型：

| 想改什么 | 改哪里 |
|---|---|
| 换编码器（ESM-2 / SaProt / ProTrek） | `model.build_encoder` + `encoder_kind` |
| 换 pooler（attention / mean / 加 FiLM） | `model.RegionPooler` + `pooler_kind` |
| 换 translator（MLP / Q-Former） | `model.MLPTranslator` / `QFormerTranslator` |
| 换解码器（tiny / HF / Megatron） | `model.build_decoder` + `decoder_kind` |
| 加损失项 | `losses.compute_loss` 里加权求和 |
| 换采样策略（难负例） | `data.build_dataset` + 自定义 Sampler |

## 目前没做的

- **TP/PP**：`megatron_backend.gather_soft_prompt` 留了位置，TP=1 能跑，TP>1 会显式报错
- **跨卡对比**：InfoNCE 现在只在单卡 batch 内算，多卡需要 all-gather
- **按 task 分流**：现在每条样本三组损失都算
- **HF/ESM2 端到端**：需要下载权重，只在 H 集群上验证过 import 路径

## 设计取舍

1. **编码器默认冻结**。先验证 region 表示能不能用，再决定要不要解冻——解冻 650M 编码器
   在 8×H200 上也是笔不小的开销。
2. **软提示只有 1 个 token**。MLP translator 输出一个向量当 memory。序列长、
   想把区域拆细时换 Q-Former，输出 k 个 token。
3. **字节级文本词表**。不依赖外部 tokenizer，中文注释也能直接进，代价是序列略长。
   换成 HF tokenizer 只需要改 `data.encode_text`。
