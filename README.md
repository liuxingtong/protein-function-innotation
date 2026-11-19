# pfi — 蛋白功能注释模型骨架

> 一句话：给定蛋白序列和一个区域，模型写得出功能文本（annotation）；
> 给定一段功能文本，模型指得回是哪些残基（localization）；
> 两者用循环一致性扣在一起。

## 架构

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

三个损失：

| 损失 | 作用 | 代码位置 |
|---|---|---|
| `CE` | 给区域，写出功能文本 | `losses.annotation_ce` |
| `InfoNCE` | 区域向量和文本向量靠近 | `losses.info_nce` |
| `cycle` | 模型自己写的文本还要能定位回原区间 | `losses.span_bce(loc_hat)` |

**循环项是这套设计的核心。** 常见做法是「对比学习对齐 + 生成」，但那样模型可以写出像样的注释、
定位却靠文本里的字符串匹配。循环项把生成出来的隐状态再喂回定位头，
逼着生成内容必须携带位置信息，梯度也才能从定位一路回传到 decoder 和 translator。

## 目录

```
src/pfi/
  config.py            四组 dataclass，YAML 覆盖
  data.py              读 jsonl / 合成数据 / collate
  model.py             Encoder / Pooler / Translator / Decoder / LocalizeHead
  losses.py            CE + InfoNCE + cycle
  train.py             优化器 / 学习率 / 训练循环 / checkpoint
  megatron_backend.py  Megatron-Core 适配（第二阶段）
  cli.py               smoke / inspect / train / megatron-smoke
configs/tiny.yaml      不用 GPU、不用数据
configs/h200.yaml      ESM-2 650M + Qwen2.5-0.5B
tests/test_smoke.py    前向、损失、反向、空区间、假负例
```

## 跑起来

```bash
pip install -e .

# 1) 最小闭环：合成数据，20 步，看三个损失是否都在降
pfi smoke --steps 20

# 2) 看每个模块多少参数、哪些被冻住
pfi inspect --config configs/h200.yaml

# 3) 真实数据
pfi train --config configs/h200.yaml \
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
