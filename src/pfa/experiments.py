"""首轮真实样本定位对照：固定蛋白特征，只训练文字编码器和定位头。

这不是 Qwen 生成实验，也不是同源隔离的正式生物学基准。
每个模型的定位输入都只有蛋白特征和功能文字，不含正确区域。
"""
from __future__ import annotations
from .modeling import GroundingLocator

import argparse
import hashlib
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from .config import DataConfig
from .data import collate
from .modeling import span_bce
from .modeling import LocalizeHead, TextTower, TinyEncoder
from .protein1m import load_grounding_samples


def localization_metrics(logits, labels, known) -> dict:
    """只在已知标签上算指标；同分候选合并处理，避免排序先后虚增 AP。"""
    scores = logits.detach().float().cpu()[known.cpu()]
    truth = labels.detach().float().cpu()[known.cpu()]
    if not len(scores):
        raise ValueError("No supervised positions to evaluate")
    pred = scores >= 0
    tp = int((pred & truth.bool()).sum())
    fp = int((pred & ~truth.bool()).sum())
    fn = int((~pred & truth.bool()).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    order = torch.argsort(scores, descending=True, stable=True)
    sorted_scores, sorted_labels = scores[order], truth[order]
    ends = torch.cat([torch.where(sorted_scores[:-1] != sorted_scores[1:])[0],
                      torch.tensor([len(scores) - 1])])
    cumulative_tp = sorted_labels.cumsum(0)[ends]
    total_positive = float(truth.sum())
    if total_positive:
        recalls = cumulative_tp / total_positive
        increments = recalls - torch.cat([torch.zeros(1), recalls[:-1]])
        ap = float((increments * cumulative_tp / (ends + 1)).sum())
    else:
        ap = None
    return {"precision_at_zero": precision, "recall_at_zero": recall,
            "f1_at_zero": 2 * precision * recall / max(1e-12, precision + recall),
            "average_precision": ap, "known_positions": len(scores),
            "positive_prevalence": float(truth.mean()),
            "known_positive_prediction_rate": float(pred.float().mean())}




def cache_features(samples, model_name, device, out_dir):
    """固定编码器为 eval，缓存每条蛋白的逐残基特征，避免每步重复计算。"""
    sequences = {s.protein_id: s.sequence for s in samples}
    key_data = {"model": model_name, "sequences": sequences}
    digest = hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()[:16]
    cache_path = out_dir / f"features-{digest}.pt"
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    features = {}
    if model_name == "tiny":
        torch.manual_seed(778)
        encoder = TinyEncoder(22, 32, 1, 4, 1024).to(device).eval()
        from .data import encode_residues
        with torch.no_grad():
            for pid, seq in sequences.items():
                ids = torch.tensor([encode_residues(seq, len(seq))], device=device)
                features[pid] = encoder(ids, torch.ones_like(ids, dtype=torch.bool))[0].cpu()
    else:
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        encoder = AutoModel.from_pretrained(model_name, torch_dtype=torch.float32).to(device).eval()
        encoder.requires_grad_(False)
        items = list(sequences.items())
        with torch.no_grad():
            for start in range(0, len(items), 4):
                part = items[start:start + 4]
                inputs = tokenizer([seq for _, seq in part], padding=True, return_tensors="pt")
                inputs = {k: v.to(device) for k, v in inputs.items()}
                hidden = encoder(**inputs).last_hidden_state
                for i, (pid, seq) in enumerate(part):
                    features[pid] = hidden[i, 1:1 + len(seq)].float().cpu()
                if start % 32 == 0:
                    print(f"cached {min(start+4, len(items))}/{len(items)} proteins", flush=True)
        del encoder
    torch.save(features, cache_path)
    return features


def packed(samples, features, device):
    """把固定特征和三态标签整理到同一顺序，训练时只抽取需要的行。"""
    cfg = DataConfig(max_residues=max(len(s.sequence) for s in samples), max_text_tokens=192)
    batch = collate(samples, cfg)
    width = batch["residue_ids"].shape[1]
    dim = next(iter(features.values())).shape[-1]
    h = torch.zeros(len(samples), width, dim)
    for i, sample in enumerate(samples):
        h[i, :len(sample.sequence)] = features[sample.protein_id]
    batch["h"] = h
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def swapped_indices(samples):
    """只在位置不重叠、双方标签互为候选负例的同蛋白功能之间换文字。"""
    groups = {}
    for i, sample in enumerate(samples):
        groups.setdefault(sample.protein_id, []).append(i)
    source, swapped = [], []
    for group in groups.values():
        for i in group:
            a = samples[i]
            for j in group:
                b = samples[j]
                if (i != j and a.text != b.text
                        and set(a.region_positions).isdisjoint(b.region_positions)
                        and set(a.region_positions) <= set(b.negative_positions or ())
                        and set(b.region_positions) <= set(a.negative_positions or ())):
                    source.append(i)
                    swapped.append(j)
                    break
    return source, swapped


def evaluate_locator(model, batch, indices, samples):
    """返回已知标签指标，以及同蛋白换功能文字后的指标。"""
    model.eval()
    pred = torch.zeros_like(batch["span_mask"])
    with torch.no_grad():
        for start in range(0, len(indices), 32):
            ix = indices[start:start + 32]
            pred[ix] = model(batch["h"][ix], batch["text_ids"][ix], batch["text_mask"][ix])
    selected = torch.zeros_like(batch["supervision_mask"])
    selected[indices] = batch["supervision_mask"][indices]
    result = localization_metrics(pred, batch["span_mask"], selected)
    per_sample = []
    for i in indices:
        per_sample.append(localization_metrics(pred[i:i+1], batch["span_mask"][i:i+1],
                                              batch["supervision_mask"][i:i+1]))
    result["macro_sample_ap"] = sum(x["average_precision"] for x in per_sample) / len(per_sample)
    result["macro_sample_f1"] = sum(x["f1_at_zero"] for x in per_sample) / len(per_sample)
    protein_groups, function_groups, shape_groups, evidence_groups = {}, {}, {}, {}
    recall_at_five = []
    for i, metrics in zip(indices, per_sample):
        sample = samples[i]
        protein_groups.setdefault(sample.protein_id, []).append(metrics)
        function_groups.setdefault(sample.text, []).append(metrics)
        positions = sample.region_positions or tuple(torch.where(batch["span_mask"][i])[0].tolist())
        shape = ("single_residue" if len(positions) == 1 else
                 "contiguous_segment" if len(positions) == max(positions)-min(positions)+1 else "noncontiguous")
        shape_groups.setdefault(shape, []).append(metrics)
        evidence = "contains_experimental_ECO0000269" if "ECO:0000269" in sample.evidence_codes else "other_or_unspecified"
        evidence_groups.setdefault(evidence, []).append(metrics)
        length = int(batch["residue_mask"][i].sum())
        top_five = torch.argsort(pred[i, :length], descending=True, stable=True)[:5]
        recall_at_five.append(float(batch["span_mask"][i, top_five].sum()) / len(positions))
    result["macro_protein_ap"] = sum(sum(m["average_precision"] for m in group)/len(group) for group in protein_groups.values())/len(protein_groups)
    result["macro_function_ap"] = sum(sum(m["average_precision"] for m in group)/len(group) for group in function_groups.values())/len(function_groups)
    result["annotated_positive_recall_at_5"] = sum(recall_at_five)/len(recall_at_five)
    for key, groups in (("region_groups", shape_groups), ("evidence_groups", evidence_groups)):
        result[key] = {name: {"cases": len(ms), "macro_ap": sum(m["average_precision"] for m in ms)/len(ms),
                             "macro_f1": sum(m["f1_at_zero"] for m in ms)/len(ms)} for name, ms in groups.items()}
    unknown = batch["residue_mask"] & ~batch["supervision_mask"]
    unknown_selected = unknown[indices]
    result["unknown_prediction_rate"] = float((pred[indices][unknown_selected] >= 0).float().mean()) if unknown_selected.any() else None
    source, swapped = swapped_indices(samples)
    subset = set(indices)
    pairs = [(i, j) for i, j in zip(source, swapped) if i in subset and j in subset]
    if pairs:
        source, swapped = map(list, zip(*pairs))
        wrong = torch.zeros_like(pred)
        with torch.no_grad():
            for start in range(0, len(source), 32):
                a, b = source[start:start+32], swapped[start:start+32]
                wrong[a] = model(batch["h"][a], batch["text_ids"][b], batch["text_mask"][b])
        pair_mask = torch.zeros_like(selected)
        pair_mask[source] = batch["supervision_mask"][source]
        correct_metrics = localization_metrics(pred, batch["span_mask"], pair_mask)
        wrong_metrics = localization_metrics(wrong, batch["span_mask"], pair_mask)
        result["query_control"] = {"cases": len(source), "correct": correct_metrics,
                                   "swapped": wrong_metrics,
                                   "ap_drop_when_swapped": correct_metrics["average_precision"] - wrong_metrics["average_precision"]}
    return result, pred.cpu()


def run(args):
    """先审计数据，再顺序训练旧监督、正确监督、无文字对照，并保存所有结果。"""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    samples, audit = load_grounding_samples(args.data_root, args.max_proteins, args.max_residues)
    all_samples = samples
    samples = [s for s in samples if s.negative_positions]
    audit["excluded_no_negative_samples"] = len(all_samples) - len(samples)
    pids = sorted({s.protein_id for s in samples})
    if len(pids) < 4:
        raise ValueError("Need at least four usable proteins for a grouped holdout")
    random.Random(1234).shuffle(pids)
    validation_pids = set(pids[:max(1, len(pids)//5)])
    train_ix = [i for i, s in enumerate(samples) if s.protein_id not in validation_pids]
    val_ix = [i for i, s in enumerate(samples) if s.protein_id in validation_pids]
    # 小样本拟合最多取 128 条；训练/验证分组始终按蛋白保持分离。
    if args.max_train_cases:
        train_ix = train_ix[:args.max_train_cases]
    selected_ix = train_ix + val_ix
    samples = [samples[i] for i in selected_ix]
    train_ix, val_ix = list(range(len(train_ix))), list(range(len(train_ix), len(samples)))
    selected = [{**asdict(s), "split": "train" if i in train_ix else "validation"} for i, s in enumerate(samples)]
    (out / "selected-cases.json").write_text(json.dumps(selected, ensure_ascii=False, indent=2))
    audit.update({"train_cases": len(train_ix), "validation_cases": len(val_ix),
                  "train_proteins": len({samples[i].protein_id for i in train_ix}),
                  "validation_proteins": len({samples[i].protein_id for i in val_ix})})
    (out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    print("DATA AUDIT", json.dumps(audit, ensure_ascii=False), flush=True)
    features = cache_features(samples, args.encoder, device, out)
    batch = packed(samples, features, device)
    records = []
    for seed in args.seeds:
        for variant in args.variants:
            torch.manual_seed(seed)
            model = GroundingLocator(batch["h"].shape[-1], variant == "protein_only",
                                      "cosine" if variant == "known_mask_cosine" else "dot").to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
            # 每个变体使用完全相同的抽样顺序，避免把数据顺序差异当成改进。
            generator = torch.Generator().manual_seed(seed + 10000)
            start_time = time.monotonic()
            trace = []
            model.train()
            for update in range(args.steps):
                choices = torch.randint(len(train_ix), (args.batch_size,), generator=generator).tolist()
                ix = [train_ix[j] for j in choices]
                pred = model(batch["h"][ix], batch["text_ids"][ix], batch["text_mask"][ix])
                mask = batch["residue_mask"][ix] if variant == "old_all_negative" else batch["supervision_mask"][ix]
                loss = span_bce(pred, batch["span_mask"][ix], mask)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if update in (0, args.steps-1) or (update+1) % 50 == 0:
                    trace.append({"update": update+1, "loss": float(loss.detach())})
                    print(f"seed={seed} {variant} update={update+1} loss={float(loss.detach()):.5f}", flush=True)
            train_metrics, train_pred = evaluate_locator(model, batch, train_ix, samples)
            val_metrics, val_pred = evaluate_locator(model, batch, val_ix, samples)
            record = {"seed": seed, "variant": variant, "updates": args.steps,
                      "seconds": time.monotonic()-start_time, "trace": trace,
                      "train": train_metrics, "validation": val_metrics}
            records.append(record)
            torch.save({"model": model.state_dict(), "train_predictions": train_pred,
                        "validation_predictions": val_pred}, out/f"{variant}-seed{seed}.pt")
            (out / "results.json").write_text(json.dumps({"config": vars(args), "audit": audit,
                "runtime": {"torch": torch.__version__, "device": str(device)},
                "results": records}, ensure_ascii=False, indent=2))
            print("RESULT", json.dumps(record, ensure_ascii=False), flush=True)
    return records


def main():
    """命令行入口；完整保存选择的规模、设备和种子，便于重复实验。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--encoder", default="facebook/esm2_t6_8M_UR50D")
    parser.add_argument("--max-proteins", type=int, default=128)
    parser.add_argument("--max-residues", type=int, default=512)
    parser.add_argument("--max-train-cases", type=int, default=128)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--variants", nargs="+", choices=["old_all_negative", "known_mask", "protein_only", "known_mask_cosine"],
                        default=["old_all_negative", "known_mask", "protein_only"])
    run(parser.parse_args())


if __name__ == "__main__":
    main()
