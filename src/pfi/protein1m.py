"""把 protein_1m 的位点记录转换成明确的区域集合和三态监督。

首轮实验直接使用 sites 的底层记录，避免把同一位点的三种 task 包装重复计数。
同蛋白、去掉自身编号后相同的描述，合并为“此功能对应的已知残基集合”。
这不表示它们一定属于同一个物理口袋；negative 也只是数据提供的候选负例。
"""
from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path

from torch.utils.data import Dataset

from .data import ProteinSample


def iter_records(folder: Path):
    """依次解压并逐行读取分片，不把整个百万任务集装进内存。"""
    files = sorted(folder.glob("*.jsonl.gz"))
    if not files:
        raise FileNotFoundError(f"No gzip JSONL shards: {folder}")
    for path in files:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def semantic_text(row: dict) -> str:
    """只删除文本末尾与自身 site_id 完全相同的后缀，不删配体名里的括号。"""
    text = row["text"].strip()
    suffix = f"（{row['site_id']}）"
    if text.endswith(suffix):
        text = text[:-len(suffix)].rstrip()
    if not text:
        raise ValueError(f"Empty functional text: {row['site_id']}")
    return text


def load_grounding_samples(root: str | Path, max_proteins: int = 128,
                           max_residues: int = 512) -> tuple[list[ProteinSample], dict]:
    """读取开头若干完整蛋白组，核对位置、合并同义记录，再返回样本和审计数字。

    这里利用本数据集按蛋白连续存位点的布局；在下一条蛋白开始时停止，
    不会在最后一条入选蛋白的中间停止，也会读完跨分片的同蛋白记录。
    原始位置从 1 开始，只在这里转换一次，之后统一从 0 开始。
    """
    if max_proteins < 1 or max_residues < 1:
        raise ValueError("max_proteins and max_residues must be positive")
    root = Path(root)
    selected: dict[str, list[dict]] = {}
    for row in iter_records(root / "sites"):
        pid = row["protein_id"]
        if pid not in selected:
            if len(selected) >= max_proteins:
                break
            selected[pid] = []
        selected[pid].append(row)

    proteins = {}
    for row in iter_records(root / "proteins"):
        if row["protein_id"] in selected:
            proteins[row["protein_id"]] = row["sequence"]
        if len(proteins) == len(selected):
            break
    missing = set(selected) - set(proteins)
    if missing:
        raise ValueError(f"Missing protein sequences: {sorted(missing)}")

    audit = {"selected_proteins": len(selected), "site_records": 0,
             "merged_site_records": 0, "skipped_long_proteins": 0,
             "id_suffixes_removed": 0, "noncontiguous_samples": 0,
             "samples_without_negatives": 0, "samples": 0}
    samples = []
    for pid, rows in selected.items():
        seq = proteins[pid].upper()
        audit["site_records"] += len(rows)
        groups = defaultdict(list)
        for row in rows:
            text = semantic_text(row)
            audit["id_suffixes_removed"] += int(text != row["text"].strip())
            if not row["residues"]:
                raise ValueError(f"Empty position list: {row['site_id']}")
            for position in row["residues"] + row.get("negative", []):
                if type(position) is not int or not 1 <= position <= len(seq):
                    raise ValueError(f"Invalid position {position}: {row['site_id']}, length={len(seq)}")
            groups[text].append(row)
        if len(seq) > max_residues:
            audit["skipped_long_proteins"] += 1
            continue
        for text, members in groups.items():
            positive = {r - 1 for row in members for r in row["residues"]}
            # 同功能的其他已知正例，绝不能继续作为本功能的负例。
            negative = {r - 1 for row in members for r in row.get("negative", [])} - positive
            positions = tuple(sorted(positive))
            samples.append(ProteinSample(
                protein_id=pid, sequence=seq, start=positions[0], end=positions[-1] + 1,
                text=text, task="grounding", region_positions=positions,
                negative_positions=tuple(sorted(negative)),
                source_site_ids=tuple(row["site_id"] for row in members),
                evidence_codes=tuple(sorted({code for row in members for code in row.get("evidence", {}).get("codes", [])})),
                evidence_sources=tuple(sorted({src for row in members for src in row.get("evidence", {}).get("sources", [])})),
            ))
            audit["merged_site_records"] += len(members) - 1
            audit["noncontiguous_samples"] += int(len(positions) != positions[-1] - positions[0] + 1)
            audit["samples_without_negatives"] += int(not negative)
    audit["samples"] = len(samples)
    return samples, audit


class GroundingDataset(Dataset):
    """给原有 DataLoader 使用的简单包装，审计结果保存在 audit 中。"""

    def __init__(self, root, max_proteins=128, max_residues=512):
        """一次完成这轮小样本的读取和格式核对。"""
        self.samples, self.audit = load_grounding_samples(root, max_proteins, max_residues)

    def __len__(self):
        """返回合并后的功能案例数，而不是原始 task 包装数量。"""
        return len(self.samples)

    def __getitem__(self, index):
        """取出一个蛋白质—功能集合案例。"""
        return self.samples[index]
