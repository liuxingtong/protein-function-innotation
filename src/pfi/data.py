"""数据层：把 (蛋白序列, 区域, 文本) 变成 batch 张量。

对外只有两个东西：
    build_dataset(cfg)  -> Dataset
    collate(samples, cfg) -> dict[str, Tensor]

真实数据格式（每行一个 JSON）：
    {"protein_id": "...", "sequence": "MSTN...", "start": 12, "end": 20,
     "text": "该位点结合 Zn(2+)", "task": "annotation"}

没有 sequence 字段时，用 proteins_jsonl 里的 protein_id -> sequence 补齐。
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch
from torch.utils.data import Dataset

from .config import DataConfig

# 20 种标准氨基酸；0 是 padding
AA_VOCAB = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_ID = {aa: i + 1 for i, aa in enumerate(AA_VOCAB)}
PAD_ID = 0
UNK_ID = 21


@dataclass
class ProteinSample:
    protein_id: str
    sequence: str
    start: int
    end: int
    text: str
    task: str = "annotation"


def encode_residues(sequence: str, max_len: int) -> list[int]:
    ids = [AA_TO_ID.get(ch, UNK_ID) for ch in sequence[:max_len].upper()]
    return ids or [UNK_ID]


def encode_text(text: str, max_len: int) -> list[int]:
    """字节级编码：中文、符号都能无损进去，不依赖外部 tokenizer。"""
    raw = list(text.encode("utf-8"))[:max_len]
    return [b + 1 for b in raw] or [1]  # 0 留给 padding


class JsonlDataset(Dataset):
    def __init__(self, files: Sequence[Path], proteins: dict[str, str], max_residues: int):
        self.items: list[ProteinSample] = []
        for path in files:
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    seq = row.get("sequence") or proteins.get(row.get("protein_id", ""), "")
                    if not seq:
                        continue
                    self.items.append(
                        ProteinSample(
                            protein_id=row.get("protein_id", ""),
                            sequence=seq,
                            start=int(row.get("start", 0)),
                            end=int(row.get("end", 1)),
                            text=row.get("text", ""),
                            task=row.get("task", "annotation"),
                        )
                    )
        self.max_residues = max_residues
        if not self.items:
            raise RuntimeError(f"没有读到任何样本：{files}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> ProteinSample:
        return self.items[idx]


class SyntheticDataset(Dataset):
    """没有真实数据时用，保证 pipeline 能跑通。"""

    def __init__(self, size: int, max_residues: int, seed: int = 0):
        self.size = size
        self.max_residues = max_residues
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> ProteinSample:
        rng = random.Random(idx * 7919 + 13)
        length = rng.randint(40, min(200, self.max_residues))
        seq = "".join(rng.choice(AA_VOCAB) for _ in range(length))
        start = rng.randint(0, max(0, length - 30))
        end = min(length, start + rng.randint(4, 30))
        metal = rng.choice(["Zn(2+)", "Mg(2+)", "Ca(2+)", "Fe(3+)"])
        text = f"该区域是一个结合 {metal} 的位点，参与金属离子配位。"
        return ProteinSample(f"SYN{idx:05d}", seq, start, end, text)


def load_proteins(path: str) -> dict[str, str]:
    if not path:
        return {}
    target = Path(path)
    files = sorted(target.glob("*.jsonl*")) if target.is_dir() else [target]
    out: dict[str, str] = {}
    for f in files:
        opener = open
        if f.suffix == ".gz":
            import gzip
            opener = gzip.open  # type: ignore[assignment]
        with opener(f, "rt", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    out[row["protein_id"]] = row["sequence"]
    return out


def build_dataset(cfg: DataConfig, seed: int = 0) -> Dataset:
    if not cfg.jsonl_glob:
        return SyntheticDataset(cfg.synthetic_size, cfg.max_residues, seed)
    files = sorted(Path().glob(cfg.jsonl_glob))
    if not files:
        raise FileNotFoundError(f"jsonl_glob 没匹配到文件：{cfg.jsonl_glob}")
    return JsonlDataset(files, load_proteins(cfg.proteins_jsonl), cfg.max_residues)


def _pad(rows: Iterable[list[int]], max_len: int, pad_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    rows = list(rows)
    width = max(len(r) for r in rows) if rows else 1
    width = min(width, max_len)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.bool)
    for i, row in enumerate(rows):
        row = row[:width]
        ids[i, : len(row)] = torch.tensor(row, dtype=torch.long)
        mask[i, : len(row)] = True
    return ids, mask


def collate(samples: Sequence[ProteinSample], cfg: DataConfig) -> dict[str, torch.Tensor]:
    residue_ids, residue_mask = _pad(
        (encode_residues(s.sequence, cfg.max_residues) for s in samples),
        cfg.max_residues,
    )
    text_ids, text_mask = _pad(
        (encode_text(s.text, cfg.max_text_tokens) for s in samples),
        cfg.max_text_tokens,
    )

    batch_size, seq_len = residue_ids.shape
    span = torch.zeros((batch_size, seq_len), dtype=torch.float32)
    starts = torch.zeros(batch_size, dtype=torch.long)
    ends = torch.zeros(batch_size, dtype=torch.long)
    for i, s in enumerate(samples):
        length = int(residue_mask[i].sum())
        start = max(0, min(s.start, length - 1))
        end = max(start + 1, min(s.end, length))
        starts[i], ends[i] = start, end
        span[i, start:end] = 1.0

    return {
        "residue_ids": residue_ids,
        "residue_mask": residue_mask,
        "text_ids": text_ids,
        "text_mask": text_mask,
        "span_start": starts,
        "span_end": ends,
        "span_mask": span,
        # 原始文本，给「假负例 mask」用：同一句话不能当负例
        "text_keys": [s.text for s in samples],
    }
