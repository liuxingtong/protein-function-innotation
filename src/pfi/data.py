"""读取样本，再把蛋白质、位置和文字变成模型能处理的数字。

对外只有两个东西：
    build_dataset(cfg)  -> Dataset
    collate(samples, cfg) -> dict[str, Tensor]

真实数据格式（每行一个 JSON）：
    {"protein_id": "...", "sequence": "MSTN...", "start": 12, "end": 20,
     "text": "该位点结合 Zn(2+)", "task": "annotation"}

没有 sequence 字段时，用 proteins_jsonl 里的 protein_id -> sequence 补齐。

先看 build_dataset() 决定读真数据还是生成假数据，再看 collate() 怎么凑一批。
旧 JSONL 仍要求 start/end 和 text；protein1m_root 非空时改用新适配器，
直接读底层 sites/proteins，合并语义重复的任务，保留残基集合和 unknown。
"""
from __future__ import annotations

import json
import glob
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
    """存一条样本：哪条蛋白质、完整序列、所选区间，以及它的功能描述。

    @dataclass 帮忙生成创建对象的代码，可以写 ProteinSample(...字段值...)。
    start/end 从 0 开始，包含 start，不包含 end；task 当前还没有用于分流。
    """
    protein_id: str
    sequence: str
    start: int
    end: int
    text: str
    task: str = "annotation"
    region_positions: tuple[int, ...] | None = None  # 从 0 开始的精确位置集合。
    negative_positions: tuple[int, ...] | None = None  # None 表示旧格式；空元组表示无已知负例。
    source_site_ids: tuple[str, ...] = ()  # 保留合并前的来源，便于回查。
    evidence_codes: tuple[str, ...] = ()
    evidence_sources: tuple[str, ...] = ()


def encode_residues(sequence: str, max_len: int) -> list[int]:
    """把氨基酸字母逐个换成整数编号，太长就只保留开头 max_len 个。"""
    # [:max_len] 取开头一段；upper() 统一大写；.get(ch, UNK_ID) 处理不认识的字母。
    ids = [AA_TO_ID.get(ch, UNK_ID) for ch in sequence[:max_len].upper()]
    # 空序列用一个“未知氨基酸”占位，避免后续拿到长度为 0 的输入。
    return ids or [UNK_ID]


def encode_text(text: str, max_len: int) -> list[int]:
    """把文字转成 UTF-8 字节，再把每个字节当成一个编号。

    一个汉字通常占多个字节；这里截断可能切到汉字中间，不保证还能还原原文。
    这也不是 Qwen 的编号方式，给 Qwen 使用前还需要接它自己的 tokenizer。
    """
    raw = list(text.encode("utf-8"))[:max_len]
    # 每个编号加 1，空出 0 留作补齐标记；没有文字时至少放一个编号。
    # 这里编号理论上可到 256，模型的编号表必须能容纳实际出现的编号。
    return [b + 1 for b in raw] or [1]


class JsonlDataset(Dataset):
    """读取真实数据。JSONL 的意思是每行单独存一条 JSON 记录。"""

    def __init__(self, files: Sequence[Path], proteins: dict[str, str], max_residues: int):
        """依次读文件，把找到的有效样本放进内存里的 self.items。"""
        self.items: list[ProteinSample] = []
        for path in files:
            # with 会在读完后关闭文件。这里用普通 open，尚不能直接读 .gz 任务文件。
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    # 优先用这条任务自带的序列，没有时再按 protein_id 去 proteins 字典查。
                    seq = row.get("sequence") or proteins.get(row.get("protein_id", ""), "")
                    if not seq:
                        # 查不到序列就跳过，不把这条记录放进数据集。
                        continue
                    # .get(字段名, 默认值) 在字段缺失时采用默认值。
                    # 需要特别小心：region/target_text 不会自动被识别，可能落成默认区间和空文本。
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
        """别人调用 len(dataset) 时，返回已经读入多少条样本。"""
        return len(self.items)

    def __getitem__(self, idx: int) -> ProteinSample:
        """别人调用 dataset[idx] 时，返回第 idx 条样本；编号从 0 开始。"""
        return self.items[idx]


class SyntheticDataset(Dataset):
    """生成假序列、假区域和示例描述，用来检查程序，不用于证明生物学效果。"""

    def __init__(self, size: int, max_residues: int, seed: int = 0):
        """记下假数据一共有多少条，以及每条序列允许多长。"""
        self.size = size
        self.max_residues = max_residues
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        """返回设置好的假样本数量；样本在取用时才生成。"""
        return self.size

    def __getitem__(self, idx: int) -> ProteinSample:
        """按样本编号产生一条假数据；相同编号重复读取时会产生相同内容。"""
        # 每条数据用自己的随机起点；这里由 idx 决定，并没有用上 __init__ 的 self.rng。
        rng = random.Random(idx * 7919 + 13)
        length = rng.randint(40, min(200, self.max_residues))
        # choice 每次取一个随机氨基酸；join 把它们拼成字符串。
        seq = "".join(rng.choice(AA_VOCAB) for _ in range(length))
        start = rng.randint(0, max(0, length - 30))
        end = min(length, start + rng.randint(4, 30))
        metal = rng.choice(["Zn(2+)", "Mg(2+)", "Ca(2+)", "Fe(3+)"])
        # 金属名称也是随机选的，和上面的随机序列没有真实功能关系。
        text = f"该区域是一个结合 {metal} 的位点，参与金属离子配位。"
        return ProteinSample(f"SYN{idx:05d}", seq, start, end, text)


def load_proteins(path: str) -> dict[str, str]:
    """读出“蛋白质编号 → 序列”的查找表，供不带序列的任务使用。"""
    if not path:
        return {}
    target = Path(path)
    # 如果给的是目录就找里面的文件；给的是单个文件就只读它。
    files = sorted(target.glob("*.jsonl*")) if target.is_dir() else [target]
    out: dict[str, str] = {}
    for f in files:
        opener = open
        if f.suffix == ".gz":
            import gzip
            opener = gzip.open  # type: ignore[assignment]
        # opener 是前面选好的打开方式；gzip 的 rt 表示解压后按文字读取。
        with opener(f, "rt", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    out[row["protein_id"]] = row["sequence"]
    return out


def build_dataset(cfg: DataConfig, seed: int = 0) -> Dataset:
    """有真实文件路径就读文件，没有就返回会生成假数据的对象。"""
    if cfg.protein1m_root:
        from .protein1m import GroundingDataset

        return GroundingDataset(cfg.protein1m_root, cfg.protein1m_max_proteins, cfg.max_residues)
    if not cfg.jsonl_glob:
        return SyntheticDataset(cfg.synthetic_size, cfg.max_residues, seed)
    # glob.glob 同时支持相对和绝对路径；sorted 固定读取顺序。
    files = [Path(path) for path in sorted(glob.glob(cfg.jsonl_glob))]
    if not files:
        raise FileNotFoundError(f"jsonl_glob 没匹配到文件：{cfg.jsonl_glob}")
    return JsonlDataset(files, load_proteins(cfg.proteins_jsonl), cfg.max_residues)


def _pad(rows: Iterable[list[int]], max_len: int, pad_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """把长短不一的编号列表补成一样长，同时标记哪些地方是真内容。

    例如 [1,2] 和 [3] 会变成 [[1,2],[3,0]]；对应标记是 [[真,真],[真,假]]。
    返回两个结果：补齐后的编号，以及标记表 mask。
    """
    rows = list(rows)
    width = max(len(r) for r in rows) if rows else 1
    width = min(width, max_len)
    # torch.full 建一张先填满补齐编号的表；long 是放整数编号的数值类型。
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.bool)
    for i, row in enumerate(rows):
        row = row[:width]
        ids[i, : len(row)] = torch.tensor(row, dtype=torch.long)
        # 只把真正写入内容的位置标为 True，剩余的补齐位置保持 False。
        mask[i, : len(row)] = True
    return ids, mask


def collate(samples: Sequence[ProteinSample], cfg: DataConfig) -> dict[str, torch.Tensor]:
    """把若干条样本合成一批，交给模型一次计算。

    序列和文字各自补齐；同时建立区域标签：选中的位置写 1，其他位置写 0。
    返回字典 batch。大部分值是数字表，但 text_keys 仍是一组原始字符串。
    """
    residue_ids, residue_mask = _pad(
        (encode_residues(s.sequence, cfg.max_residues) for s in samples),
        cfg.max_residues,
    )
    text_ids, text_mask = _pad(
        (encode_text(s.text, cfg.max_text_tokens) for s in samples),
        cfg.max_text_tokens,
    )

    # .shape 告诉你表有几行几列；这里分别是样本条数、补齐后的序列长度。
    batch_size, seq_len = residue_ids.shape
    span = torch.zeros((batch_size, seq_len), dtype=torch.float32)
    supervision = residue_mask.clone()
    starts = torch.zeros(batch_size, dtype=torch.long)
    ends = torch.zeros(batch_size, dtype=torch.long)
    for i, s in enumerate(samples):
        # True 加起来就是实际氨基酸个数，不含补齐位置。
        length = int(residue_mask[i].sum())
        if s.region_positions is not None:
            positions = s.region_positions
            negative = s.negative_positions
            if not positions or any(p < 0 or p >= length for p in positions):
                raise ValueError(f"Region position lost or invalid: {s.protein_id}")
            if negative is not None and any(p < 0 or p >= length for p in negative):
                raise ValueError(f"Negative position lost or invalid: {s.protein_id}")
            if negative is not None and set(positions) & set(negative):
                raise ValueError(f"Positive/negative overlap: {s.protein_id}")
            span[i, list(positions)] = 1.0
            starts[i], ends[i] = min(positions), max(positions) + 1
            if negative is not None:
                supervision[i] = False
                supervision[i, list(positions) + list(negative)] = True
            continue
        start = max(0, min(s.start, length - 1))
        # 把区间限制在当前序列内，并强制至少留一个位置。
        # 风险：原位点如果完全被截掉，这会变成末尾的一个伪标签，后续应改成过滤或裁窗。
        end = max(start + 1, min(s.end, length))
        starts[i], ends[i] = start, end
        span[i, start:end] = 1.0

    # supervision_mask 指定哪些位置有可用标签；新数据中的 unknown 不参与监督。
    return {
        "residue_ids": residue_ids,
        "residue_mask": residue_mask,
        "text_ids": text_ids,
        "text_mask": text_mask,
        "span_start": starts,
        "span_end": ends,
        "span_mask": span,
        "supervision_mask": supervision,
        "protein_ids": [s.protein_id for s in samples],
        # 原始文本，给「假负例 mask」用：同一句话不能当负例
        "text_keys": [s.text for s in samples],
    }
