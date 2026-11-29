"""对导出的生成结果算实体命中率：判断"说对了具体的功能/配体"，而不只看 NLL。

NLL 只说明模型倾向于参考答案，不说明生成内容正确。
这里用两类可自动计算的代理指标，避免依赖人工评审：

  ligand_hit  答案里是否出现了参考答案中的配体/关键词（大小写不敏感）
  char3_f1    字符三元组 F1，衡量措辞层面的接近程度

注意：这两个都是**代理指标**，不能替代语义评审。它们的价值在于
可以跨种子、跨配置稳定比较，而人工评审做不到这一点。
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path

# 常见配体/离子/功能关键词，用于粗粒度命中判断。
KEYWORDS = [
    'zinc', 'calcium', 'magnesium', 'iron', 'copper', 'manganese', 'nickel',
    'cobalt', 'sodium', 'potassium', 'ATP', 'GTP', 'ADP', 'AMP', 'NAD', 'FAD',
    'DNA', 'RNA', 'heme', 'oxygen', 'phosphate', 'sulfate', 'chloride',
    'kinase', 'transferase', 'hydrolase', 'oxidase', 'reductase', 'synthase',
    'protease', 'phosphatase', 'nuclease', 'ligase', 'isomerase', 'lyase',
]


def keywords_in(text: str) -> set[str]:
    low = text.lower()
    return {k.lower() for k in KEYWORDS if k.lower() in low}


def ligand_hit(reference: str, answer: str) -> bool | None:
    """参考答案含关键词时，答案是否也提到同一个词。参考无关键词则不计分。"""
    ref = keywords_in(reference)
    if not ref:
        return None
    return bool(ref & keywords_in(answer))


def char_ngrams(text: str, n: int = 3) -> dict[str, int]:
    t = re.sub(r'\s+', ' ', text.strip().lower())
    out: dict[str, int] = {}
    for i in range(max(0, len(t) - n + 1)):
        g = t[i:i + n]
        out[g] = out.get(g, 0) + 1
    return out


def char3_f1(reference: str, answer: str) -> float:
    a, b = char_ngrams(reference), char_ngrams(answer)
    if not a or not b:
        return 0.0
    overlap = sum(min(v, b.get(k, 0)) for k, v in a.items())
    precision = overlap / max(1, sum(b.values()))
    recall = overlap / max(1, sum(a.values()))
    return 2 * precision * recall / max(1e-9, precision + recall)


def score(path) -> dict:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    hits = [h for h in (ligand_hit(r.get('reference', ''), r.get('answer', '')) for r in rows)
            if h is not None]
    f1s = [char3_f1(r.get('reference', ''), r.get('answer', '')) for r in rows]
    nlls = [r['token_nll'] for r in rows if 'token_nll' in r]
    return {
        'cases': len(rows),
        'ligand_scored': len(hits),
        'ligand_hit': sum(hits),
        'ligand_hit_rate': (sum(hits) / len(hits)) if hits else None,
        'char3_f1_mean': sum(f1s) / len(f1s) if f1s else None,
        'token_nll_mean': sum(nlls) / len(nlls) if nlls else None,
    }


if __name__ == '__main__':
    for p in sys.argv[1:]:
        print(Path(p).name, json.dumps(score(p), ensure_ascii=False))
