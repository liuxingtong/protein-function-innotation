#!/usr/bin/env bash
# 在真实挂载的 GPFS 内验收 HF→TP1→TP2。离线不要执行此脚本。
set -euo pipefail
TARGET=/mnt/shared-storage-gpfs2/beam-gpfs02/gaozhangyang/liuxingtong/protein-function-innotation
mountpoint -q /mnt/shared-storage-gpfs2/beam-gpfs02 || { echo 'GPFS 未挂载，停止' >&2; exit 2; }
SOURCE=$(cd "$(dirname "$0")/.." && pwd)
DTYPE=${1:-fp32}
case "$DTYPE" in fp32|bf16) ;; *) echo 'dtype 必须是 fp32 或 bf16' >&2; exit 2;; esac
# 新目录记录实际运行时刻，保留已有结果；复制独立源码快照防止后续修改影响验收。
mkdir -p "$TARGET/results"
RUN=$(mktemp -d "$TARGET/results/megatron-qwen-check-$(date +%Y%m%d-%H%M%S)-$DTYPE-XXXXXX")
mkdir -p "$RUN/code" "$TARGET/tmp"
cp -R "$SOURCE/src" "$RUN/code/"
export PYTHONPATH="$RUN/code/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TMPDIR="$TARGET/tmp"
cd "$RUN"
MODEL="$TARGET/experiment-2026-11-20/Qwen2.5-0.5B"
CASES="$TARGET/experiment-2026-11-20/cases.json"
FEATURES="$TARGET/experiment-2026-11-20/features.pt"
python - <<'PY'
import torch,importlib.metadata
if torch.cuda.device_count()<2:
    raise SystemExit('TP2 检查需要至少两张可见 GPU，请用双卡 pod 运行')
for name in ('torch','transformers','megatron-core'):
    print(name,importlib.metadata.version(name))
print('GPU',torch.cuda.get_device_name(0))
PY
# fp32 为第一道验收。bf16 容差单独显式声明，不替代 fp32 结果。
# bf16 只有 8 位尾数（约 2-3 位十进制有效数字），相对 L2 在 1e-2 量级属正常；
# 用 fp32 的 1e-4 判据必然误判，因此按 dtype 分别给出整体统计阈值。
if [ "$DTYPE" = fp32 ]; then
    ATOL=0.0001; RTOL=0.001; DEFAULT_RELL2=1e-4; DEFAULT_OUTLIER=1e-4
else
    ATOL=0.05; RTOL=0.05; DEFAULT_RELL2=5e-3; DEFAULT_OUTLIER=1e-2
fi
# 两条引擎固定相同 TF32 模式；即使关闭 TF32，不同运算路径仍可能有舍入差异。
TF32=${TF32:-off}
# 判据：logits/梯度是多达数百万元素的张量，用整体 RMS 相对误差 + 离群比例；
# loss 这类标量仍走 allclose。两者都显式写入报告，单点极值照样保留。
CRITERION=${CRITERION:-statistical}
OUTLIER=${OUTLIER:-$DEFAULT_OUTLIER}
RELL2=${RELL2:-$DEFAULT_RELL2}
COMMON=(--model "$MODEL" --cases "$CASES" --features "$FEATURES" --out "$RUN" --dtype "$DTYPE" --atol "$ATOL" --rtol "$RTOL" --tf32 "$TF32" --criterion "$CRITERION" --outlier-fraction "$OUTLIER" --max-relative-l2 "$RELL2")
echo "PRECISION dtype=$DTYPE tf32=$TF32 atol=$ATOL rtol=$RTOL criterion=$CRITERION rel_l2=$RELL2 outlier=$OUTLIER"
python -u -m pfa.megatron_qwen_check --engine hf "${COMMON[@]}" 2>&1 | tee hf.log
torchrun --standalone --nproc_per_node=1 -m pfa.megatron_qwen_check --engine megatron "${COMMON[@]}" --reference "$RUN/hf-tp1-rank0.pt" 2>&1 | tee tp1.log
torchrun --standalone --nproc_per_node=2 -m pfa.megatron_qwen_check --engine megatron "${COMMON[@]}" --reference "$RUN/megatron-tp1-rank0.pt" 2>&1 | tee tp2.log
python - "$RUN" <<'PY'
from pathlib import Path
import json,sys
root=Path(sys.argv[1])
reports=[json.loads((root/name).read_text()) for name in (
    'hf-tp1-rank0.json','megatron-tp1-rank0.json','megatron-tp2-rank0.json','megatron-tp2-rank1.json')]
if not all(r['passed'] for r in reports):
    raise SystemExit('验收未通过，保留日志后排查')
(root/'summary.json').write_text(json.dumps({'passed':True,'reports':reports},ensure_ascii=False,indent=2))
print('GPU_CHECK_PASSED',root)
PY
