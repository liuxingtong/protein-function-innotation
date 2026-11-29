#!/usr/bin/env bash
# 在真实挂载的 liuxingtong 目录运行一个阶段。默认只跑冻结基线，不连带改变模型。
set -euo pipefail
STAGE=${1:-frozen}
case "$STAGE" in frozen|lora|grounding|grounding-lora|pool-mean|pool-attention) ;; *) echo '未知实验阶段' >&2; exit 2;; esac
TARGET=/mnt/shared-storage-gpfs2/beam-gpfs02/gaozhangyang/liuxingtong/protein-function-innotation
mountpoint -q /mnt/shared-storage-gpfs2/beam-gpfs02 || { echo '共享 GPFS 尚未挂载，停止运行' >&2; exit 2; }
SOURCE=$(cd "$(dirname "$0")/.." && pwd)
CODE="$TARGET/infra-2026-11-22"
RUN_DATE=2026-11-22
EVAL_OPTIONS=()
case "$STAGE" in pool-*)
    CODE="$TARGET/infra-region-pooling-2026-11-25"
    RUN_DATE=2026-11-25
    EVAL_OPTIONS=(--region-controls)
    ;; esac
mkdir -p "$CODE"
if [ "$SOURCE" != "$CODE" ]; then
    cp -R "$SOURCE/src" "$SOURCE/configs" "$SOURCE/scripts" "$CODE/"
    mkdir -p "$CODE/docs/experiments/2026-11-20-prompt-megatron"
    cp "$SOURCE/docs/experiments/2026-11-20-prompt-megatron/generation-results.json" "$CODE/docs/experiments/2026-11-20-prompt-megatron/"
fi
cd "$CODE"
export PYTHONPATH="$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TMPDIR="$TARGET/tmp"
mkdir -p "$TMPDIR"
for SEED in 11 22 33; do
    OUTPUT="$TARGET/results/shared-llm-$STAGE-$RUN_DATE/seed$SEED"
    mkdir -p "$OUTPUT"
    # 已有结果不覆盖；恢复时使用该目录的 resolved.yaml 和 --resume。
    if [ -e "$OUTPUT/metrics.jsonl" ] || [ -e "$OUTPUT/last.pt" ]; then
        echo "已存在运行记录，请恢复或另设结果目录：$OUTPUT" >&2
        exit 2
    fi
    python - "$STAGE" "$SEED" "$OUTPUT" <<'PY'
import sys,yaml
from pathlib import Path
stage,seed,output=sys.argv[1:]
config=yaml.safe_load(Path(f'configs/shared-llm-{stage}.yaml').read_text())
config['train']['seed']=int(seed)
config['train']['ckpt_dir']=output
Path(output,'resolved.yaml').write_text(yaml.safe_dump(config,sort_keys=False,allow_unicode=True))
PY
    python -u -m pfi.cli train --config "$OUTPUT/resolved.yaml" 2>&1 | tee "$OUTPUT/train.log"
    python scripts/evaluate_shared_cases.py --config "$OUTPUT/resolved.yaml" \
        --checkpoint "$OUTPUT/last.pt" --out "$OUTPUT/qa-cases.json" "${EVAL_OPTIONS[@]}"
done
python scripts/summarize_shared_recipe.py \
    --runs "$TARGET/results/shared-llm-$STAGE-$RUN_DATE" \
    --old-results docs/experiments/2026-11-20-prompt-megatron/generation-results.json \
    --out "$TARGET/results/shared-llm-$STAGE-$RUN_DATE/summary.json"
