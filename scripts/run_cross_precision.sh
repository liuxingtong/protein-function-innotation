#!/usr/bin/env bash
# 用同一份 HF fp32 结果做基准，测量 bf16 下 HF 与 Megatron 各自偏离多少。
# 目的：判断 bf16 迁移是否引入额外误差，而不是用 fp32 阈值去卡 bf16。
set -euo pipefail
TARGET=/mnt/shared-storage-gpfs2/beam-gpfs02/gaozhangyang/liuxingtong/protein-function-innotation
mountpoint -q /mnt/shared-storage-gpfs2/beam-gpfs02 || { echo 'GPFS 未挂载' >&2; exit 2; }
SOURCE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$TARGET/results" "$TARGET/tmp"
RUN=$(mktemp -d "$TARGET/results/megatron-cross-precision-$(date +%Y%m%d-%H%M%S)-XXXXXX")
mkdir -p "$RUN/code"
cp -R "$SOURCE/src" "$RUN/code/"
cp "$SOURCE/scripts/cross_precision_report.py" "$RUN/cross_precision_report.py"
export PYTHONPATH="$RUN/code/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TMPDIR="$TARGET/tmp"
cd "$RUN"
MODEL="$TARGET/experiment-2026-11-20/Qwen2.5-0.5B"
CASES="$TARGET/experiment-2026-11-20/cases.json"
FEATURES="$TARGET/experiment-2026-11-20/features.pt"
python - <<'PY'
import torch
if torch.cuda.device_count() < 2:
    raise SystemExit('需要至少两张 GPU')
print('GPU', torch.cuda.device_count(), torch.cuda.get_device_name(0))
PY
BASE=(--model "$MODEL" --cases "$CASES" --features "$FEATURES" --out "$RUN" --tokens 4 --seed 11 --tf32 off)
# 各阶段都把阈值放到很大，只求写出结果文件；真正的判据是下面的跨精度对照。
# --allow-precision-mismatch 只在跨精度对照里用：这里 dtype 本来就是要比较的变量。
LOOSE=(--atol 1e9 --rtol 1e9 --criterion statistical --max-relative-l2 1e9 --allow-precision-mismatch)
echo "== HF fp32 =="
python -u -m pfi.megatron_qwen_check --engine hf "${BASE[@]}" --dtype fp32 "${LOOSE[@]}" 2>&1 | tee hf-fp32.log
mv -f hf-tp1-rank0.pt fp32-hf.pt
echo "== HF bf16 =="
python -u -m pfi.megatron_qwen_check --engine hf "${BASE[@]}" --dtype bf16 "${LOOSE[@]}" 2>&1 | tee hf-bf16.log
mv -f hf-tp1-rank0.pt bf16-hf.pt
echo "== Megatron TP1 fp32 =="
torchrun --standalone --nproc_per_node=1 -m pfi.megatron_qwen_check --engine megatron "${BASE[@]}" \
    --dtype fp32 "${LOOSE[@]}" --reference "$RUN/fp32-hf.pt" 2>&1 | tee mg-fp32.log
mv -f megatron-tp1-rank0.pt fp32-mg-tp1.pt
echo "== Megatron TP1 bf16 =="
torchrun --standalone --nproc_per_node=1 -m pfi.megatron_qwen_check --engine megatron "${BASE[@]}" \
    --dtype bf16 "${LOOSE[@]}" --reference "$RUN/fp32-hf.pt" 2>&1 | tee mg-bf16.log
mv -f megatron-tp1-rank0.pt bf16-mg-tp1.pt
echo "== 跨精度汇总（基准 = HF fp32）=="
python cross_precision_report.py "$RUN" valid_logits loss prompt_grad translator_grad \
    2>&1 | tee cross-precision.log
echo CROSS_DONE
