#!/usr/bin/env bash
set -euo pipefail
TARGET=/mnt/shared-storage-gpfs2/beam-gpfs02/gaozhangyang/liuxingtong/protein-function-innotation
# 必须确认真实挂载，避免把结果写进与共享存储同名的容器空目录。
mountpoint -q /mnt/shared-storage-gpfs2/beam-gpfs02
printf 'EXISTING_LIUXINGTONG\n'
ls -ld /mnt/shared-storage-gpfs2/beam-gpfs02/gaozhangyang/liuxingtong || true
mkdir -p "$TARGET/experiment-2026-11-20" "$TARGET/results"
SOURCE=/mnt/shared-storage-user/gaozhangyang/liuxingtong/protein-function-innotation
if [ -d "$SOURCE/experiment-2026-11-20" ]; then
    cp -an "$SOURCE/experiment-2026-11-20/." "$TARGET/experiment-2026-11-20/"
    cp -an "$SOURCE/results/." "$TARGET/results/"
else
    cp -an /workdir/rjob/src/. "$TARGET/experiment-2026-11-20/"
fi
cd "$TARGET/experiment-2026-11-20"
# 模型已集中到 pfi/modeling.py；提交时携带完整 src/pfi，不能只复制实验脚本。
PACKAGE_SRC=/workdir/rjob/src/src
if [ ! -d "$PACKAGE_SRC/pfi" ]; then
    PACKAGE_SRC="$SOURCE/src"
fi
if [ ! -d "$PACKAGE_SRC/pfi" ]; then
    echo '缺少完整 src/pfi 源码，请随作业一起打包提交' >&2
    exit 2
fi
mkdir -p "$TARGET/experiment-2026-11-20/runtime-src"
cp -R "$PACKAGE_SRC/pfi" "$TARGET/experiment-2026-11-20/runtime-src/"
export PYTHONPATH="$TARGET/experiment-2026-11-20/runtime-src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$TARGET/hf-cache"
export TMPDIR="$TARGET/tmp"
mkdir -p "$TMPDIR"
sha256sum Qwen2.5-0.5B/model.safetensors
printf 'EXPERIMENT_CWD=%s\n' "$PWD"
python -u -m pfi.prompt_experiment --model Qwen2.5-0.5B --cases cases.json --features features.pt --out "$TARGET/results/generation-2026-11-20" 2>&1 | tee "$TARGET/results/generation-2026-11-20.log"
python - "$TARGET/results/generation-2026-11-20/results.json" <<'PY'
import base64,sys
from pathlib import Path
print('RESULT_BASE64',base64.b64encode(Path(sys.argv[1]).read_bytes()).decode())
PY
