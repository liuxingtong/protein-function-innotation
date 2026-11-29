set -euo pipefail
cd /workdir/rjob/src
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=30
export HF_HUB_ETAG_TIMEOUT=15
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python -u prompt_experiment.py --model Qwen2.5-0.5B --cases cases.json --features features.pt --out output
python - <<'PY'
import base64
from pathlib import Path
print('RESULT_BASE64',base64.b64encode(Path('output/results.json').read_bytes()).decode())
PY
