set -euo pipefail
cd /workdir/rjob/src
export CUDA_DEVICE_MAX_CONNECTIONS=1
export OMP_NUM_THREADS=4
torchrun --standalone --nproc_per_node=1 megatron_parity.py --out parity-output
torchrun --standalone --nproc_per_node=2 megatron_parity.py --out parity-output
