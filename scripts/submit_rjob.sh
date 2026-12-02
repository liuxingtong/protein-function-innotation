#!/usr/bin/env bash
# 把当前仓库打包提交到 H 集群（H200）跑冒烟测试。
# 用法：在仓库根目录执行
#     bash scripts/submit_rjob.sh smoke
#     bash scripts/submit_rjob.sh pytest
set -euo pipefail

source /etc/profile.d/ssh-init.sh

MODE=${1:-smoke}
NAME="-pfa${MODE}-$(date +%s)"
IMAGE=${IMAGE:-registry.h.pjlab.org.cn/ailab-deepdivegzy-deepdivegzy_gpu/slime:v0}
GROUP=${GROUP:-deepdivegzy_gpu_pool}
NS=${NS:-ailab-deepdivegzy}

case "$MODE" in
  smoke)  CMD="PYTHONPATH=src python -m pfa.cli smoke --steps 20 --size 256" ;;
  pytest) CMD="PYTHONPATH=src python -m pytest -q tests" ;;
  megatron) CMD="PYTHONPATH=src python -m pfa.cli megatron-smoke" ;;
  *) echo "未知模式: $MODE (smoke|pytest|megatron)"; exit 1 ;;
esac

echo "== submit $NAME =="
rjob submit --name "$NAME" --folder "$PWD" --namespace "$NS" \
  --charged-group "$GROUP" --gpu 1 --cpu 8 --memory 64000 \
  --private-machine=group --share-host-shm True \
  --image "$IMAGE" --image-pull-policy=IfNotPresent \
  -- bash -lc "cd /workdir/rjob/src && $CMD" 2>&1 | tail -3

echo "== 等 60s 后看日志 =="
echo "  rjob list | grep $NAME"
echo "  rjob logs job <rjob_name> --namespace $NS -n 200"
