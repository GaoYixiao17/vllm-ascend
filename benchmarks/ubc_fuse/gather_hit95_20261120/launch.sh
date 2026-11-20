#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
export GATHER_RANK="${1:?rank required}"
export ASCEND_RT_VISIBLE_DEVICES="$GATHER_RANK" OMP_NUM_THREADS=2
if (( GATHER_RANK < 4 )); then export BENCH_UDMA=udmac0d1e2; else export BENCH_UDMA=udmac0d0e2; fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1
root=/mnt/sfs_turbo/kvio/experiments
c8="$root/ubc-fuse-20261117/opp-c8/vendors/custom_transformer"
gather="$root/dsa-commit-acceptance-20261117/source/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
tp16=/mnt/sfs_turbo/kvio/vllm-ascend-tp16/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
export ASCEND_CUSTOM_OPP_PATH="$c8:$gather:$tp16"
export TRITON_CACHE_DIR="$PWD/triton"
exec python -u bench.py "$@"
