#!/bin/bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
rank=$1
S=/mnt/sfs_turbo/kvio/vllm-ascend-tp16
cd "$S"
if [ "$rank" = 0 ]; then ip=192.168.0.196; extra=(); else ip=192.168.0.56; extra=(--headless); fi
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_IF_IP="$ip" VLLM_HOST_IP="$ip"
export HCCL_SOCKET_IFNAME=enp39s0f3 GLOO_SOCKET_IFNAME=enp39s0f3
export HCCL_IF_BASE_PORT=64220 VLLM_PORT=62220 VLLM_DP_MASTER_PORT=62230
export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=200
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
export TASK_QUEUE_ENABLE=1 VLLM_USE_V2_MODEL_RUNNER=0 OMP_NUM_THREADS=2
export ASCEND_CUSTOM_OPP_PATH="$S/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
export PYTHONPATH="/tmp/kvio-tp16-20261118/ubc/bootstrap:/mnt/sfs_turbo/kvio/experiments/glm53-ubc-node03-node05-20261117/python:$S:${PYTHONPATH:-}" PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR=/tmp/kvio-tp16-20261118/triton
mkdir -p /tmp/kvio-tp16-20261118
ulimit -c 0
git -c safe.directory="$S" rev-parse HEAD > /tmp/kvio-tp16-20261118/source-commit.txt
git -c safe.directory="$S" diff --stat > /tmp/kvio-tp16-20261118/source-diff-stat.txt
exec python -m vllm.entrypoints.cli.main serve /mnt/sfs_turbo/models/GLM-5.2-w4a4c4-mxfp4-10layer \
 --host 127.0.0.1 --port 29218 --served-model-name kvio-tp16-mtp3 \
 --tensor-parallel-size 16 --pipeline-parallel-size 1 --data-parallel-size 1 \
 --distributed-executor-backend mp --nnodes 2 --node-rank "$rank" \
 --master-addr 192.168.0.196 --master-port 30218 \
 --max-model-len 4352 --max-num-batched-tokens 256 --max-num-seqs 1 \
 --gpu-memory-utilization 0.065 --no-enable-prefix-caching --trust-remote-code --seed 1024 \
 --quantization ascend --kv-cache-dtype fp8 --attention-config '{"indexer_kv_dtype":"fp8"}' \
 --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
 --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4]}' \
 --no-async-scheduling --additional-config '{"enable_fused_mc2": 0, "enable_cpu_binding": false, "sparse_kv_offload_config": {"enabled": true, "transfer_backend": "kvio", "lookup_backend": "turbo_lookup", "async_maintain": true, "keep_device_kv_cache": false, "dram_size_per_dp_GB": 2, "topk_buffer_size": 4096, "prefetch_indexshare_kv": false, "enable_prefetch_with_hidden_states": false, "kvio_runtime": "ubc", "kvio_urma_endpoint": "/tmp/kvio-tp16-20261118/ubc/endpoint.yaml", "kvio_urma_library": "/mnt/sfs_turbo/kvio/experiments/glm53-ubc-node03-node05-20261117/native/libkvio_urma.so", "kvio_urma_kernel": "/mnt/sfs_turbo/kvio/experiments/glm53-ubc-node03-node05-20261117/native/kernel.o", "kvio_urma_device": "udmac0d1e2", "kvio_urma_devices": {"0": "udmac0d1e2", "1": "udmac0d1e2", "2": "udmac0d1e2", "3": "udmac0d1e2", "4": "udmac0d0e2", "5": "udmac0d0e2", "6": "udmac0d0e2", "7": "udmac0d0e2"}, "kvio_urma_aivs": 2, "kvio_urma_window": 16}}' --kv-transfer-config '{"kv_connector": "SfaRemoteD2HConnector", "kv_role": "kv_consumer", "kv_port": 46318, "engine_id": "tp16-ubc-20261118", "kv_connector_extra_config": {"transfer_backend": "kvio", "use_layerwise": true, "pd_read_timeout_s": 600.0, "kvio_pd_tp_hosts": ["192.168.0.196", "192.168.0.196", "192.168.0.196", "192.168.0.196", "192.168.0.196", "192.168.0.196", "192.168.0.196", "192.168.0.196", "192.168.0.56", "192.168.0.56", "192.168.0.56", "192.168.0.56", "192.168.0.56", "192.168.0.56", "192.168.0.56", "192.168.0.56"]}}' "${extra[@]}"
