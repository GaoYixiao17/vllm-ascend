#!/bin/bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /previous/runtime-env.sh
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export VLLM_PORT=56710 VLLM_DP_MASTER_PORT=56810
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export VLLM_PORT=56710 VLLM_DP_MASTER_PORT=56810
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export VLLM_PORT=56710 VLLM_DP_MASTER_PORT=56810
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export VLLM_PORT=56710 VLLM_DP_MASTER_PORT=56810
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export VLLM_PORT=56710 VLLM_DP_MASTER_PORT=56810
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export VLLM_PORT=56710 VLLM_DP_MASTER_PORT=56810
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export VLLM_PORT=56710 VLLM_DP_MASTER_PORT=56810
export HCCL_IF_IP=192.168.0.112
export HCCL_SOCKET_IFNAME=enp39s0f3 GLOO_SOCKET_IFNAME=enp39s0f3 TP_SOCKET_IFNAME=enp39s0f3
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=180 HCCL_BUFFSIZE=512 VLLM_NO_USAGE_STATS=1
export VLLM_HOST_IP=192.168.0.112
export ASCEND_CUSTOM_OPP_PATH=/experiment/sfa-opt-opp-nosplit-v2/vendors/custom_transformer:/experiment/artifacts/kvio-native-merge-20261025/opp/vendors/custom_transformer:/experiment/artifacts/full-base-opp/vendors/custom_transformer
export LD_LIBRARY_PATH=/experiment/sfa-opt-opp-nosplit-v2/vendors/custom_transformer/op_api/lib:/experiment/artifacts/kvio-native-merge-20261025/binding:/experiment/artifacts/kvio-native-merge-20261025/opp/vendors/custom_transformer/op_api/lib:/experiment/artifacts/full-base-opp/vendors/custom_transformer/op_api/lib:${LD_LIBRARY_PATH:-}
export IBV_DRIVERS=/experiment/rdma-lib/libhrn5
export LD_LIBRARY_PATH=/experiment/rdma-lib:$LD_LIBRARY_PATH
export PYTHONPATH=/experiment/python-deps:/experiment/replay-sfa-opt-matched-hot-dp16-20261026/bootstrap:/experiment/runner16-opt:/experiment/source:${PYTHONPATH:-}
export MEMFABRIC_HYBRID_EXTEND_LIB_PATH=/experiment/memfabric-100/extend
export LD_LIBRARY_PATH=/experiment/python-deps/memfabric_hybrid.libs:/experiment/python-deps/memfabric_hybrid/lib:/experiment/memfabric-100/extend:$LD_LIBRARY_PATH
cd /experiment/source
export VLLM_PORT=56910 VLLM_DP_MASTER_PORT=57010
export VLLM_PORT=57310 VLLM_DP_MASTER_PORT=57410
export VLLM_PORT=57710 VLLM_DP_MASTER_PORT=57810
exec /usr/local/python3.12.13/bin/python -m vllm.entrypoints.cli.main serve /mnt/sfs_turbo/models/GLM-5.2-w4a4c8-mxfp4 --host 0.0.0.0 --port 8966 --served-model-name glm-full-li-c8 --tensor-parallel-size 1 --data-parallel-size 16 --data-parallel-size-local 8 --data-parallel-start-rank 8 --data-parallel-address 192.168.0.100 --data-parallel-rpc-port 30326 --enable-expert-parallel --quantization ascend --trust-remote-code --enable-prefix-caching --seed 1024 --max-model-len 69632 --max-num-seqs 32 --max-num-batched-tokens 128 --gpu-memory-utilization 0.94 --kv-cache-dtype fp8 --attention-config '{"indexer_kv_dtype": "fp8"}' --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": true}' --additional-config '{"enable_fused_mc2": 0, "sparse_kv_offload_config": {"enabled": true, "lookup_backend": "turbo_lookup", "async_maintain": true, "keep_device_kv_cache": false, "dram_size_per_dp_GB": 16, "topk_buffer_size": 4096, "prefetch_indexshare_kv": false, "enable_prefetch_with_hidden_states": false, "prefetch_top_k": 2048}}' --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [12, 16, 24, 32, 48, 64, 96, 128]}' --num-gpu-blocks-override 2048 --headless --kv-transfer-config '{"kv_connector": "SfaRemoteD2HConnector", "kv_role": "kv_consumer", "kv_port": 44580, "engine_id": "dp16-matched-hot-offload", "kv_connector_extra_config": {"transfer_backend": "memfabric", "memfabric_transfer_protocol": "device_urma", "use_layerwise": true}}'
