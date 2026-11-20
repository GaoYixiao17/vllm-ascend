#!/bin/bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
R=/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117/model10l/node03-ubc-node05-mf-20261118-003138/node03-retry2
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_IF_IP=192.168.0.214 VLLM_HOST_IP=192.168.0.214
export HCCL_SOCKET_IFNAME=enp39s0f3 GLOO_SOCKET_IFNAME=enp39s0f3
export HCCL_IF_BASE_PORT=63520 VLLM_PORT=61520 VLLM_DP_MASTER_PORT=61530
export HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_HOST_SOCKET_PORT_RANGE=auto
export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=128
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
export TASK_QUEUE_ENABLE=1 VLLM_USE_V2_MODEL_RUNNER=0 OMP_NUM_THREADS=2
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1 VLLM_ASCEND_ENABLE_PREFETCH_MLP=1
export ASCEND_CUSTOM_OPP_PATH=/mnt/sfs_turbo/kvio/experiments/dsa-commit-acceptance-20261117/source/vllm_ascend/_cann_ops_custom/vendors/custom_transformer:/mnt/sfs_turbo/kvio/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
export PYTHONPATH="/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117/model10l/node03-ubc-node05-mf-20261118-003138/runtime:${PYTHONPATH:-}"
export TRITON_CACHE_DIR="/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117/model10l/node03-ubc-node05-mf-20261118-003138/node03/cache/triton" PYTHONDONTWRITEBYTECODE=1

export MEMFABRIC_HYBRID_EXTEND_LIB_PATH=/mnt/sfs_turbo/kvio/experiments/glm53-6layer-node07-64k-mtp3-20261117/memfabric/extend
export LD_LIBRARY_PATH="$MEMFABRIC_HYBRID_EXTEND_LIB_PATH:/mnt/sfs_turbo/kvio/experiments/glm53-6layer-node07-64k-mtp3-20261117/memfabric/runtime-1.3-cann91/memfabric_hybrid/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="/mnt/sfs_turbo/kvio/experiments/glm53-6layer-node07-64k-mtp3-20261117/memfabric/runtime-1.3-cann91:/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117/python:$PYTHONPATH"
export MF_HYBM_URMA_SWAP_SPACE_SIZE=64

ulimit -c 0
cd "/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117/model10l/node03-ubc-node05-mf-20261118-003138/runtime"
exec python -m vllm.entrypoints.openai.api_server \
 --model /mnt/sfs_turbo/models/GLM-5.2-w4a4c4-mxfp4-10layer \
 --host 127.0.0.1 --port 19025 --served-model-name glm52-10l-fuse \
 --tensor-parallel-size 8 --data-parallel-size 1 --enable-expert-parallel \
 --max-model-len 67584 --max-num-batched-tokens 1024 --max-num-seqs 1 \
 --gpu-memory-utilization 0.15 --kv-cache-memory-bytes 671088640 --no-enable-prefix-caching --trust-remote-code \
 --seed 1024 --block-size 128 --num-gpu-blocks-override 540 --quantization ascend \
 --kv-cache-dtype fp8 --attention-config '{"indexer_kv_dtype":"fp8"}' \
 --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4]}' \
 --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
 --additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":false,"multistream_overlap_shared_expert":true,"enable_dsa_cp":true,"sparse_kv_offload_config":{"enabled":true,"transfer_backend":"urma_fused","lookup_backend":"turbo_lookup","async_maintain":true,"keep_device_kv_cache":true,"dram_size_per_dp_GB":2,"topk_buffer_size":4096,"prefetch_indexshare_kv":false,"enable_prefetch_with_hidden_states":false,"attention_backend":"gather_sfa","prefetch_top_k":2048,"urma_config":{"library":"/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117/native/libkvio_urma.so","kernel":"/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117/native/kernel.o","endpoint":"/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117/model10l/node03-ubc-node05-mf-20261118-003138/node03-retry2/endpoint.yaml","device_names":{"0":"udmac0d1e2","1":"udmac0d1e2","2":"udmac0d1e2","3":"udmac0d1e2","4":"udmac0d0e2","5":"udmac0d0e2","6":"udmac0d0e2","7":"udmac0d0e2"},"aivs":8,"window":16}}}' \
 --no-async-scheduling
