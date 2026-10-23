#!/usr/bin/env bash
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=400
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1
export OMP_NUM_THREADS=8
export VLLM_HOST_IP=192.168.0.112
export VLLM_USE_V2_MODEL_RUNNER=0
unset ASCEND_CUSTOM_OPP_PATH
export PYTHONPATH=/workspace/mxfp4-offload/capture_bootstrap:${PYTHONPATH:-}
ulimit -c 0
exec vllm serve /workspace/baseline-mxfp4/model \
    --host 127.0.0.1 --port 8110 --api-server-count 1 \
    --data-parallel-size 1 --tensor-parallel-size 8 --enable-expert-parallel \
    --max-model-len 67584 --max-num-batched-tokens 4096 --max-num-seqs 1 \
    --served-model-name glm52-mxfp4 --gpu-memory-utilization 0.9 \
    --no-enable-prefix-caching --trust-remote-code --enforce-eager --seed 1024 --block-size 128 --num-gpu-blocks-override 540 \
    --quantization ascend --enable-auto-tool-choice --tool-call-parser glm47 \
    --reasoning-parser glm47 --kv-cache-dtype fp8 \
    --attention-config '{"indexer_kv_dtype":"fp8"}' \
    --additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":true,"multistream_overlap_shared_expert":true,"enable_dsa_cp":true}' \
 --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}'
