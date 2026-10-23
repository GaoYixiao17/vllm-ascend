export OMP_NUM_THREADS=8
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_HOST_IP=192.168.0.112
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MF_HYBM_URMA_SWAP_SPACE_SIZE=64
export MEMFABRIC_HYBRID_EXTEND_LIB_PATH=/workspace/pd-validation/extend
export LD_LIBRARY_PATH=$MEMFABRIC_HYBRID_EXTEND_LIB_PATH:/usr/local/python3.12.13/lib/python3.12/site-packages/memfabric_hybrid/lib:$LD_LIBRARY_PATH
ulimit -c 0
