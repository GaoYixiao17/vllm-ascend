source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PYTHONPATH=/experiment/python-deps MEMFABRIC_HYBRID_EXTEND_LIB_PATH=/experiment/memfabric-100/extend
export LD_LIBRARY_PATH=/experiment/python-deps/memfabric_hybrid.libs:/experiment/python-deps/memfabric_hybrid/lib:/experiment/memfabric-100/extend:$LD_LIBRARY_PATH
export ASCEND_CUSTOM_OPP_PATH=/experiment/sfa-opt-opp-nosplit-v2/vendors/custom_transformer:/experiment/artifacts/kvio-native-merge-20261025/opp/vendors/custom_transformer:/experiment/artifacts/full-base-opp/vendors/custom_transformer
export LD_LIBRARY_PATH=/experiment/sfa-opt-opp-nosplit-v2/vendors/custom_transformer/op_api/lib:/experiment/artifacts/kvio-native-merge-20261025/opp/vendors/custom_transformer/op_api/lib:/experiment/artifacts/full-base-opp/vendors/custom_transformer/op_api/lib:$LD_LIBRARY_PATH
export ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
python3 /experiment/test_real_shapes_large_pools32.py > /experiment/real-shapes-large-pools32.log 2>&1
