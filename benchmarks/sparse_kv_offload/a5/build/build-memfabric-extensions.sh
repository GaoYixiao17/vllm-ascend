#!/usr/bin/env bash
set -euo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
pd_root=/workspace/pd-validation
mf_source=$pd_root/memfabric-source
extend_dir=$pd_root/extend
mkdir -p "$extend_dir"
cd "$extend_dir"
bisheng -x asc "$mf_source/src/hybm/csrc/copy_extend/hybm_copy_kernel.cpp" \
    -fPIC -shared -O2 -o libmf_hybm_copy_extend.so --cce-aicore-arch=dav-c310
ops_dir=$mf_source/src/acc_offload/csrc/operators
bisheng -x asc "$ops_dir/acc_offload_sparse_copy.cpp" "$ops_dir/acc_offload_group_pack_copy.cpp" \
    -fPIC -shared -O2 -o libmf_hybm_accoffload_kernel.so --cce-aicore-arch=dav-c310
torch_dir=$(python3 -c 'import torch,os; print(os.path.dirname(torch.__file__))')
npu_dir=$(python3 -c 'import torch_npu,os; print(os.path.dirname(torch_npu.__file__))')
abi_val=$(python3 -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
g++ -c -fPIC -std=c++17 -O2 -D_GLIBCXX_USE_CXX11_ABI="$abi_val" \
    -isystem "$ops_dir" -isystem "$ASCEND_HOME_PATH/include" \
    -isystem "$ASCEND_HOME_PATH/include/experiment/runtime/runtime" \
    -isystem "$torch_dir/include" -isystem "$torch_dir/include/torch/csrc/api/include" \
    -isystem "$npu_dir/include" \
    "$mf_source/src/acc_offload/csrc/launch/acc_offload_operators_launch.cpp" \
    -o acc_offload_operators_launch.o
g++ -shared -fPIC -o libmf_hybm_accoffload.so acc_offload_operators_launch.o \
    -L. -lmf_hybm_accoffload_kernel -L"$torch_dir/lib" -ltorch -lc10 -ltorch_python \
    -L"$npu_dir/lib" -ltorch_npu -L"$ASCEND_HOME_PATH/lib64" -lopapi \
    '-Wl,-rpath,$ORIGIN' -Wl,-rpath,"$torch_dir/lib" -Wl,-rpath,"$npu_dir/lib" \
    -Wl,-rpath,"$ASCEND_HOME_PATH/lib64"
ls -lh "$extend_dir"/*.so
