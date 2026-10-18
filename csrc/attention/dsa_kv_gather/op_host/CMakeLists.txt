# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

add_op_to_compiled_list()
if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE dsa_kv_gather_def.cpp)
endif()
add_ops_compile_options(OP_NAME DsaKvGather OPTIONS --cce-auto-sync=off)
if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE dsa_kv_gather ACLNNTYPE aclnn)
    target_sources(${OPHOST_NAME}_infer_obj PRIVATE dsa_kv_gather_proto.cpp)
endif()
