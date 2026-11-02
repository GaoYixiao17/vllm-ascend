add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    set(sfa_offload_opt_depends attention/common CACHE INTERNAL "Dependencies for sfa_offload_opt")
    target_sources(op_host_aclnnInner PRIVATE sfa_offload_opt_def.cpp)
endif()

add_ops_compile_options(
    OP_NAME SfaOffloadOpt
    OPTIONS --cce-auto-sync=off -Wno-deprecated-declarations -Werror
)
# A3 uses the same non-relocatable loading mode as SfaOffloadC8.
if (ASCEND_COMPUTE_UNIT MATCHES "ascend950")
    add_ops_compile_options(OP_NAME SfaOffloadOpt OPTIONS --op_relocatable_kernel_binary=true)
endif()
target_include_directories(optiling PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE sfa_offload_opt ACLNNTYPE aclnn_inner)
endif()
