add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    set(sfa_offload_c16_depends attention/common CACHE INTERNAL
        "Dependencies for sfa_offload_c16")
    target_sources(op_host_aclnn PRIVATE
        sfa_offload_c16_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME SfaOffloadC16
    OPTIONS
        --cce-auto-sync=off
        -Wno-deprecated-declarations
        -Werror
        -fpermissive
        -mllvm -cce-vf-remove-membar=false
        -mllvm -cce-aicore-hoist-movemask=false
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE sfa_offload_c16 ACLNNTYPE aclnn)
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
endif()
