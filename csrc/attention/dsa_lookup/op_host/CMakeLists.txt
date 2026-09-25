add_op_to_compiled_list()

if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE dsa_lookup_def.cpp)
endif()

add_ops_compile_options(
        OP_NAME DsaLookup
        OPTIONS --cce-auto-sync=off
                -Wno-deprecated-declarations
                -Werror
                --op_relocatable_kernel_binary=true
)

if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE dsa_lookup ACLNNTYPE aclnn)
    target_sources(${OPHOST_NAME}_infer_obj PRIVATE
        dsa_lookup_proto.cpp
    )
endif()
