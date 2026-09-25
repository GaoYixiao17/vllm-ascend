add_modules_sources_aicpu(
    OPTYPE dsa_maintain
    ACLNNTYPE aclnn_exclude
)

# The generic AICPU helper only auto-discovers *_infershape.cpp files.  Keep
# the V1 GE prototype in cust_proto and the V2 infer implementation in the
# infer object, whose compile options disable V1 registration.
if(BUILD_OPEN_PROJECT)
    add_infer_modules()
    target_sources(${OPHOST_NAME}_infer_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host/dsa_maintain_impl.cpp
    )
    target_sources(cust_proto PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host/dsa_maintain_proto.cpp
    )
endif()

set(DSA_MAINTAIN_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/cpukernel/impl/dsa_maintain_kernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cpukernel/impl/dsa_maintain_kernel.h
)
set(DSA_MAINTAIN_JSON
    ${CMAKE_CURRENT_SOURCE_DIR}/cpukernel/op_info_cfg/aicpu_kernel/cust_aicpu_kernel.json
)

if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
    add_aicpu_cust_kernel_modules(
        dsa_maintain
        "${DSA_MAINTAIN_SOURCES}"
        "${DSA_MAINTAIN_JSON}"
    )
else()
    add_aicpu_kernel_modules()
    target_sources(${OPHOST_NAME}_aicpu_obj PRIVATE
        ${DSA_MAINTAIN_SOURCES}
    )
endif()
