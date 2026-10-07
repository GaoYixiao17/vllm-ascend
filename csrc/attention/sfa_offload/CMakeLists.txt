# Selecting the shared operator builds both cache dtype specializations.
if(sfa_offload IN_LIST ASCEND_OP_NAME)
    list(APPEND ASCEND_OP_NAME sfa_offload_c8 sfa_offload_c16)
endif()
add_subdirectory(sfa_offload_c8)
add_subdirectory(sfa_offload_c16)
