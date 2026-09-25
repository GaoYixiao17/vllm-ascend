target_sources(opapi PRIVATE
        ../op_api/aclnn_dsa_maintain.cpp
        ../op_api/l0_dsa_maintain.cpp
)

target_include_directories(opapi PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../op_api
)

if (NOT BUILD_OPEN_PROJECT)
    target_sources(aclnn_ops_train PRIVATE
            ../op_api/aclnn_dsa_maintain.cpp
            ../op_api/l0_dsa_maintain.cpp
    )

    target_sources(aclnn_ops_infer PRIVATE
            ../op_api/aclnn_dsa_maintain.cpp
            ../op_api/l0_dsa_maintain.cpp
    )
endif ()

target_sources(opsproto PRIVATE
        dsa_maintain_impl.cpp
        dsa_maintain_proto.cpp
)

install(FILES ../op_api/aclnn_dsa_maintain.h
        DESTINATION ${ACLNN_INC_INSTALL_DIR} OPTIONAL
)
