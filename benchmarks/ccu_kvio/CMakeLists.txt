cmake_minimum_required(VERSION 3.20)
project(ccu_kvio LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
if(NOT CANN_ROOT)
  set(CANN_ROOT "$ENV{ASCEND_HOME_PATH}")
endif()
find_package(Threads REQUIRED)
add_executable(ccu_kvio main.cpp)
target_include_directories(ccu_kvio BEFORE PRIVATE
  ${CANN_ROOT}/include ${CANN_ROOT}/include/hccl
  ${CANN_ROOT}/include/hcomm ${CANN_ROOT}/include/hcomm/ccu
  ${CANN_ROOT}/pkg_inc ${CANN_ROOT}/pkg_inc/hcomm/ccu)
target_link_directories(ccu_kvio PRIVATE ${CANN_ROOT}/lib64)
target_link_libraries(ccu_kvio PRIVATE -Wl,--no-as-needed hcomm asccomm_ccu ascendcl c_sec Threads::Threads)
target_compile_options(ccu_kvio PRIVATE -Wall -Wextra)
enable_testing()
add_executable(contract_test contract_test.cpp)
target_compile_options(contract_test PRIVATE -UNDEBUG)
add_test(NAME contract COMMAND contract_test)
