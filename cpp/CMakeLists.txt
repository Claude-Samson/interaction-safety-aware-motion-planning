cmake_minimum_required(VERSION 3.16)
project(isa_mpc_cpp17 VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenMP)

add_library(isa_mpc_core STATIC
  src/prediction/imm_filter.cpp
  src/occupancy/polygon_occupancy.cpp
  src/ego/ego_model.cpp
  src/integration/planning_integration.cpp
)

target_include_directories(isa_mpc_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(isa_mpc_core PRIVATE
  -O3 -Wall -Wextra -Wpedantic
)

if(OpenMP_CXX_FOUND)
  target_link_libraries(isa_mpc_core PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(isa_mpc_core PUBLIC ISA_MPC_HAS_OPENMP=1)
endif()

add_executable(test_golden_parity tests/test_golden_parity.cpp)
target_link_libraries(test_golden_parity PRIVATE isa_mpc_core)
target_compile_options(test_golden_parity PRIVATE -O3 -Wall -Wextra)

add_executable(bench_realtime bench/bench_realtime.cpp)
target_link_libraries(bench_realtime PRIVATE isa_mpc_core)
target_compile_options(bench_realtime PRIVATE -O3 -Wall -Wextra)

enable_testing()
add_test(
  NAME GoldenVectorParity
  COMMAND test_golden_parity ${CMAKE_CURRENT_SOURCE_DIR}/../docs/results/v1_0_cpp17_golden_vectors.json
)
