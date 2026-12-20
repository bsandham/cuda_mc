cmake_minimum_required(VERSION 3.25)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()
list(APPEND CMAKE_PROGRAM_PATH "/usr/local/cuda/bin")
project(cuda_mc LANGUAGES CXX CUDA)

include(GNUInstallDirs)
include(FetchContent)
# Sibling builds can consume the exact release archive before it is published.
# Both sources must pass the same checksum.
set(sobol_archive simd_mc_sobol-0.5.0-headers.tar.gz)
set(sobol_url "${CMAKE_CURRENT_SOURCE_DIR}/../sobol/build/dist/${sobol_archive}")
if(NOT EXISTS "${sobol_url}")
    set(sobol_url "https://github.com/bsandham/sobol/releases/download/v0.5.0/${sobol_archive}")
endif()
FetchContent_Declare(sobol
    URL "${sobol_url}"
    URL_HASH SHA256=47d74207e11fe514ea44aca4be7f88fce1b8be8a4d8ea425e489016cbdd1d5a8)
FetchContent_MakeAvailable(sobol)
find_package(simd_mc_sobol 0.5.0 EXACT CONFIG REQUIRED PATHS "${sobol_SOURCE_DIR}" NO_DEFAULT_PATH)

add_library(cuda_mc STATIC src/prepare.cpp)
find_package(OpenMP COMPONENTS CXX QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(cuda_mc PRIVATE OpenMP::OpenMP_CXX)
endif()
add_library(cuda_mc::cuda_mc ALIAS cuda_mc)
target_compile_features(cuda_mc PUBLIC cuda_std_17)
target_link_libraries(cuda_mc PRIVATE $<BUILD_INTERFACE:simd_mc_sobol::simd_mc_sobol>)
target_include_directories(cuda_mc PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${sobol_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/cuda_mc/vendor>)

add_executable(example_walk examples/walk.cu)
target_link_libraries(example_walk PRIVATE cuda_mc::cuda_mc)

enable_testing()
add_executable(test_sobol tests/sobol.cpp)
target_link_libraries(test_sobol PRIVATE cuda_mc simd_mc_sobol::simd_mc_sobol)
add_test(NAME sobol COMMAND test_sobol)
add_executable(test_engine tests/engine.cu)
target_link_libraries(test_engine PRIVATE cuda_mc)
add_test(NAME engine COMMAND test_engine)
add_executable(benchmark_sampling benchmarks/sampling.cu)
target_link_libraries(benchmark_sampling PRIVATE cuda_mc)
add_executable(benchmark_portfolio benchmarks/portfolio.cu)
target_link_libraries(benchmark_portfolio PRIVATE cuda_mc)
add_executable(benchmark_sweep benchmarks/sweep.cu)
target_link_libraries(benchmark_sweep PRIVATE cuda_mc)
add_executable(benchmark_replicates benchmarks/replicates.cu)
target_link_libraries(benchmark_replicates PRIVATE cuda_mc)

install(TARGETS cuda_mc EXPORT cuda_mcTargets)
install(DIRECTORY include/cuda_mc DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
# NVCC needs only the transport type. Keep the installed target self-contained
# without installing over a consumer's independent Sobol package.
install(FILES "${sobol_SOURCE_DIR}/include/sobol/path_basis.hpp"
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/cuda_mc/vendor/sobol)
install(FILES "${sobol_SOURCE_DIR}/share/licenses/simd_mc_sobol/LICENSE"
        DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/cuda_mc/simd_mc_sobol)
configure_file(cmake/cuda_mcConfig.cmake.in cuda_mcConfig.cmake @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/cuda_mcConfig.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cuda_mc)
install(EXPORT cuda_mcTargets NAMESPACE cuda_mc:: FILE cuda_mcTargets.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cuda_mc)
