cmake_minimum_required(VERSION 3.25)

# Permit an explicit target for machines without an attached GPU.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()
# Include the standard Linux toolkit location when nvcc is outside PATH.
list(APPEND CMAKE_PROGRAM_PATH "/usr/local/cuda/bin")
project(cuda_mc LANGUAGES CUDA)

include(GNUInstallDirs)
if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
endif()

add_library(cuda_mc INTERFACE)
add_library(cuda_mc::cuda_mc ALIAS cuda_mc)
target_compile_features(cuda_mc INTERFACE cuda_std_17)
target_include_directories(cuda_mc INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

if(PROJECT_IS_TOP_LEVEL AND BUILD_TESTING)
    add_executable(test_engine tests/engine.cu)
    target_link_libraries(test_engine PRIVATE cuda_mc::cuda_mc)
    add_test(NAME engine COMMAND test_engine)
endif()

option(CUDA_MC_BUILD_BENCHMARKS "Build CUDA microbenchmarks" ${PROJECT_IS_TOP_LEVEL})
if(CUDA_MC_BUILD_BENCHMARKS)
    foreach(name IN ITEMS scheduling sampling)
        add_executable(benchmark_${name} benchmarks/${name}.cu)
        target_link_libraries(benchmark_${name} PRIVATE cuda_mc::cuda_mc)
    endforeach()
endif()

install(TARGETS cuda_mc EXPORT cuda_mcTargets)
install(DIRECTORY include/cuda_mc DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT cuda_mcTargets NAMESPACE cuda_mc:: FILE cuda_mcConfig.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cuda_mc)
