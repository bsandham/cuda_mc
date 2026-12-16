cmake_minimum_required(VERSION 3.25)
project(cuda_mc_consumer LANGUAGES CXX CUDA)

find_package(cuda_mc CONFIG REQUIRED)
add_executable(check_install main.cu)
target_link_libraries(check_install PRIVATE cuda_mc::cuda_mc)
