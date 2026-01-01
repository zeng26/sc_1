
# # 1. 规定最低版本（必须写，防止兼容性问题）
# cmake_minimum_required(VERSION 3.22)

# # 2. 定义项目名称和语言
# project(fdtd_test VERSION 1.0 LANGUAGES CXX)

# # 3. 指定 C++ 标准（大厂通常要求 C++11/14/17/20）
# # set(CMAKE_CXX_STANDARD 17)
# # set(CMAKE_CXX_STANDARD_REQUIRED ON)
# set(CMAKE_CXX_STANDARD 17)
# set(CMAKE_CXX_STANDARD_REQUIRED True)
# find_package(OpenMP REQUIRED)
# include(FetchContent)
# FetchContent_Declare(
#   googletest
#   URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
# )
# set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
# FetchContent_MakeAvailable(googletest)

# add_library(fdtd_lib ./src/fdtd2d_test.cpp)
# target_link_libraries(fdtd_lib PUBLIC OpenMP::OpenMP_CXX)

# # 4. 编译测试程序
# add_executable(run_tests ./test/test_fdtd2d.cpp)
# target_link_libraries(run_tests PRIVATE fdtd_lib gtest_main)

# # 5. 启用测试发现
# include(GoogleTest)
# gtest_discover_tests(run_tests)


# add_executable(cpp_fdtd_2d_v0 ./src/fdtd2d_cpp.cpp)
# target_compile_options(cpp_fdtd_2d_v0 PRIVATE -g -fno-omit-frame-pointer)

# add_executable(cpp_fdtd_3d_v0 ./src/fdtd3d_cpp.cpp)
# target_compile_options(cpp_fdtd_3d_v0 PRIVATE -g -fno-omit-frame-pointer)


# if(OpenMP_CXX_FOUND)
#     target_link_libraries(cpp_fdtd_2d_v0 PRIVATE OpenMP::OpenMP_CXX)
# endif()
# if(OpenMP_CXX_FOUND)
#     target_link_libraries(cpp_fdtd_2d_v0 PRIVATE OpenMP::OpenMP_CXX)
# endif()
# if(MSVC)
#     # Windows Visual Studio 选项
#     target_compile_options(cpp_fdtd_2d_v0 PRIVATE /O2 /arch:AVX2)
# else()
#     # Linux (GCC/Clang) 选项
#     target_compile_options(cpp_fdtd_2d_v0 PRIVATE -O3 -march=native)
# endif()


# if(OpenMP_CXX_FOUND)
#     target_link_libraries(cpp_fdtd_3d_v0 PRIVATE OpenMP::OpenMP_CXX)
# endif()
# if(OpenMP_CXX_FOUND)
#     target_link_libraries(cpp_fdtd_3d_v0 PRIVATE OpenMP::OpenMP_CXX)
# endif()
# if(MSVC)
#     # Windows Visual Studio 选项
#     target_compile_options(cpp_fdtd_3d_v0 PRIVATE /O2 /arch:AVX2)
# else()
#     # Linux (GCC/Clang) 选项
#     target_compile_options(cpp_fdtd_3d_v0 PRIVATE -O3 -march=native)
# endif()


cmake_minimum_required(VERSION 3.18)
project(cuda_learn LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CXX_STANDARD 14)

add_executable(fdtd_baseline_cu ./src/cuda_fdtd/fdtd_baseline_v1.cu)
target_link_libraries(fdtd_baseline_cu PRIVATE CUDA::cudart)
set_target_properties(fdtd_baseline_cu PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/fdtd_cuda")

add_executable(fdtd_baseline_cu_v2 ./src/cuda_fdtd/fdtd_baseline_v2.cu)
target_link_libraries(fdtd_baseline_cu_v2 PRIVATE CUDA::cudart)
set_target_properties(fdtd_baseline_cu_v2 PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/fdtd_cuda")

    add_executable(fdtd_baseline_cu_v3 ./src/cuda_fdtd/fdtd_baseline_v3.cu)
target_link_libraries(fdtd_baseline_cu_v3 PRIVATE CUDA::cudart)
set_target_properties(fdtd_baseline_cu_v3 PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/fdtd_cuda")

        add_executable(fdtd_baseline_cu_v4 ./src/cuda_fdtd/fdtd_baseline_v4.cu)
target_link_libraries(fdtd_baseline_cu_v4 PRIVATE CUDA::cudart)
set_target_properties(fdtd_baseline_cu_v4 PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/fdtd_cuda")