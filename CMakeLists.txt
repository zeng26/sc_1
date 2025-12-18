# 1. 规定最低版本（必须写，防止兼容性问题）
cmake_minimum_required(VERSION 3.22)

# 2. 定义项目名称和语言
project(heat_dif VERSION 1.0 LANGUAGES CXX)

# 3. 指定 C++ 标准（大厂通常要求 C++11/14/17/20）
# set(CMAKE_CXX_STANDARD 17)
# set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

add_library(baselinelb SHARED ./src/baseline.cpp)
add_library(baselinelb1 STATIC ./src/baseline.cpp)

add_executable(v1_baseline ./src/baseline.cpp)
add_executable(v2_memory ./src/new_baseline.cpp)
add_executable(v3_thread_baseline ./src/thread_baseline.cpp)
add_executable(thread_pool_baseline ./src/thread_pool_baseline.cpp)
add_executable(numa_thread_pool ./src/numa_thread_pool.cpp)
find_package(OpenMP REQUIRED)
add_executable(openmp_final ./src/openmp1.cpp)
add_executable(openmp_baseline ./src/openmp_baseline.cpp)
if(OpenMP_CXX_FOUND)
    target_link_libraries(openmp_baseline PRIVATE OpenMP::OpenMP_CXX)
endif()
if(OpenMP_CXX_FOUND)
    target_link_libraries(openmp_final PRIVATE OpenMP::OpenMP_CXX)
endif()
if(MSVC)
    # Windows Visual Studio 选项
    target_compile_options(openmp_final PRIVATE /O2 /arch:AVX2)
else()
    # Linux (GCC/Clang) 选项
    target_compile_options(openmp_final PRIVATE -O3 -march=native)
endif()