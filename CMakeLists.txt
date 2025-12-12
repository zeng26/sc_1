# 1. 规定最低版本（必须写，防止兼容性问题）
cmake_minimum_required(VERSION 3.22)

# 2. 定义项目名称和语言
project(heat_dif VERSION 1.0 LANGUAGES CXX)

# 3. 指定 C++ 标准（大厂通常要求 C++11/14/17/20）
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(baselinelb SHARED ./src/baseline.cpp)
add_library(baselinelb1 STATIC ./src/baseline.cpp)

add_executable(baseline ./src/baseline.cpp)
add_executable(new_baseline ./src/new_baseline.cpp)
add_executable(thread_baseline ./src/thread_baseline.cpp)
add_executable(thread_pool_baseline ./src/thread_pool_baseline.cpp)