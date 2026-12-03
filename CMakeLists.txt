cmake_minimum_required(VERSION 3.24)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(mTurbulentLBM LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)

find_package(HighFive REQUIRED)

add_executable(mTurbulentLBM main.cpp)
set_source_files_properties(main.cpp PROPERTIES LANGUAGE CUDA)

target_link_libraries(mTurbulentLBM PRIVATE HighFive)
