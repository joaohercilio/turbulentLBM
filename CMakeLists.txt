cmake_minimum_required(VERSION 3.24)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(mTurbulentLBM LANGUAGES C CUDA)

set(CMAKE_CUDA_STANDARD 17)

find_package(HDF5 REQUIRED COMPONENTS C)

add_executable(mTurbulentLBM main.cpp)
set_source_files_properties(main.cpp PROPERTIES LANGUAGE CUDA)

target_include_directories(mTurbulentLBM PRIVATE ${HDF5_INCLUDE_DIRS})
target_compile_definitions(mTurbulentLBM PRIVATE ${HDF5_DEFINITIONS})
target_link_libraries(mTurbulentLBM PRIVATE ${HDF5_C_LIBRARIES})
