cmake_minimum_required(VERSION 3.10)
project(BareMetalMind CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCL REQUIRED)

add_library(perceptron
    src/perceptron.cpp
    src/dataset.cpp
    src/gpu_perceptron.cpp
    src/gpu_batch_layer.cpp
    src/benchmark.cpp
    src/ocl/ocl.cpp
    src/ocl/context.cpp
    src/ocl/buffer.cpp
    src/ocl/kernel.cpp)
target_include_directories(perceptron PUBLIC src)
target_link_libraries(perceptron PUBLIC OpenCL::OpenCL)
target_compile_definitions(perceptron PRIVATE
    P1_KERNEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/kernels")

if(MSVC)
    target_compile_options(perceptron PRIVATE /W4)
else()
    target_compile_options(perceptron PRIVATE -Wall -Wextra -Wpedantic)
endif()

configure_file(kernels/forward.cl kernels/forward.cl COPYONLY)
configure_file(kernels/batch_forward.cl kernels/batch_forward.cl COPYONLY)

add_executable(perceptron_demo examples/perceptron_demo.cpp)
target_link_libraries(perceptron_demo PRIVATE perceptron)

add_executable(perceptron_tests tests/perceptron_tests.cpp)
target_link_libraries(perceptron_tests PRIVATE perceptron)

enable_testing()
if(NOT MSVC)
    target_compile_options(perceptron_tests PRIVATE -UNDEBUG)
endif()

add_test(NAME perceptron_tests COMMAND perceptron_tests)
