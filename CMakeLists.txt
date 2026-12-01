cmake_minimum_required(VERSION 3.20)

project(HeterogeneousPoissonFVM
    VERSION 1.0.0
    DESCRIPTION "Scalable Heterogeneous CPU+GPU Finite Volume Poisson Solver for Unstructured Grids"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(POISSON_CUDA_MODE "AUTO" CACHE STRING "CUDA backend selection: AUTO, ON, or OFF")
set_property(CACHE POISSON_CUDA_MODE PROPERTY STRINGS AUTO ON OFF)

option(POISSON_BUILD_TESTS "Build unit and verification test executable" ON)
option(POISSON_ENABLE_OPENMP "Enable OpenMP acceleration for CPU subdomain" ON)

# Detect CUDA compiler cleanly without failing when nvcc is absent in AUTO mode
set(POISSON_USE_CUDA OFF)
if(POISSON_CUDA_MODE STREQUAL "ON")
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(POISSON_USE_CUDA ON)
elseif(POISSON_CUDA_MODE STREQUAL "AUTO")
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit QUIET)
        if(CUDAToolkit_FOUND)
            set(POISSON_USE_CUDA ON)
        else()
            message(STATUS "[HeteroPoisson] CUDA compiler found, but CUDAToolkit package missing; using CPU/OpenMP fallback backend.")
        endif()
    else()
        message(STATUS "[HeteroPoisson] nvcc not found; building with CPU/OpenMP heterogeneous fallback backend (CUDA sources retained for nvcc builds).")
    endif()
endif()

if(POISSON_USE_CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89)
    endif()
    message(STATUS "[HeteroPoisson] CUDA backend ENABLED (architectures: ${CMAKE_CUDA_ARCHITECTURES})")
else()
    message(STATUS "[HeteroPoisson] CUDA backend DISABLED (CPU/OpenMP subdomain emulation active)")
endif()

if(POISSON_ENABLE_OPENMP)
    find_package(OpenMP)
endif()

set(CORE_SOURCES
    src/mesh.cpp
    src/mesh_generator.cpp
    src/partitioner.cpp
    src/fvm_discretizer.cpp
    src/csr_matrix.cpp
    src/hetero_solver.cpp
)

if(POISSON_USE_CUDA)
    list(APPEND CORE_SOURCES src/gpu/gpu_backend.cu)
else()
    list(APPEND CORE_SOURCES src/cpu/gpu_backend_cpu_fallback.cpp)
endif()

add_library(hetero_poisson STATIC ${CORE_SOURCES})
target_include_directories(hetero_poisson
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(POISSON_USE_CUDA)
    target_compile_definitions(hetero_poisson PUBLIC POISSON_HAS_CUDA=1)
    target_link_libraries(hetero_poisson PUBLIC CUDA::cudart)
    set_target_properties(hetero_poisson PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
else()
    target_compile_definitions(hetero_poisson PUBLIC POISSON_HAS_CUDA=0)
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(hetero_poisson PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(hetero_poisson PUBLIC POISSON_HAS_OPENMP=1)
else()
    target_compile_definitions(hetero_poisson PUBLIC POISSON_HAS_OPENMP=0)
endif()

if(MSVC)
    target_compile_options(hetero_poisson PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /O2>)
else()
    target_compile_options(hetero_poisson PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -O3>)
endif()

add_executable(poisson_solver src/main.cpp)
target_link_libraries(poisson_solver PRIVATE hetero_poisson)

if(POISSON_BUILD_TESTS)
    enable_testing()
    add_executable(poisson_tests tests/test_solver.cpp)
    target_link_libraries(poisson_tests PRIVATE hetero_poisson)
    add_test(NAME HeteroPoissonUnitTests COMMAND poisson_tests)
endif()
