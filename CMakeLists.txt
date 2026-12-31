cmake_minimum_required(VERSION 3.20)
if(POLICY CMP0141)
    cmake_policy(SET CMP0141 NEW)
    set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "Embedded")
endif()
project(firefly LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(FIREFLY_ENABLE_CUDA "Enable native CUDA kernels and device probing" OFF)
option(FIREFLY_BUILD_PYTHON "Build pybind11 _firefly_core Python extension" ON)
option(FIREFLY_BUILD_TESTS "Build C++ unit tests" ON)

set(FIREFLY_CORE_SOURCES
    cpp/src/topology.cpp
    cpp/src/profiler.cpp
    cpp/src/collectives.cpp
    cpp/src/collectives_ops.cpp
    cpp/src/schedule.cpp
    cpp/src/memory_model.cpp
    cpp/src/pipeline.cpp
    cpp/src/moe.cpp
    cpp/src/kernel_lab.cpp
)

if(FIREFLY_ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    list(APPEND FIREFLY_CORE_SOURCES cpp/src/cuda_kernels.cu cpp/src/kernel_lab_cuda.cu)
else()
    list(APPEND FIREFLY_CORE_SOURCES cpp/src/cuda_backend_stub.cpp)
endif()

add_library(firefly_core STATIC ${FIREFLY_CORE_SOURCES})
set_target_properties(firefly_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(firefly_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include
)

if(FIREFLY_ENABLE_CUDA)
    target_compile_definitions(firefly_core PUBLIC FIREFLY_HAS_CUDA=1)
endif()

if(MSVC)
    target_compile_options(firefly_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc>)
else()
    target_compile_options(firefly_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
    find_package(Threads REQUIRED)
    target_link_libraries(firefly_core PUBLIC Threads::Threads)
endif()

if(FIREFLY_BUILD_PYTHON)
    find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
    if(NOT pybind11_DIR)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
            OUTPUT_VARIABLE FIREFLY_PYBIND11_CMAKE_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE FIREFLY_PYBIND11_RES
        )
        if(FIREFLY_PYBIND11_RES EQUAL 0 AND EXISTS "${FIREFLY_PYBIND11_CMAKE_DIR}")
            list(APPEND CMAKE_PREFIX_PATH "${FIREFLY_PYBIND11_CMAKE_DIR}")
        endif()
    endif()
    find_package(pybind11 CONFIG REQUIRED)

    pybind11_add_module(_firefly_core NO_EXTRAS cpp/src/bindings.cpp cpp/src/bindings_kernels.cpp)
    target_link_libraries(_firefly_core PRIVATE firefly_core)
    set_target_properties(_firefly_core PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/firefly"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/firefly"
    )
    foreach(OUTPUTCONFIG IN ITEMS Debug Release RelWithDebInfo MinSizeRel)
        string(TOUPPER "${OUTPUTCONFIG}" OUTPUTCONFIG_UPPER)
        set_target_properties(_firefly_core PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY_${OUTPUTCONFIG_UPPER} "${CMAKE_CURRENT_SOURCE_DIR}/python/firefly"
            RUNTIME_OUTPUT_DIRECTORY_${OUTPUTCONFIG_UPPER} "${CMAKE_CURRENT_SOURCE_DIR}/python/firefly"
        )
    endforeach()
endif()

if(FIREFLY_BUILD_TESTS)
    include(CTest)
    enable_testing()
    foreach(FIREFLY_TEST IN ITEMS test_firefly_core test_collectives test_collectives_ops test_pipeline test_moe test_schedule test_kernel_lab)
        add_executable(${FIREFLY_TEST} cpp/tests/${FIREFLY_TEST}.cpp)
        target_link_libraries(${FIREFLY_TEST} PRIVATE firefly_core)
        # Keep assert() active in Release builds so the suites actually check results.
        if(MSVC)
            target_compile_options(${FIREFLY_TEST} PRIVATE /UNDEBUG)
        else()
            target_compile_options(${FIREFLY_TEST} PRIVATE -UNDEBUG)
        endif()
        add_test(NAME ${FIREFLY_TEST} COMMAND ${FIREFLY_TEST})
    endforeach()
endif()
