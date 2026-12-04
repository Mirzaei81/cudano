cmake_minimum_required(VERSION 3.18)

option(BUILD_LIB   "Build the main library" OFF)
option(BUILD_TESTS "Build tests" ON)


# nvcc must use the same 64-bit MSVC compiler as the C++ targets.  Set this
# before project() so CMake passes it to nvcc as `-ccbin <path-to-cl.exe>`.
# A caller may still override it with -DCMAKE_CUDA_HOST_COMPILER=... .
if(WIN32)
  set(VS2019_X64_CL
      "C:/Program Files (x86)/Microsoft Visual Studio/2019/Community/VC/Tools/MSVC/14.29.30133/bin/Hostx64/x64/cl.exe")

  if(NOT EXISTS "${VS2019_X64_CL}")
    message(FATAL_ERROR "VS 2019 x64 cl.exe not found at: ${VS2019_X64_CL}")
  endif()

  if(NOT DEFINED CMAKE_CXX_COMPILER)
    set(CMAKE_CXX_COMPILER "${VS2019_X64_CL}" CACHE FILEPATH "MSVC x64 C++ compiler")
  endif()
  if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER)
    set(CMAKE_CUDA_HOST_COMPILER "${VS2019_X64_CL}" CACHE FILEPATH "MSVC x64 host compiler used by nvcc")
  endif()
endif()
# Pascal (GTX 10xx = 61, GP100 = 60). Without this CMake defaults to 52.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 61)
endif()


# On Windows, use the nvcc selected by the PATH of the shell that launches
# CMake.  This makes CUDA toolkit selection work naturally with a developer
# command prompt or a session-specific PATH update.
if(WIN32 AND NOT DEFINED CMAKE_CUDA_COMPILER)
  execute_process(
    COMMAND where.exe nvcc
    RESULT_VARIABLE CUDA_WHERE_RESULT
    OUTPUT_VARIABLE CUDA_WHERE_OUTPUT
    ERROR_QUIET
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )

  if(NOT CUDA_WHERE_RESULT EQUAL 0 OR CUDA_WHERE_OUTPUT STREQUAL "")
    message(FATAL_ERROR
      "CUDA compiler not found in this session's PATH. Add the CUDA Toolkit bin "
      "directory (the directory containing nvcc.exe) to PATH, then configure again; "
      "or pass -DCMAKE_CUDA_COMPILER=<full path to nvcc.exe>.")
  endif()

  # `where` may return more than one match; use the first one, which is the
  # compiler Windows would run for this session.
  string(REPLACE "\r\n" "\n" CUDA_WHERE_OUTPUT "${CUDA_WHERE_OUTPUT}")
  string(REGEX MATCH "^[^\n]+" CUDA_COMPILER_FROM_PATH "${CUDA_WHERE_OUTPUT}")
  file(TO_CMAKE_PATH "${CUDA_COMPILER_FROM_PATH}" CUDA_COMPILER_FROM_PATH)
  set(CMAKE_CUDA_COMPILER "${CUDA_COMPILER_FROM_PATH}" CACHE FILEPATH
      "CUDA compiler selected from the current session PATH")
endif()

include(cmake/prelude.cmake)



project(
    cuda_gpt_pascal
    VERSION 0.1.0
    DESCRIPTION "Short description"
    HOMEPAGE_URL "https://example.com/"
    LANGUAGES CXX CUDA
)
file(GLOB CUDA_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/source/*.cu")
file(GLOB CUDA_TEST_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/test/*.cu")


include(cmake/project-is-top-level.cmake)
include(cmake/variables.cmake)
# ---- Declare library ----

add_library(
    cuda_gpt_utils OBJECT
    source/utils.cpp
)

target_include_directories(
    cuda_gpt_utils ${warning_guard}
    PUBLIC
    "\$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/source>"
)

target_compile_features(cuda_gpt_utils PUBLIC cxx_std_17)

# Modules that provide kernels/classes but have no `main()` live in a library
# so they can be shared by the demos and the tests.
set(CORE_CUDA_SOURCES
    adamw.cu
    embedings.cu
    softmax.cu
)

add_library(
    cuda_gpt_core STATIC
    source/embedings.cu
    source/adamw.cu
    source/softmax.cu
)

target_include_directories(
    cuda_gpt_core ${warning_guard}
    PUBLIC
    "\$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/source>"
)

target_link_libraries(cuda_gpt_core PUBLIC cuda_gpt_utils)
target_compile_features(cuda_gpt_core PUBLIC cxx_std_17)


# ---- Declare executables ----
# Every .cu file that defines `main()` becomes its own demo executable. Sources
# that are part of the core library are skipped.
if(BUILD_LIB)
  foreach(cu_file ${CUDA_SOURCES})
    get_filename_component(cu_name ${cu_file} NAME)
    if(cu_name IN_LIST CORE_CUDA_SOURCES)
      continue()
    endif()
    get_filename_component(exe_name ${cu_file} NAME_WE)
    add_executable(${exe_name} ${cu_file})
    target_link_libraries(${exe_name} PRIVATE cuda_gpt_utils)
  endforeach()
endif()
if(BUILD_TESTS)
  foreach(cu_file ${CUDA_SOURCES})
    get_filename_component(cu_name ${cu_file} NAME)
    if(cu_name IN_LIST CORE_CUDA_SOURCES)
      continue()
    endif()
    get_filename_component(exe_name ${cu_file} NAME_WE)
    add_executable(${exe_name} ${cu_file})
    target_link_libraries(${exe_name} PRIVATE cuda_gpt_utils)
  endforeach()
endif()


# ---- Developer mode ----
if(NOT cuda_gpt_pascal_DEVELOPER_MODE)
  return()
elseif(NOT PROJECT_IS_TOP_LEVEL)
  message(
      AUTHOR_WARNING
      "Developer mode is intended for developers of cuda_gpt_pascal"
  )
endif()

include(cmake/dev-mode.cmake)
