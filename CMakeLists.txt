cmake_minimum_required(VERSION 3.18)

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
file(GLOB CPP_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/source/*.cpp")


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


# ---- Declare executable ----
foreach(cu_file ${CUDA_SOURCES})
  get_filename_component(exe_name ${cu_file} NAME_WE) 
  add_executable(${exe_name} ${cu_file})
  target_link_libraries(${exe_name} PRIVATE cuda_gpt_utils)
endforeach()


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
