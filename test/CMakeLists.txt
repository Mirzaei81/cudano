cmake_minimum_required(VERSION 3.25)
# Parent project does not export its library target, so this CML implicitly
# depends on being added from it, i.e. the testing is done only from the build
# tree and is not feasible from an install location

# nvcc must use the same 64-bit MSVC compiler as the C++ targets.  Set this
# before project() so CMake passes it to nvcc as `-ccbin <path-to-cl.exe>`.
# A caller may still override it with -DCMAKE_CUDA_HOST_COMPILER=... .
# Pascal (GTX 10xx = 61, GP100 = 60). Without this CMake defaults to 52.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 61)
endif()

option(ENABLE_ASAN "Enable AddressSanitizer" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

project(cuda_gpt_pascalTests LANGUAGES CXX CUDA)
set(Torch_DIR "${CMAKE_CURRENT_SOURCE_DIR}\\..\\libtorch\\share\\cmake\\Torch")

# ---- Dependencies ----
find_package(Torch REQUIRED)
find_package(CUDAToolkit REQUIRED)

# ---- Tests ----

add_executable(
    test_embeding
    source/test_embeding.cpp
)

# ---- Tests Utils ----
add_library(
    cuda_gpt_utils OBJECT
    ../source/utils.cpp
)

target_include_directories(
    cuda_gpt_utils ${warning_guard}
    PUBLIC
    "\$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/../source/include>"
)
target_link_libraries(
    test_embeding
    PRIVATE cuda_gpt_core CUDA::cudart  "${TORCH_LIBRARIES}"
)

# ---- Tests Libraries ----
set(CORE_CUDA_SOURCES
    adamw.cu
    embedings.cu
    softmax.cu
)

add_library(
    cuda_gpt_core STATIC
    ../source/embedings.cu
    ../source/adamw.cu
    ../source/softmax.cu
)

target_include_directories(
    cuda_gpt_core ${warning_guard} 
    PUBLIC
    ${TORCH_INCLUDE_DIRS}
    "\$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/../source/include>"      
)
if(MSVC)
    target_compile_options(test_embeding PRIVATE
        /wd4251
        /wd4267
        /constexpr:depth1000
        /MP
        /RTC1
        /Zi
        /diagnostics:caret
        /FC

    )
    target_compile_options(test_embeding PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4251>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4267>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe=--diag_suppress=1394>
    $<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CUDA>>:-G>
    $<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CUDA>>:-lineinfo>
)
    set_property(TARGET test_embeding PROPERTY
        MSVC_DEBUG_INFORMATION_FORMAT
        "$<$<CONFIG:Debug>:ProgramDatabase>"
    )
    file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
    add_custom_command(TARGET test_embeding POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${TORCH_DLLS}
        "$<TARGET_FILE_DIR:test_embeding>/"
    )
endif()
if(ENABLE_ASAN AND MSVC)
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/fsanitize=address>
    )
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/fsanitize=address>
    )
endif()


target_compile_features(test_embeding PRIVATE cxx_std_20)

add_test(NAME test_embeding COMMAND test_embeding)

# ---- End-of-file commands ----

