# Parent project does not export its library target, so this CML implicitly
# depends on being added from it, i.e. the testing is done only from the build
# tree and is not feasible from an install location

project(cuda_gpt_pascalTests LANGUAGES CXX)

# ---- Tests ----

add_executable(cuda_gpt_pascal_test source/cuda_gpt_pascal_test.cpp)
target_link_libraries(cuda_gpt_pascal_test PRIVATE cuda_gpt_pascal_lib)
target_compile_features(cuda_gpt_pascal_test PRIVATE cxx_std_17)

add_test(NAME cuda_gpt_pascal_test COMMAND cuda_gpt_pascal_test)

# ---- End-of-file commands ----

add_folders(Test)
