#pragma once
#define RAND_RANGE 1<<5
#include "stdio.h"

#define IDX2F(i,j,ld) ((((j)-1)*(ld))+((i)-1))
#define CEIL_DIV(M,TILE_SIZE) dim3((M + TILE_SIZE-1)/TILE_SIZE,(M + TILE_SIZE-1)/TILE_SIZE,1)
#define CUDA_CHECK(...)                                     \
    do                                                     \
    {                                                      \
        cudaError_t result = (__VA_ARGS__);                   \
        if (result != cudaSuccess)                         \
        {                                                  \
            fprintf(stderr,                                \
                    "CUDA Runtime Error: %s:%i:%d = %s\n", \
                    __FILE__,                              \
                    __LINE__,                              \
                    result,                                \
                    cudaGetErrorString(result));           \
        }                                                  \
    } while (0)
    #define PROFILE_KERNEL(...)                                              \
    do {                                                                 \
        cudaEvent_t _prof_start, _prof_stop;                             \
        CUDA_CHECK(cudaEventCreate(&_prof_start));                       \
        CUDA_CHECK(cudaEventCreate(&_prof_stop));                        \
        CUDA_CHECK(cudaEventRecord(_prof_start));                        \
        __VA_ARGS__;                                                     \
        CUDA_CHECK(cudaGetLastError());                                  \
        CUDA_CHECK(cudaEventRecord(_prof_stop));                         \
        CUDA_CHECK(cudaEventSynchronize(_prof_stop));                    \
        float _prof_ms = 0.0f;                                           \
        CUDA_CHECK(cudaEventElapsedTime(&_prof_ms, _prof_start, _prof_stop)); \
        printf("Kernel execution time: %f ms\n", _prof_ms);              \
        CUDA_CHECK(cudaEventDestroy(_prof_start));                       \
        CUDA_CHECK(cudaEventDestroy(_prof_stop));                        \
    } while (0)

class Utils{
    public:
    static void initArray(float* arr,int length);
    static void printArray(float* arr,int rows,int cols);
    static void printArray(float* arr,int length);

};