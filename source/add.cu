#include <cuda/std/cmath>
#include <stdio.h>
#include "./utils.h"
#include "<nn.cuh>
__global__ void add(float* c,float* b,float* a,int length,int scale){
    int workidx = threadIdx.x+blockIdx.x*blockDim.x;
    if (workidx<length){
        c[workidx] = b[workidx]+ a[workidx];
    }

}


int main(){
    int vectorLength =1024;
    float *A = nullptr;
    float *B = nullptr;
    float *C = nullptr;
    float *comparisonResult = (float *)malloc(vectorLength * sizeof(float));
    cudaMallocManaged(&A,vectorLength*sizeof(float));
    cudaMallocManaged(&B,vectorLength*sizeof(float));
    cudaMallocManaged(&C,vectorLength*sizeof(float));
    Utils::initArray(A,vectorLength);
    Utils::initArray(B,vectorLength);

    int threads= 256;
    int blocks = (vectorLength + threads-1)/threads;
    add<<<blocks, threads>>>(C,B,A,vectorLength,1);
    cudaDeviceSynchronize();
    for(int i=0;i<vectorLength;i++){
        printf("%.3f=%.3f+%.3f\n",C[i],B[i],A[i]);
    }
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
    free(comparisonResult);
    return 0;
}