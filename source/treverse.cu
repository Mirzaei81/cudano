#include <cuda/std/cmath>
#include <stdio.h>
#include "utils.h"

__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    int i = blockDim.x*blockIdx.x+threadIdx.x;
    int j = blockDim.y*blockIdx.y+threadIdx.y;
    if (i<rows && j<cols){
        printf("input: %d,%d = %.1f  ",i,j,input[i*cols+j]);
        output[j*rows+i]  =input[i*cols+j];
        printf("output: %d,%d = %.1f\n",j,i,output[j*rows+i]);
    }
}

void initArray(float* arr,int length){
    for(int i=0;i<length;i++){
        arr[i] = (float)(rand() % (RAND_RANGE + 1));
    }

}
int main(){
    int rows =2;
    int cols =3;
    float *input = nullptr;
    float *output = nullptr;


    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((cols + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (rows + threadsPerBlock.y - 1) / threadsPerBlock.y);
    cudaMallocManaged(&input,rows*cols*sizeof(float));
    cudaMallocManaged(&output,rows*cols*sizeof(float));
    initArray(input,cols*rows);
    matrix_transpose_kernel<<<blocksPerGrid,threadsPerBlock>>>(input,output,rows,cols);
    cudaDeviceSynchronize();
    for(int i=0;i<rows*cols;i++){
        if(i%cols==0){
            printf("\n");
        }
        printf("input[%d][%d]=%.3f output[%d][%d]=%.3f\t",i/rows,i%cols,input[i],i%rows,i/cols,output[i]);
    }
    cudaFree(input);
    cudaFree(output);
    return 0;

}