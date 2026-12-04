#include "utils.h"
#include <stdio.h>
#include <chrono>
using namespace std::chrono;
__global__ void matmul(float* A, float* B, float* C, int rows, int cols,int ax_share) {
    int row =blockIdx.y*blockDim.y+threadIdx.y;
    int col =blockIdx.x*blockDim.x+threadIdx.x;
    if (row<rows&& col<cols){
      float pvalue = 0;  // cheapest way to  cache  into register
      for (int k = 0; k < ax_share; ++k) {
        pvalue += A[row * ax_share + k] * B[k * cols + col];
      }
      C[row * cols + col] = pvalue;
    }
}

void matmul_host(
    float* A, float* B, float* C, int row_a, int col_a, int col_b)
{
  for (int i = 0; i < row_a; i++) {
    for (int j = 0; j < col_b; j++) {
      for (int k = 0; k < col_a; k++) {
        C[i*col_b+j] += A[i*col_a+k] * B[k*col_b+j];
      }
    }
  }
}
int main(int argc,char** argv){
    int vectorLength = 1024;
    if(argc>1){
      vectorLength = atoi(argv[1]);

    }
    float *Device_A = nullptr;
    float *Device_B = nullptr;
    float *Device_C = nullptr;
    float *Host_A = nullptr;
    float *Host_B = nullptr;
    float *Host_C = nullptr;
    cudaMallocManaged(&Device_A,vectorLength*sizeof(float));
    cudaMallocManaged(&Device_B,vectorLength*sizeof(float));
    cudaMallocManaged(&Device_C,vectorLength*sizeof(float));
    cudaMemset(Device_C,0,vectorLength*sizeof(float));
    Host_A =reinterpret_cast<float*>(malloc(vectorLength*sizeof(float)));
    Host_B = reinterpret_cast<float*>(malloc(vectorLength * sizeof(float)));
    Host_C = reinterpret_cast<float*>(malloc(vectorLength * sizeof(float)));
    Utils::initArray(Device_A,vectorLength);
    Utils::initArray(Device_B,vectorLength);
    cudaMemcpy(Host_A,
               Device_A,
               sizeof(float) * vectorLength,
               cudaMemcpyKind::cudaMemcpyDefault);
    CUDA_CHECK(cudaGetLastError());
    cudaMemcpy(Host_B,
               Device_B,
               sizeof(float) * vectorLength,
               cudaMemcpyKind::cudaMemcpyDefault);
    cudaMemcpy(Host_C,
               Device_C,
               sizeof(float) * vectorLength,
               cudaMemcpyKind::cudaMemcpyDefault);
            
    CUDA_CHECK(cudaGetLastError());
    int threads= 16;
    int rows = sqrt(vectorLength);
    int cols = rows;
    // Utils::printArray(Host_A,rows,cols);
    // Utils::printArray(Host_B,cols,rows);
    auto start =steady_clock::now();
    matmul_host(Host_A,Host_B,Host_C,rows,cols,rows);
    printf("host time %.3f\n",duration<double, std::milli>(steady_clock::now()-start).count());




    // Utils::printArray(Host_C,rows,rows);
    dim3 grids((cols - 1+ threads)/threads, (rows - 1 + threads)/threads,1);
    dim3 blocks(threads,threads,1);
    PROFILE_KERNEL(matmul<<<grids,blocks>>>(Device_A,Device_B,Device_C,rows,cols,cols));
    cudaDeviceSynchronize();
    CUDA_CHECK(cudaGetLastError());
    bool matched = true;
    // Utils::printArray(Device_C,rows,rows);
    for(int i =0;i<vectorLength;i++){
        if(Device_C[i]!=Host_C[i]){
          printf(
              "Explicit Memory: CPU and GPU answers didn't match device : "
              "%.0f, host: %.0f at [%d][%d]\n",
              Device_C[i],
              Host_C[i],
              i / rows,
              i % rows);
          matched = false;
          break;
        }
    }
    if(matched){
      printf("Explicit Memory: CPU and GPU answers match output \n");
    }
    return 0 ;
}
