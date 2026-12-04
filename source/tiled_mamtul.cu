#include "utils.h"
#include <stdio.h>
#include <chrono>
using namespace std::chrono;
/// @brief 
/// @param A  Input array
/// @param B  Input array
/// @param C Output array
/// @param rows 
/// @param cols 
/// @param tile_size 
/// @return 
/// each wrap is a tile that calculate the matmul for their own given region
/// after threads are sync it acculate all of the shared mem to the output 
__global__ void matmul(float* A, float* B, float* C, int a_rows, int shared_ax,int b_cols,int tile_size) {
    int row =blockIdx.y*blockDim.y+threadIdx.y;
    int col =blockIdx.x*blockDim.x+threadIdx.x;
    int tile_square = tile_size*tile_size;
    extern __shared__ float tile[];
    float sum =0 ;
    for (int p = 0; p < shared_ax/tile_size +((shared_ax%tile_size)>0); ++p) {
      int BY = p * tile_size + threadIdx.y;
      int BX = blockIdx.x * tile_size + threadIdx.x;
      int AX = p * tile_size + threadIdx.x;
      int AY = tile_size * blockIdx.y + threadIdx.y;
      tile[threadIdx.y * tile_size + threadIdx.x] =
          (0 <= AY && AY < a_rows && 0 <= AX && AX < shared_ax) ? A[AY * shared_ax + AX]
                                                           : 0;
      tile[threadIdx.y * tile_size + threadIdx.x + tile_square] =
          (0 <= BY && BY < shared_ax && 0 <= BX && BX < b_cols) ? B[BY * b_cols + BX]
                                                           : 0;
      __syncthreads();
      for (int k = 0; k < tile_size; k++) {
        sum += tile[threadIdx.y * tile_size + k]
            * tile[k * tile_size + threadIdx.x + tile_square];
      }
      __syncthreads();
    }
    if (row < a_rows && col < b_cols) {
      C[row * b_cols + col] = sum;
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
    int rows = sqrt(vectorLength);
    int cols = rows;
    // Utils::printArray(Host_A,rows,cols);
    // Utils::printArray(Host_B,cols,rows);
    auto start =steady_clock::now();
    matmul_host(Host_A,Host_B,Host_C,rows,cols,rows);
    printf("host time %.3f\n",duration<double, std::milli>(steady_clock::now()-start).count());
    int tile_size =16;
    // Utils::printArray(Host_C,rows,rows);
    dim3 grids(cols /tile_size+ ((cols%tile_size)>0), rows /tile_size+((rows%tile_size)>0),1);
    dim3 blocks(tile_size,tile_size,1);
    PROFILE_KERNEL(
        matmul<<<grids, blocks, tile_size * tile_size * sizeof(float) * 2>>>(
            Device_A, Device_B, Device_C, rows, cols, cols, tile_size));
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
