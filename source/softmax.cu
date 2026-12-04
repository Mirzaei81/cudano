#include <assert.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include "utils.h"
#include "nn.cuh"

/*
Warp-wide sum. The reduced value is valid in lane 0.
*/
__device__ __forceinline__ float warpReduceSum(float val)
{
  for (int offset = warpSize / 2; offset > 0; offset /= 2) {
    val += __shfl_down_sync(0xffffffff, val, offset);
  }
  return val;
}

/*
Warp-wide max. The reduced value is valid in lane 0.
*/
__device__ __forceinline__ float warpReduceMax(float val)
{
  for (int offset = warpSize / 2; offset > 0; offset /= 2) {
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
  }
  return val;
}

/*
Block-wide reductions. `shared` must hold at least one slot per warp (32 is
enough for the block sizes used here). The result is returned by every thread.
*/
__device__ __forceinline__ float blockReduceSum(float val, float* shared)
{
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int num_warps = (blockDim.x + 31) >> 5;

  val = warpReduceSum(val);
  if (lane == 0) {
    shared[warp] = val;
  }
  __syncthreads();

  val = (lane < num_warps) ? shared[lane] : 0.0f;
  if (warp == 0) {
    val = warpReduceSum(val);
  }
  return val;
}

__device__ __forceinline__ float blockReduceMax(float val, float* shared)
{
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int num_warps = (blockDim.x + 31) >> 5;

  val = warpReduceMax(val);
  if (lane == 0) {
    shared[warp] = val;
  }
  __syncthreads();

  val = (lane < num_warps) ? shared[lane] : -FLT_MAX;
  if (warp == 0) {
    val = warpReduceMax(val);
  }
  return val;
}

/*
One block processes one row, removing the max for numerical stability and
normalizing by the sum of the exponentials.
*/
__global__ void softmax_forward_kernel(const float* __restrict__ xd,
                                       float* __restrict__ resd,
                                       int M,
                                       int N)
{
  __shared__ float shared[32];

  int row = blockIdx.x;
  if (row >= M) {
    return;
  }

  const float* x_row = xd + static_cast<size_t>(row) * N;
  float* res_row = resd + static_cast<size_t>(row) * N;

  float local_max = -FLT_MAX;
  for (int i = threadIdx.x; i < N; i += blockDim.x) {
    local_max = fmaxf(local_max, x_row[i]);
  }
  float row_max = blockReduceMax(local_max, shared);

  float local_sum = 0.0f;
  for (int i = threadIdx.x; i < N; i += blockDim.x) {
    local_sum += expf(x_row[i] - row_max);
  }
  float row_sum = blockReduceSum(local_sum, shared);

  float inv_sum = 1.0f / row_sum;
  for (int i = threadIdx.x; i < N; i += blockDim.x) {
    res_row[i] = expf(x_row[i] - row_max) * inv_sum;
  }
}

void nn::softmax_forward(const float* __restrict__ matd,
                         float* __restrict__ resd,
                         uint32_t M,
                         uint32_t N)
{
  if (M == 0 || N == 0) {
    return;
  }

  int threads = 256;
  softmax_forward_kernel<<<M, threads>>>(
      matd, resd, static_cast<int>(M), static_cast<int>(N));
  CUDA_CHECK(cudaGetLastError());
}

/*
dx = y * (dy - sum(dy * y)); `d_y` is the softmax output, not the input.
*/
__global__ void softmax_backward_kernel(const float* __restrict__ d_y,
                                        const float* __restrict__ d_dy,
                                        float* __restrict__ resd,
                                        int M,
                                        int N)
{
  __shared__ float shared[32];

  int row = blockIdx.x;
  if (row >= M) {
    return;
  }

  const float* y_row = d_y + static_cast<size_t>(row) * N;
  const float* dy_row = d_dy + static_cast<size_t>(row) * N;
  float* dx_row = resd + static_cast<size_t>(row) * N;

  float local = 0.0f;
  for (int i = threadIdx.x; i < N; i += blockDim.x) {
    local += y_row[i] * dy_row[i];
  }
  float dot = blockReduceSum(local, shared);

  for (int i = threadIdx.x; i < N; i += blockDim.x) {
    dx_row[i] = y_row[i] * (dy_row[i] - dot);
  }
}

void nn::softmax_backward(const float* __restrict__ d_y,
                          const float* __restrict__ d_dy,
                          float* __restrict__ resd,
                          uint32_t M,
                          uint32_t N)
{
  if (M == 0 || N == 0) {
    return;
  }

  int threads = 256;
  softmax_backward_kernel<<<M, threads>>>(
      d_y, d_dy, resd, static_cast<int>(M), static_cast<int>(N));
  CUDA_CHECK(cudaGetLastError());
}
