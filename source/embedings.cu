#include <stdio.h>
#include "embedding.cuh"
#include "utils.h"
#include <vector>

Embedding::Embedding(uint32_t V, uint32_t D)
{
  this->vocab_size = V;
  this->embed_dim = D;
  CUDA_CHECK(cudaMalloc(&d_table, sizeof(float) * V * D));
  CUDA_CHECK(cudaMalloc(&d_grad_table, sizeof(float) * V * D));
  CUDA_CHECK(cudaMemset(d_table, 0, sizeof(float) * V * D));
  CUDA_CHECK(cudaMemset(d_grad_table, 0, sizeof(float) * V * D));
}

Embedding::Embedding(uint32_t V, uint32_t D, float* init) : Embedding(V, D)
{
  CUDA_CHECK(cudaMemcpy(
      d_table, init, sizeof(float) * V * D, cudaMemcpyHostToDevice));
}

Embedding::~Embedding()
{
  if (d_table != nullptr) {
    cudaFree(d_table);
  }
  if (d_grad_table != nullptr) {
    cudaFree(d_grad_table);
  }
}

__global__ void embed_forward_kernel(const  uint32_t* d_ids,
                                     const  float* data_table,
                                     float* d_out,
                                     size_t N,
                                     size_t embedding_dim,
                                     size_t vocab_size)
{
  size_t row = blockIdx.x;
  size_t col =threadIdx.x+blockDim.x*blockIdx.y;
  if (row >= N || col >= embedding_dim) {
    return;
  }
  size_t data_row =d_ids[row];
  d_out[row * embedding_dim + col] =
      data_row >= vocab_size ? 0.0f : data_table[data_row * embedding_dim + col];
}

void Embedding::forward_device(const int32_t* d_ids, uint32_t N, float* d_out)
{
}


void Embedding::forward_host(const int32_t* input_vector, float* host_out,size_t N)
{
  uint32_t* d_ids = nullptr;
  float* d_out = nullptr;
  cudaMalloc(&d_ids, N * sizeof(uint32_t));
  cudaMalloc(&d_out, vocab_size*embed_dim * sizeof(float));
  cudaMemcpy(d_ids, input_vector, N * sizeof(int32_t), cudaMemcpyHostToDevice);
  size_t threads = 256;
  dim3 gridSize((unsigned)N,(unsigned)(embed_dim+threads-1)/threads,1);
  embed_forward_kernel<<<gridSize, threads>>>(
      d_ids, d_table, d_out, N, embed_dim, vocab_size);
  CUDA_CHECK(cudaGetLastError());

  cudaMemcpy(host_out,
             d_out,
             N*embed_dim * sizeof(float),
             cudaMemcpyDeviceToHost);
  
  cudaFree(d_ids);
  cudaFree(d_out);

}

__global__ void embed_backward_kernel(const int32_t* d_ids,
                                      uint32_t N,
                                      uint32_t n_embed,
                                      const float* d_grad_out,
                                      float* d_grad_table)
{
}

void Embedding::backward(const float* d_grad_out)
{
}

void Embedding::zero_grad()
{
  CUDA_CHECK(
      cudaMemset(d_grad_table, 0, vocab_size * embed_dim * sizeof(float)));
}
