#pragma once
#include <cstdint>
#include <cublas_v2.h>

namespace nn
{

void softmax_forward(const float* __restrict__,
                     float* __restrict__,
                     uint32_t,
                     uint32_t);
// dx = y * (dy - sum(dy * y)); needs the forward OUTPUT y, not the input
void softmax_backward(const float* __restrict__ d_y,
                      const float* __restrict__ d_dy,
                      float* __restrict__ d_dx,
                      uint32_t rows,
                      uint32_t cols);

// ---------- linear: y = x W^T + b   (x [N,in], W [out,in]) ----------
void linear_forward(cublasHandle_t h,
                    const float* __restrict__ d_x,
                    const float* __restrict__ d_W,
                    const float* __restrict__ d_b,
                    float* __restrict__ d_y,
                    uint32_t N,
                    uint32_t in,
                    uint32_t out);
void linear_backward(cublasHandle_t h,
                     const float* __restrict__ d_x,
                     const float* __restrict__ d_W,
                     const float* __restrict__ d_dy,
                     float* __restrict__ d_dx,
                     float* __restrict__ d_dW,
                     float* __restrict__ d_db,
                     uint32_t N,
                     uint32_t in,
                     uint32_t out);

// ---------- layernorm (over last dim D) ----------
// saves mean[N] and rstd[N] for backward
void layernorm_forward(const float* __restrict__ d_x,
                       const float* __restrict__ d_gamma,
                       const float* __restrict__ d_beta,
                       float* __restrict__ d_y,
                       float* __restrict__ d_mean,
                       float* __restrict__ d_rstd,
                       uint32_t N,
                       uint32_t D);
void layernorm_backward(const float* __restrict__ d_dy,
                        const float* __restrict__ d_x,
                        const float* __restrict__ d_gamma,
                        const float* __restrict__ d_mean,
                        const float* __restrict__ d_rstd,
                        float* __restrict__ d_dx,
                        float* __restrict__ d_dgamma,
                        float* __restrict__ d_dbeta,
                        uint32_t N,
                        uint32_t D);

// ---------- activation ----------
void gelu_forward(const float* __restrict__ d_x, float* d_y, size_t n);
void gelu_backward(const float* __restrict__ d_x, const float* d_dy, float* d_dx, size_t n);

// ---------- residual / elementwise ----------
void add_forward(const float* __restrict__ d_a, const float* d_b, float* d_out, size_t n);
// backward of add needs no kernel: dy flows unchanged to both inputs.
// This helper accumulates: d_dx += d_dy (used when a tensor feeds two branches)
void accumulate(float* __restrict__ d_dx, const float* d_dy, size_t n);

// ---------- positional add: out[b,t,:] = tok[b,t,:] + pos[t,:] ----------
void add_positional_forward(const float* __restrict__ d_tok,
                            const float* __restrict__ d_pos,
                            float* __restrict__ d_out,
                            uint32_t B,
                            uint32_t T,
                            uint32_t D);

// ---------- attention (multi-head, causal) ----------
// qkv [B,T,3D] -> out [B,T,D]; d_att [B,H,T,T] holds post-softmax probs (saved)
void attention_forward(cublasHandle_t h,
                       const float* __restrict__ d_qkv,
                       float* __restrict__ d_att,
                       float* __restrict__ d_out,
                       uint32_t B,
                       uint32_t T,
                       uint32_t H,
                       uint32_t D);
void attention_backward(cublasHandle_t h,
                        const float* __restrict__ d_dout,
                        const float* __restrict__ d_qkv,
                        const float* __restrict__ d_att,
                        float* __restrict__ d_dqkv,
                        float* __restrict__ d_scratch /*[B,H,T,T]*/,
                        uint32_t B,
                        uint32_t T,
                        uint32_t H,
                        uint32_t D);

// ---------- loss ----------
// logits [N,V] -> probs [N,V] (softmax) and per-token loss [N]
void crossentropy_forward(const float* __restrict__ d_logits,
                          const int32_t* d_targets,
                          float* __restrict__ d_probs,
                          float* __restrict__ d_losses,
                          uint32_t N,
                          uint32_t V);
// fused softmax+CE backward: dlogits = (probs - onehot) / N
void crossentropy_backward(const float* __restrict__ d_probs,
                           const int32_t* d_targets,
                           float* __restrict__ d_dlogits,
                           uint32_t N,
                           uint32_t V);
float mean_loss(const float* __restrict__ d_losses,
                uint32_t N);  // reduce + copy to host for logging

// ---------- utilities ----------
__global__ void matmul(float*, float*, float*, int a_rows, int shared_ax,int b_cols,int tile_size);
__global__ void add(float*,float*,float*,int,int);
__global__ void dot(float*,float*,float*);
__global__ void reduce(float*,float*);
void zero(float* __restrict__ d_p, size_t n);
void normal_init(float* __restrict__ d_p,
                 size_t n,
                 float stddev,
                 uint64_t seed);  // for weight init
void fill(float* __restrict__ d_p, size_t n, float value);  // gamma = 1, etc.
void clip_grad_norm(float* __restrict__ d_grad,
                    size_t n,
                    float max_norm);  // optional but useful

}  // namespace nn
