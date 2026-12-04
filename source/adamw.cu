#include <cmath>
#include "adamw.cuh"
#include "utils.h"

__global__ void adamw_kernel(float* d_param,
                             const float* d_grad,
                             float* d_m,
                             float* d_v,
                             size_t n,
                             float lr,
                             float beta1,
                             float beta2,
                             float eps,
                             float weight_decay,
                             float bias_correction1,
                             float bias_correction2)
{
}

optim::AdamW::AdamW(Embedding& emb,
                    float lr,
                    float beta1,
                    float beta2,
                    float eps,
                    float weight_decay)
    : n(emb.numel()),
      lr(lr),
      beta1(beta1),
      beta2(beta2),
      eps(eps),
      weight_decay(weight_decay),
      d_param(emb.weight()),
      d_grad(emb.grad())
{
}

optim::AdamW::~AdamW()
{
}

void optim::AdamW::step()
{
  CUDA_CHECK(cudaGetLastError());
}
