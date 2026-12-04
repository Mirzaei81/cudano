#pragma once
#include <cstdint>
#include "embedding.cuh"

namespace optim
{
class AdamW
{
  float* d_m = nullptr;
  float* d_v = nullptr;
  size_t n;
  uint32_t t = 0;
  float lr, beta1, beta2, eps, weight_decay;

  float* d_param;
  float* d_grad;

public:
  AdamW(Embedding& emb,
        float lr,
        float beta1,
        float beta2,
        float eps,
        float weight_decay);
  ~AdamW();
  AdamW(const AdamW&) = delete;
  AdamW& operator=(const AdamW&) = delete;

  void step();
};
}  // namespace optim
