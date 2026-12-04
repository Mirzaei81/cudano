#pragma once
#include <cstdint>
/// @brief
class Embedding
{
private:
  uint32_t vocab_size;
  uint32_t embed_dim;

  float* d_table = nullptr;  // [V, D]
  float* d_grad_table = nullptr;  // [V, D]

  const int32_t* d_saved_ids = nullptr;
  uint32_t saved_N = 0;

public:
    Embedding(uint32_t V, uint32_t D,float* init);
    Embedding(uint32_t V, uint32_t D);
    ~Embedding();
    Embedding(const Embedding&) = delete;
    Embedding& operator=(const Embedding&) = delete;

    void forward_device(const int32_t* d_ids, uint32_t N, float* d_out);
    void forward_host(const int32_t* ids, float* d_out, size_t ids_size);
     void backward(const float* d_grad_out);
    void zero_grad();

    float*   weight()      { return d_table; }
    float*   grad()        { return d_grad_table; }
    size_t   numel() const { return (size_t)vocab_size * embed_dim; }

};
