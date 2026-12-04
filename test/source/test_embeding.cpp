#include <torch/torch.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <embedding.cuh>

#include <c10/util/TypeIndex.h>

auto main() -> int
{
  // ---- 1. Define the embedding layer ----
  const uint32_t vocab_size = 10;
  const uint32_t embedding_dim = 4;
  const int num_tokens = 6;
  torch::Tensor weights = torch::rand({vocab_size,embedding_dim});
  torch::nn::Embedding torch_emb = torch::nn::Embedding::from_pretrained(weights);

  std::cout << weights.device();
  std::cout << weights.sizes();
  std::cout << weights.dtype() << "\n";
  auto * w_datap = weights.data_ptr<float>();
  Embedding smol_embedding(vocab_size, embedding_dim, w_datap);

  // ---- 2. Create input indices ----
  int32_t input_data[num_tokens] = {1, 2, 3, 4, 5, 6};
  float* test_host_out = nullptr;
  // ---- 3. Forward pass ----
  smol_embedding.forward_host(input_data, test_host_out,num_tokens);
  auto expected = torch_emb->forward(torch::from_blob(input_data,{1,num_tokens}));

  // ---- 4. Compare against a direct lookup in the host table ----
  bool matched = true;
  for (int n = 0; n < num_tokens; ++n) {
    int32_t id = input_data[n];
    for (uint32_t d = 0; d < embedding_dim; ++d) {
      float ref = test_host_out[static_cast<size_t>(id) * embedding_dim + d];
      float got = expected[static_cast<size_t>(n) * embedding_dim + d].item().toFloat();
      std::printf("reference %.3f: actual value: %.3f\n",ref,got);
      if (std::fabs(got - ref) > 1e-6f) {
        std::printf("Mismatch at token %d dim %u: got %.6f, expected %.6f\n", n, d, got, ref);
        matched = false;
      }
    }
  }

  if (matched) {
    std::printf("Embedding forward matches the reference lookup\n");
    return 0;
  }
  return 1;

}
