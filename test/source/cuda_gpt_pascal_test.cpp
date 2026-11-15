#include "lib.hpp"

auto main() -> int
{
  auto const lib = library {};

  return lib.name == "cuda_gpt_pascal" ? 0 : 1;
}
