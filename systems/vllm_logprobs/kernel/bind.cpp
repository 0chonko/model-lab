// Registers one build of csrc/activation_kernels.cu under its own namespace, so old and new kernels can be compared.
#include <torch/csrc/stable/library.h>
#include "ops.h"
STABLE_TORCH_LIBRARY(NS, m) {
  m.def("silu_and_mul(Tensor! out, Tensor input) -> ()");
  m.def("mul_and_silu(Tensor! out, Tensor input) -> ()");
  m.def("gelu_and_mul(Tensor! out, Tensor input) -> ()");
  m.def("gelu_tanh_and_mul(Tensor! out, Tensor input) -> ()");
  m.def("silu_and_mul_with_clamp(Tensor! out, Tensor input, float limit, float alpha=1.0, float beta=0.0) -> ()");
}
STABLE_TORCH_LIBRARY_IMPL(NS, CUDA, m) {
  m.impl("silu_and_mul", TORCH_BOX(&silu_and_mul));
  m.impl("mul_and_silu", TORCH_BOX(&mul_and_silu));
  m.impl("gelu_and_mul", TORCH_BOX(&gelu_and_mul));
  m.impl("gelu_tanh_and_mul", TORCH_BOX(&gelu_tanh_and_mul));
  m.impl("silu_and_mul_with_clamp", TORCH_BOX(&silu_and_mul_clamp));
}
