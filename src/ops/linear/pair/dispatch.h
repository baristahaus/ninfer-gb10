#pragma once
#include "core/weight.h"
#include "ops/linear/common/shape_table.h"
#include "core/tensor.h"
#include <cuda_runtime.h>

namespace ninfer::ops::detail {

using LinearPairLaunch   = void (*)(const Tensor&, const Weight&, const Weight&, Tensor&, Tensor&,
                                    cudaStream_t);
using LinearPairSelector = LinearPairLaunch (*)(int);
[[nodiscard]] std::span<const LinearShapeRow<LinearPairSelector>> q8_pair_shape_rows();
LinearPairLaunch select_linear_pair(int k, int tokens);
void validate_pair_weights(const Weight& first, const Weight& second, int max_tokens);
} // namespace ninfer::ops::detail
