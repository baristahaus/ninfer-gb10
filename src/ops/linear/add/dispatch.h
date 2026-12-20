#pragma once

#include "core/weight.h"
#include "ops/linear/common/shape_table.h"
#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::detail {

using LinearAddLaunch   = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);
using LinearAddSelector = LinearAddLaunch (*)(std::int32_t);
[[nodiscard]] std::span<const LinearShapeRow<LinearAddSelector>> q5_add_shape_rows();
[[nodiscard]] std::span<const LinearShapeRow<LinearAddSelector>> q8_add_shape_rows();

LinearAddLaunch select_bf16_linear_add(std::int32_t rows, std::int32_t k, std::int32_t tokens);
LinearAddLaunch select_q4_linear_add(std::int32_t rows, std::int32_t k, std::int32_t tokens);
LinearAddLaunch select_q5_linear_add(std::int32_t rows, std::int32_t k, std::int32_t tokens);
LinearAddLaunch select_q8_linear_add(std::int32_t rows, std::int32_t k, std::int32_t tokens);

} // namespace ninfer::ops::detail