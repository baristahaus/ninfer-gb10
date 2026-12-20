#pragma once

#include "core/weight.h"
#include "ninfer/ops/linear.h"
#include "ops/linear/common/shape_table.h"
#include "ops/linear/kernels/q4/q4_launch.h"

#include <cstdint>

namespace ninfer::ops::detail {

using Q4LaunchSelector = Q4Launch (*)(std::int32_t);
[[nodiscard]] std::span<const LinearShapeRow<Q4LaunchSelector>> q4_shape_rows();

Q4Launch select_q4_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t);
Q4Launch select_q4_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy);

void q4_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                 cudaStream_t stream);

} // namespace ninfer::ops::detail
