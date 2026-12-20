#pragma once

#include "core/weight.h"
#include "ninfer/ops/linear.h"
#include "ops/linear/common/shape_table.h"
#include "ops/linear/kernels/q6/q6_launch.h"

#include <cstdint>

namespace ninfer::ops::detail {

using Q6LaunchSelector = Q6Launch (*)(std::int32_t);
[[nodiscard]] std::span<const LinearShapeRow<Q6LaunchSelector>> q6_shape_rows();

Q6Launch select_q6_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t);
Q6Launch select_q6_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy);

void q6_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                 cudaStream_t stream);

} // namespace ninfer::ops::detail
