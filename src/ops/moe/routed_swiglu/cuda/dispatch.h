#pragma once

#include "ops/moe/shape_policy.h"

namespace ninfer::ops::detail::moe_routed {

using Implementation = moe_cuda::ExpertImplementation;
using Plan           = moe_shape::Plan;
using ShapePolicy    = moe_shape::ShapePolicy;

const ShapePolicy& shape_dispatch(const RoutedSwiGLUProfile& profile);

} // namespace ninfer::ops::detail::moe_routed
