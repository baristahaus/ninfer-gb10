#pragma once

#include "ops/moe/shape_policy.h"

namespace ninfer::ops::detail::moe_complete {

using Plan        = moe_shape::Plan;
using ShapePolicy = moe_shape::ShapePolicy;

const ShapePolicy& shape_dispatch(const MoeProfile& profile);

} // namespace ninfer::ops::detail::moe_complete
