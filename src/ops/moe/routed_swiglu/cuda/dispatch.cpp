#include "ops/moe/routed_swiglu/cuda/dispatch.h"
#include "ops/moe/operands.h"

namespace ninfer::ops::detail::moe_routed {

const ShapePolicy& shape_dispatch(const RoutedSwiGLUProfile& profile) {
    validate_expert_profile(profile);
    return moe_shape::shape_dispatch(profile, moe_shape::Family::Routed);
}

} // namespace ninfer::ops::detail::moe_routed
