#include "ops/moe/topk_softmax_swiglu_moe/dispatch.h"
#include "ops/moe/operands.h"

namespace ninfer::ops::detail::moe_complete {

const ShapePolicy& shape_dispatch(const MoeProfile& profile) {
    validate_moe_profile(profile);
    return moe_shape::shape_dispatch(profile.routed, moe_shape::Family::Complete);
}

} // namespace ninfer::ops::detail::moe_complete
