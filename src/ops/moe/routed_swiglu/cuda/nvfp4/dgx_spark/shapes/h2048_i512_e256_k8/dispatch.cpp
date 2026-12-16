#include "ops/moe/nvfp4_h2048_policy.h"
#include "ops/moe/routed_swiglu/cuda/dispatch.h"

#include <array>

namespace ninfer::ops::detail::moe_routed {
namespace policy = moe_nvfp4_h2048;

namespace {
constexpr std::array kAllocationBoundaries{2, 17, 65, 128, 129, 3584};

Plan select_plan(const SwiGLUProfile&, int tokens, int) {
    Plan plan;
    plan.implementation = Implementation::BlockScaledH2048;
    policy::select_block_scaled(plan.block_scaled_h2048, tokens);
    return plan;
}
} // namespace

const ShapePolicy& nvfp4_h2048_i512_e256_k8() {
    static const ShapePolicy policy{.select                = select_plan,
                                    .allocation_boundaries = kAllocationBoundaries,
                                    .all_slice_tokens      = 65536};
    return policy;
}
} // namespace ninfer::ops::detail::moe_routed
