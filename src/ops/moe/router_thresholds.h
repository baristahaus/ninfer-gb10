#pragma once

namespace ninfer::ops::detail::moe_router {

// h2048_e256_k8 TokenTile->MMA boundaries. The standalone topk_softmax_route
// entry uses kRouteMmaFirst; the NVFP4 h2048 shape policy uses
// kGroupedRouterFirst. Both are measured values; unifying them changes routing
// scores/tie order in the 33..46 band and is a separate behavior change.
inline constexpr int kRouteMmaFirst      = 33;
inline constexpr int kGroupedRouterFirst = 47;

} // namespace ninfer::ops::detail::moe_router
