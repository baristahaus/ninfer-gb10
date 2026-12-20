#include "ops/moe/topk_softmax_route/dispatch.h"
#include "ops/moe/router_thresholds.h"

#include <array>

namespace ninfer::ops::detail::moe_route {
namespace {
constexpr int kMmaFirst = moe_router::kRouteMmaFirst;
constexpr std::array kBoundaries{2, kMmaFirst};
} // namespace

RouterPlan select_h2048_e256_k8(int tokens) {
    // The one-token decode and the multi-token verify share the token-tile router so the
    // verify's routing scores, ids and coefficients are the width-1 decode's. The token-tile
    // kernel is parameterised over the token count (1..63); larger batches keep the MMA router.
    return {tokens < kMmaFirst ? RouterAlgorithm::TokenTile : RouterAlgorithm::Mma,
            tokens > 1 && tokens < kMmaFirst, false};
}

std::span<const int> allocation_boundaries() { return kBoundaries; }
} // namespace ninfer::ops::detail::moe_route
