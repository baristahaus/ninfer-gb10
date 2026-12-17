#pragma once

// Shared NVFP4 h2048_i512_e256_k8 shape policy.
//
// Both execution targets compile one of the two thin dispatch.cpp files that
// include this header, so the 35B lane selects identical tiles on sm_120a and
// sm_121a; specialization for the decode shape is a later slice (S4) and stays
// target-specific.
//
// Boundaries mirror the registered NVFP4 h2560 policy:
//   tokens == 1        vector/GEMV path (weights streamed once per selected expert)
//   tokens <= 16       8-column job tiles
//   tokens <= 64       single-CTA grouping (the whole batch fits one rank array)
//   tokens <= 128      32-column tiles, strided per-assignment contributions
//   tokens >= 128      atomic output accumulation, 32-column tiles
//   tokens >= 3584     128-column gate/up tiles
#include "ops/moe/kernels/cuda/block_scaled/h2048_i512_e256_k8/launch.h"
#include "ops/moe/kernels/cuda/routing/launch.h"

namespace ninfer::ops::detail::moe_nvfp4_h2048 {

namespace kernel = ninfer::ops::detail::moe_cuda;

inline constexpr int kGroupedRouterFirst = 47;

inline void select_block_scaled(kernel::block_scaled::h2048_i512_e256_k8::Plan& plan, int tokens) {
    const int columns = tokens <= 16 ? 8 : tokens <= 128 ? 32 : 64;
    plan = {.format       = QType::NVFP4,
            .gate_columns = tokens >= 3584 ? 128 : columns,
            .down_columns = columns,
            // The decode and the multi-token verify must produce the same per-token MoE
            // numerics: the vector path is the W4A16 class the one-token decode uses, and it
            // processes assignments/tokens independently, so extending it over the decode and
            // verify widths (<= 16) keeps every token bitwise the width-1 result. Larger
            // token counts (prefill, batched serving) keep the grouped A4 path.
            .vector                = tokens <= 16,
            .atomic_output         = tokens >= 128,
            .single_block_grouping = tokens <= 64,
            .shared_algorithm      = tokens <= 16 ? kernel::block_scaled::SharedAlgorithm::Vector
                                                  : kernel::block_scaled::SharedAlgorithm::Mma,
            .queued_ctas_per_sm    = 6};
}

// Unlike the fused-control h2560 path, this shape routes through the routing
// op, so the router plan is part of the shape policy.
inline void select_router(kernel::routing::RouterPlan& router, int tokens) {
    // The one-token decode and the multi-token verify share the token-tile router so the
    // verify's routing scores, ids and coefficients are the width-1 decode's. Larger batches
    // keep the MMA router.
    router = {.algorithm    = tokens < kGroupedRouterFirst
                                  ? kernel::routing::RouterAlgorithm::TokenTile
                                  : kernel::routing::RouterAlgorithm::Mma,
              .programmatic = false};
}

} // namespace ninfer::ops::detail::moe_nvfp4_h2048
