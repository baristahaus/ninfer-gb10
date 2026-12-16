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
//   tokens > 128       strided per-assignment contributions + a deterministic combine,
//                      64-column down tiles (the prefill product path)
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
            .vector       = tokens == 1,
            // The prefill down product writes one row per (assignment, output) and the
            // combine folds the top-k coefficients in assignment order. Per-output
            // atomicAdd was 8-way contended on the same line and its arrival order was
            // schedule-dependent; this path is a streaming write and is bit-stable.
            .atomic_output         = false,
            .bf16_pairs            = tokens > 128,
            .single_block_grouping = tokens <= 64,
            .shared_algorithm      = tokens < 8 ? kernel::block_scaled::SharedAlgorithm::Vector
                                                : kernel::block_scaled::SharedAlgorithm::Mma,
            .queued_ctas_per_sm    = 6};
}

// Unlike the fused-control h2560 path, this shape routes through the routing
// op, so the router plan is part of the shape policy.
inline void select_router(kernel::routing::RouterPlan& router, int tokens) {
    router = {.algorithm    = tokens == 1 ? kernel::routing::RouterAlgorithm::Vector
                              : tokens >= kGroupedRouterFirst
                                  ? kernel::routing::RouterAlgorithm::Mma
                                  : kernel::routing::RouterAlgorithm::TokenTile,
              .programmatic = true};
}

} // namespace ninfer::ops::detail::moe_nvfp4_h2048
