#pragma once

// Shared NVFP4 h2048_i512_e256_k8 shape policy.
//
// Both execution targets compile one of the two thin dispatch.cpp files that
// include this header, so the 35B lane selects identical tiles on sm_120a and
// sm_121a; specialization for the decode shape is a later slice (S4) and stays
// target-specific.
//
// Boundaries, after the cycle-5 class-boundary closure widened the vector class
// from tokens == 1 to tokens <= 16 so the verify keeps the decode numerics:
//   tokens <= 16       vector path, the decode/verify W4A16 class: per-token arithmetic
//                      independent of the width, 8-column job tiles
//   tokens <= 64       single-CTA grouping (the whole batch fits one rank array)
//   tokens <= 128      32-column tiles, strided per-assignment contributions
//   tokens > 128       the down product written one row per (assignment, output) and the
//                      combine folding the top-k coefficients in assignment order (the
//                      prefill row/combine path; a streaming write, bit-stable), 64-column
//                      down tiles
//   tokens >= 3584     128-column gate/up tiles
#include "ops/moe/kernels/cuda/block_scaled/h2048_i512_e256_k8/launch.h"
#include "ops/moe/kernels/cuda/routing/launch.h"
#include "ops/moe/router_thresholds.h"

namespace ninfer::ops::detail::moe_nvfp4_h2048 {

namespace kernel = ninfer::ops::detail::moe_cuda;

inline constexpr int kGroupedRouterFirst = moe_router::kGroupedRouterFirst;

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
            .vector = tokens <= 16,
            // The down product writes one row per (assignment, output) and the combine folds
            // the top-k coefficients in assignment order. Per-output atomicAdd was 8-way
            // contended on the same line and its arrival order was schedule-dependent; this
            // path is a streaming write and is bit-stable.
            .atomic_output         = false,
            .bf16_pairs            = tokens > 128,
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
    // keep the MMA router. The programmatic router -> select edge stays off for this shape
    // (every quoted speed was measured with it off); restoring the overlap is a future-cycle
    // item that needs a re-proven acquire and a re-measurement.
    router = {.algorithm    = tokens < kGroupedRouterFirst
                                  ? kernel::routing::RouterAlgorithm::TokenTile
                                  : kernel::routing::RouterAlgorithm::Mma,
              .programmatic = false};
}

} // namespace ninfer::ops::detail::moe_nvfp4_h2048
