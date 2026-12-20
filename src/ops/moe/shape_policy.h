#pragma once

#include "ops/moe/kernels/cuda/block_scaled/h2048_i512_e256_k8/launch.h"
#include "ops/moe/kernels/cuda/block_scaled/h4096_i2048_e288_k8/launch.h"
#include "ops/moe/kernels/cuda/block_scaled/launch.h"
#include "ops/moe/kernels/cuda/groupwise_int/launch.h"
#include "ops/moe/kernels/cuda/routing/launch.h"

#include <cstdint>
#include <span>

namespace ninfer::ops::detail::moe_shape {

namespace kernel = moe_cuda;

// The routed_swiglu and topk_softmax_swiglu_moe entry points share one shape
// policy table. The family selects the few fields that legitimately differ
// between the two public entries; every geometry row lives once.
enum class Family : std::uint8_t { Routed, Complete };

struct Plan {
    kernel::ExpertImplementation implementation = kernel::ExpertImplementation::GroupwiseInt;
    kernel::routing::RouterPlan router;
    kernel::groupwise_int::Plan integer;
    kernel::block_scaled::Plan block_scaled;
    // Same struct, different shape: the h2048 kernels and allocator read the
    // 2048/512/256/8 constants. Discriminated by implementation.
    kernel::block_scaled::Plan block_scaled_h2048;
    kernel::block_scaled::h4096_i2048_e288_k8::Plan clamped;
};

struct ShapePolicy {
    // Selectors are specialised by Family at compile time. The profile carries
    // the h4096 format/clamp limit; subset is read only by the complete family's
    // integer router plan.
    Plan (*select)(const SwiGLUProfile&, int tokens, int shared_intermediate,
                   ExpertSubsetKind subset);
    std::span<const int> allocation_boundaries;
    int masked_slice_tokens = 4096;
    // The unsubsetted token window one launch may cover. The prefill chunk is
    // this wide when the shape can hold the pair rows; a masked row stays on
    // the smaller bound because its route set changes per row.
    int all_slice_tokens = 4096;

    int slice_tokens(ExpertSubsetKind subset) const {
        return subset == ExpertSubsetKind::MaskOnes || subset == ExpertSubsetKind::MaskZeros
                   ? masked_slice_tokens
                   : all_slice_tokens;
    }

    bool scaled_shared = true;
    bool accumulate    = true;
};

const ShapePolicy& shape_dispatch(const RoutedSwiGLUProfile& profile, Family family);

} // namespace ninfer::ops::detail::moe_shape
