#pragma once

#include "ops/moe/kernels/cuda/groupwise_int/launch.h"
#include "ops/moe/kernels/cuda/block_scaled/launch.h"

#include "ops/moe/kernels/cuda/block_scaled/h4096_i2048_e288_k8/launch.h"
#include "ops/moe/kernels/cuda/block_scaled/h2048_i512_e256_k8/launch.h"

#include <span>

namespace ninfer::ops::detail::moe_routed {

namespace kernel = moe_cuda;

enum class Implementation { GroupwiseInt, BlockScaled, ClampedBlockScaled, BlockScaledH2048 };

struct Plan {
    Implementation implementation = Implementation::GroupwiseInt;
    kernel::groupwise_int::Plan integer;
    kernel::block_scaled::Plan block_scaled;
    // Same struct, different shape: the h2048 kernels and allocator read the
    // 2048/512/256/8 constants. Discriminated by Implementation.
    kernel::block_scaled::Plan block_scaled_h2048;
    kernel::block_scaled::h4096_i2048_e288_k8::Plan clamped;
};

struct ShapePolicy {
    // A zero shared width denotes an absent shared term.
    Plan (*select)(const SwiGLUProfile&, int tokens, int shared_intermediate);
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

const ShapePolicy& shape_dispatch(const RoutedSwiGLUProfile& profile);
const ShapePolicy& q4_q5_h2048_i512_e256_k8();
const ShapePolicy& q4_q6_h2048_i512_e256_k8();
const ShapePolicy& q8_q8_h2048_i512_e256_k8();
const ShapePolicy& nvfp4_h2560_i640_e512_k10();
const ShapePolicy& nvfp4_h2048_i512_e256_k8();
const ShapePolicy& fp8_h2560_i640_e512_k10();
const ShapePolicy& nvfp4_h4096_i2048_e288_k8();
const ShapePolicy& fp8_h4096_i2048_e288_k8();

} // namespace ninfer::ops::detail::moe_routed
