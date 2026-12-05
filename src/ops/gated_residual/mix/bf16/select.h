#pragma once

#include "ops/gated_residual/mix/bf16/operands.h"
#include "ops/gated_residual/mix/bf16/workspace.h"

namespace ninfer::ops::detail::hc::mix::bf16 {
enum class Down {
    Gemv,
    Simt,
    Split8x16,
    Split8x32,
    TmaSplit2,
    TmaSplit4,
    Tma80,
    Tma96Split4,
    Tma96Split8,
    Simt4,
    Direct64S6,
    Direct64S3,
    Direct128S4,
    Direct128S2
};
enum class Up {
    Gemv,
    Folded16x16,
    Folded32x32,
    TmaFolded16x64,
    TmaFolded32x64,
    TmaFolded32Warp64,
    TmaPrefetched32Warp64,
};

struct Plan {
    Down down;
    Up up;
};

constexpr int split_factor(Down down) {
    switch (down) {
    case Down::Split8x16:
    case Down::Split8x32:
    case Down::Tma96Split8:
        return 8;
    case Down::TmaSplit2:
        return 2;
    case Down::TmaSplit4:
    case Down::Tma96Split4:
        return 4;
    default:
        return 1;
    }
}

// One geometry's instantiation in this target: its route table and its compiled kernels.
struct Implementation {
    Shape shape;
    Plan (*select)(Kind, std::int32_t columns);
    void (*launch)(Kind, Operands, Plan, Scratch, CudaExecutionView);
};

// The geometries this target instantiates. A shape with no entry throws rather than
// falling back to another geometry's routes or kernels.
const Implementation& implementation(Shape shape);

inline const Implementation& implementation(Weights weights) {
    return implementation(resolve(weights));
}

// Production route for one geometry and token extent.
inline Plan select_plan(Shape shape, Kind kind, std::int32_t columns) {
    return implementation(shape).select(kind, columns);
}
} // namespace ninfer::ops::detail::hc::mix::bf16
