#pragma once

#include "ninfer/ops/gated_residual.h"
#include "ops/gated_residual/operands.h"

#include <cstdint>

namespace ninfer::ops::detail::hc::mix::bf16 {
enum class Kind { Block, Final };

// Runtime geometry key: Width is the model hidden size, Rank the HC low-rank width. The
// striped residual is Width*kStreams wide, and the compact Down matrix has Rank rows plus the
// kStreams injection rows in the Block form. resolve() admits a pair only when this route has
// a launch instantiation and route table for it.
struct Shape {
    std::int32_t width, rank;

    bool operator==(const Shape&) const = default;
};

constexpr std::int32_t residual_width(Shape shape) { return shape.width * hc::kStreams; }

constexpr std::int32_t down_rows(Shape shape, Kind kind) {
    return shape.rank + (kind == Kind::Block ? hc::kStreams : 0);
}

// Compile-time geometry for the kernels, TMA descriptors and shared-memory tiles. The
// supported set is the kCatalog in operands.cpp together with each target's route tables.
template <int Width, int Rank>
struct Geometry {
    static constexpr int kWidth = Width, kRank = Rank, kStreams = hc::kStreams;
    static constexpr int kResidualWidth = Width * kStreams;

    static constexpr Shape shape() { return Shape{Width, Rank}; }

    static constexpr std::int32_t down_rows(Kind kind) {
        return Rank + (kind == Kind::Block ? kStreams : 0);
    }
};

using Hc2560 = Geometry<2560, 320>; // Qwen3.8 Flash-Next 125B-A6B
using Hc2048 = Geometry<2048, 256>; // Qwen4.0 35B-A3B

struct Weights {
    Kind kind;
    const Weight& down;
    const Weight& up;
};

struct Operands {
    Shape shape;
    const void* normalized;
    const void* down;
    const void* up;
    void* output;
    float* injection;
    std::int32_t columns;
};

// Resolves the geometry the weight pair requires. A pair outside the catalog throws with its
// exact sizes rather than being validated against another geometry's constants.
Shape resolve(Weights weights);
void describe_weights(Shape, Weights);
void validate_interval(std::int32_t first, std::int32_t last);
Operands validate(Shape, Weights, const Tensor& normalized, Tensor& output, Tensor* injection,
                  CudaExecutionView execution);
void validate_scratch(Shape, Weights, const Tensor& normalized, const Tensor& output,
                      const Tensor* injection, MemorySpan scratch);
} // namespace ninfer::ops::detail::hc::mix::bf16
