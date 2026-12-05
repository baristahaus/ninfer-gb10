#pragma once
#include "core/weight.h"

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

class Bf16GemmContext;

// The four-stream state's geometry: the model hidden width and the HyperConnection low-rank
// width. The state is hidden*kStreams wide, the Down matrix is rank x (hidden*kStreams) and the
// Up matrix is (hidden*kStreams) x rank. The HyperConnection Op instantiates (2560, 320) for the
// Qwen3.8 Flash-Next 125B-A6B family runtime and (2048, 256) for Qwen4-35B-A3B on that runtime.
struct HyperConnectionGeometry {
    std::int32_t hidden, rank;

    bool operator==(const HyperConnectionGeometry&) const = default;
};

struct HyperConnectionWeights {
    Tensor norm;
    // [rank, hidden*kStreams], BF16 or FP8 row-scaled:
    Weight down;
    // [hidden*kStreams, rank], BF16 or FP8 row-scaled:
    Weight up;
    Weight injection;
};

// Initializes the four-stream state by repeating each BF16 [2560,T] input column.
void hyperconnection_repeat(const Tensor& input, Tensor& hyper, cudaStream_t stream);

// DFlash2 target-feature tap: out[d,t] = 0.25 * sum_s hyper[s*2560 + d, t] over the four
// hyper-connection streams. hyper is BF16 [10240,T] and out is BF16 [2560,T]; both contiguous.
// This is the reference capture ("completed, zero-based layer outputs, averaged over the four
// hyper-connection streams"). Inputs are preserved.
void hyperconnection_mean(const Tensor& hyper, Tensor& out, cudaStream_t stream);

// Adds one [2560,T] embedding branch to each of the four [2560,T]
// predictor branches in-place.
void hyperconnection_add_repeated(const Tensor& embedding, Tensor& hyper, cudaStream_t stream);

// The mix route's persistent workspace bytes for one geometry and token count: the normalized
// state, the low-rank activations and, with injection weights, the injection partials. The model
// composes this into its per-device-layer block once for its geometry and largest supported token
// count; the arena allocation during execution has exactly this size for each launched route. A
// geometry this Op does not instantiate throws std::invalid_argument naming the pair.
[[nodiscard]] std::size_t
hyperconnection_mix_workspace_capacity_bytes(HyperConnectionGeometry geometry, std::int32_t tokens,
                                             bool with_injection);

// The down and up projections are each BF16 or row-scaled FP8 (fp8_e4m3fn_row_bf16) and the
// injection rows are BF16, all in the state's geometry. The geometry follows from the four-stream
// state and the low-rank weight pair; operands outside the instantiated pairs throw.
void hyperconnection_mix(const Tensor& hyper, const HyperConnectionWeights& weights,
                         Tensor& block_input, Tensor* injection, MemoryArena& workspace,
                         cudaStream_t stream, Bf16GemmContext* bf16_gemm = nullptr);

// Commits one pending branch output and prepares the next branch in one pass,
// preserving the materialized BF16 combine boundary before grouped RMSNorm.
void hyperconnection_combine_mix(Tensor& hyper, const Tensor& previous_block_output,
                                 const Tensor& previous_injection,
                                 const HyperConnectionWeights& weights, Tensor& block_input,
                                 Tensor* injection, MemoryArena& workspace, cudaStream_t stream,
                                 Bf16GemmContext* bf16_gemm = nullptr);

void hyperconnection_combine(Tensor& hyper, const Tensor& block_output, const Tensor& injection,
                             cudaStream_t stream);

} // namespace ninfer::ops
