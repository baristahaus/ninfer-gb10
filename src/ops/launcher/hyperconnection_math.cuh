#pragma once

// HyperConnection elementwise mathematics shared by the mix kernels and the fused FP8 up-mix
// epilogue, so every route produces the same per-element values for a geometry.

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail::hyperconnection {

inline constexpr int kStreams = 4;

// Injection partials: for token t, source stream s and destination stream e, the dot of
// destination e's injection row with source stream s's normalized slice, at
// [t * 16 + s * 4 + e].
inline constexpr int kInjectionPartialsPerToken = kStreams * kStreams;

// Runtime geometry key: the model hidden width and the HyperConnection low-rank width. The
// materialized four-stream state is Hidden*kStreams wide, the compact Down matrix is
// Rank x (Hidden*kStreams) and the Up matrix is (Hidden*kStreams) x Rank.
struct Shape {
    std::int32_t hidden, rank;

    bool operator==(const Shape&) const = default;
};

// Compile-time geometry for the kernels, epilogues and workspace sizes. The instantiated set is
// kGeometries in hyperconnection.cu together with the FP8 projection instantiations; a pair
// outside it is rejected before any kernel is selected.
template <int Hidden_, int Rank_>
struct Geometry {
    static constexpr int kHidden = Hidden_, kRank = Rank_, kStreams = hyperconnection::kStreams;
    static constexpr int kHyper  = kStreams * kHidden;
    static constexpr Shape shape() { return Shape{kHidden, kRank}; }
};

using Hc2560 = Geometry<2560, 320>;  // Qwen3.8 Flash-Next 125B-A6B
using Hc2048 = Geometry<2048, 256>;  // Qwen4-35B-A3B on the Flash-Next family

// block_input[d, t] = bf16(0.25 * sum_s sigmoid(bf16(logit_s)) * normalized[s, d, t]), with the
// gate logits the up projection's outputs for rows s * Hidden + d, summed over s in order.
template <class G>
__device__ __forceinline__ void gate_mix_position(const float* logits,
                                                  const __nv_bfloat16* normalized,
                                                  __nv_bfloat16* block_input, int position,
                                                  int token) {
    float sum = 0.0F;
#pragma unroll
    for (int stream = 0; stream < G::kStreams; ++stream) {
        const float logit = __bfloat162float(__float2bfloat16_rn(logits[stream]));
        const float gate  = 1.0F / (1.0F + expf(-logit));
        sum = fmaf(gate,
                   __bfloat162float(normalized[position + static_cast<std::int64_t>(G::kHidden) *
                                                              (stream + G::kStreams * token)]),
                   sum);
    }
    block_input[position + static_cast<std::int64_t>(G::kHidden) * token] =
        __float2bfloat16_rn(sum * 0.25F);
}

// injection[e, t] = bf16(sum over source streams s, in order, of the partials).
__device__ __forceinline__ void finish_injection(const float* partials, __nv_bfloat16* injection,
                                                 int destination, int token) {
    float sum = 0.0F;
#pragma unroll
    for (int source = 0; source < kStreams; ++source) {
        sum += partials[token * kInjectionPartialsPerToken + source * kStreams + destination];
    }
    injection[destination + kStreams * token] = __float2bfloat16_rn(sum);
}

} // namespace ninfer::ops::detail::hyperconnection
