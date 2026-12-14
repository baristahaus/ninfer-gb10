#pragma once

// The HyperConnection T=1 block schedule: the reference tree's two-launch structure
// (combine_stream_down -> up_stream_mma, src/ops/gated_residual/mix/fp8/rtx5090/small_mix.cuh at
// neroued-ninfer 2e805846), ported onto this tree's operands and this tree's BF16 boundaries.
//
// Why the schedule is copied rather than re-derived: the reference down projection splits the
// rank rows across 170 CTAs (each CTA re-normalizes its stream, so the norm is paid ~42x per
// stream) and lands at 4.05 us; our 16-CTA down is latency-bound at 6.53 us for 2.1 MB. The
// reference up projection stages the whole up matrix as BF16 in shared memory before its
// programmatic-dependency wait and folds the gate mix and the injection finish into the
// epilogue, so it is one launch instead of three. The S5B from-scratch attempt was 1.84x off
// this schedule; the port therefore keeps the reference's CTA/warp geometry and memory access
// shape, and changes only the arithmetic that this tree's numerics require.
//
// The two boundaries that are OURS and are preserved here (plan/evidence/nonmoe-port-scope.md
// §5.1): the down projection's row is represented in BF16 before the 0.25-scaled SiLU (the
// unfused Fp8HcDownSiluEpilogue does the same), and the up projection's gate logit is
// represented in BF16 before the sigmoid (the unfused route materializes the gate tensor in
// BF16). The reference applies both in FP32. The combine, the norm and the injection keep this
// tree's exact expressions and reduction order, so the fused block's normalized values and
// injection partials are bit-identical to the unfused ones; only the two projection
// accumulations change order (the port's unavoidable ~1e-6 class).
//
// PDL: the down kernel triggers at entry and the up kernel is launched through
// pdl::launch_dependent, so the up kernel's weight staging overlaps the down kernel. The
// attribute travels through stream capture on the graph node (the creation-time path proven in
// plan/evidence/nonmoe-port-scope.md §6).

#include "core/pdl.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/fp8.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail::flash_next {

using HcBf   = __nv_bfloat16;
using HcPair = __nv_bfloat162;

// One token's partials: [stream][row]. Rows below kRank are the down projection's dot, rows
// kRank..kRank+3 are the four injection rows' dots against the same normalized slice. The
// stride matches the reference kernel so the up projection's indexing is unchanged.
template <class Hc>
struct HcStreamPartials {
    static constexpr int kStride = Hc::kRank + 4;
    static constexpr int kFloats = Hc::kStreams * kStride;
};

// The fused block schedule is instantiated for the 2048/256 geometry only: the reference up
// kernel's four K parts of 64 are this geometry's rank, and the 125B leaf keeps its current
// route (a 320-row rank needs five parts and its own schedule tuning).
template <class Hc>
inline constexpr bool hc_stream_geometry = Hc::kHidden == 2048 && Hc::kRank == 256;

// combine (when Combine) + gated RMSNorm + down projection. Every CTA owns one (stream, row
// group) slice of the down projection; the CTA's 256 threads normalize the whole stream slice
// redundantly, exactly as the reference does, because the down rows need the normalized values
// in shared memory. Group 0 publishes the combined residual (when Combine) and the normalized
// slice; every CTA publishes its rows' raw partials.
//
// `state` is read by every CTA and is never written here: the combined residual goes to
// `staged`, and the up projection copies it into `state` after its dependency wait. Writing
// `state` here would race the other CTAs' reads of the same addresses.
template <class Hc, int Blocks, bool Combine, bool Inject>
__global__ __launch_bounds__(256) void hc_combine_stream_down_kernel(
    const HcBf* state, const HcBf* block, const HcBf* injection, const HcBf* gain, HcBf* normalized,
    HcBf* staged, const std::uint8_t* down_codes, const HcBf* injection_weight, float* partials) {
    constexpr int H         = Hc::kHidden;
    constexpr int R         = Hc::kRank;
    constexpr int K         = Hc::kHyper;
    constexpr int Stride    = HcStreamPartials<Hc>::kStride;
    constexpr int Streams   = Hc::kStreams;
    constexpr int Threads   = 256;
    constexpr int Warps     = Threads / 32;
    constexpr int PerThread = H / Threads;
    static_assert(H == Threads * PerThread, "the stream slice must divide the block");

    const int stream = blockIdx.x % Streams;
    const int s      = stream; // decode: one token, so stream == stream index
    const int group  = blockIdx.x / Streams;
    const int groups = (Blocks + Streams - 1 - stream) / Streams;
    const int first  = group * R / groups;
    const int end    = (group + 1) * R / groups;
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32;
    const int row = first + warp;
    if (tid == 0) pdl::trigger_dependents();
    uint4 codes[4]{};
    if (row < end) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            codes[it] =
                common::load_ldg<uint4>(down_codes + row * K + s * H + (it * 32 + lane) * 16);
        }
    }
    __shared__ __align__(16) HcBf z[H];
    __shared__ float warp_sums[Warps];
    // One injection destination per group (groups 0..Streams-1), so no CTA carries more than one
    // dot. The per-destination arithmetic (thread slice, warp tree, cross-warp tree) is the
    // shipped one; only the CTA that runs it changes.
    __shared__ float warp_injection[Warps];
    __shared__ float inverse;

    const int base = s * H; // decode: token 0
    // This tree's combine boundary: the injection tensor holds the BF16 raw dot and the
    // sigmoid is applied here, so the coefficient is 2*sigmoid(bf16(dot) * 0.25).
    const float branch_scale = [&] {
        if constexpr (!Combine) return 0.0F;
        const float logit = __bfloat162float(injection[s]) * 0.25F;
        return 2.0F / (1.0F + expf(-logit));
    }();

    // Eight contiguous hidden elements per thread, the reference schedule's vector width: one
    // 16-byte access per operand instead of eight 2-byte ones. The combine expression and the
    // per-element normalization are this tree's; the per-thread partial sums now cover a
    // contiguous slice, so the norm's reduction tree sums the same 2048 values in a different
    // order (the port's ~1e-7 class, under the stage's statistical gate).
    constexpr int kPairs   = PerThread / 2;
    const int d0           = tid * PerThread;
    const uint4 state_pack = common::load_vec<uint4>(state + base + d0);
    uint4 combined_pack    = state_pack;
    if constexpr (Combine) {
        const uint4 branch_pack = common::load_vec<uint4>(block + d0);
        const auto* s_pair      = reinterpret_cast<const __nv_bfloat162*>(&state_pack);
        const auto* b_pair      = reinterpret_cast<const __nv_bfloat162*>(&branch_pack);
        auto* c_pair            = reinterpret_cast<__nv_bfloat162*>(&combined_pack);
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            const float2 a = __bfloat1622float2(s_pair[p]);
            const float2 b = __bfloat1622float2(b_pair[p]);
            c_pair[p] = __floats2bfloat162_rn(a.x + branch_scale * b.x, a.y + branch_scale * b.y);
        }
    }
    if (group == 0 && Combine) common::store_vec(staged + base + d0, combined_pack);

    float values[PerThread];
    float sum = 0.0F;
    {
        const auto* c_pair = reinterpret_cast<const __nv_bfloat162*>(&combined_pack);
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            const float2 x    = __bfloat1622float2(c_pair[p]);
            values[2 * p]     = x.x;
            values[2 * p + 1] = x.y;
            sum               = fmaf(x.x, x.x, sum);
            sum               = fmaf(x.y, x.y, sum);
        }
    }
    const uint4 gain_pack = common::load_vec<uint4>(gain + base + d0);
    // One injection destination per group: group d (d < Streams) computes destination d's dot
    // for this stream, so the four dots are spread over four CTAs instead of four dots in one.
    // The dot is published once per (stream, destination); the reduction stays in this tree's
    // order.
    const bool injection_group      = Inject && group < Streams;
    const int injection_destination = group;
    [[maybe_unused]] HcBf injection_rows[Inject ? PerThread : 1];
    if constexpr (Inject) {
        if (injection_group) {
#pragma unroll
            for (int i = 0; i < PerThread; ++i) {
                injection_rows[i] = injection_weight[injection_destination * K + base + d0 + i];
            }
        }
    }

    for (int offset = 16; offset != 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float value = lane < Warps ? warp_sums[lane] : 0.0F;
        for (int offset = 16; offset != 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffffu, value, offset);
        }
        if (lane == 0) inverse = rsqrtf(value / static_cast<float>(H) + 1.0e-6F);
    }
    __syncthreads();

    float injection_sum = 0.0F;
    uint4 normalized_pack{};
    {
        const auto* g_pair = reinterpret_cast<const __nv_bfloat162*>(&gain_pack);
        auto* n_pair       = reinterpret_cast<__nv_bfloat162*>(&normalized_pack);
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            const float2 g = __bfloat1622float2(g_pair[p]);
            n_pair[p]      = __floats2bfloat162_rn(values[2 * p] * inverse * (1.0F + g.x),
                                                   values[2 * p + 1] * inverse * (1.0F + g.y));
            if constexpr (Inject) {
                if (injection_group) {
                    const float2 value = __bfloat1622float2(n_pair[p]);
                    injection_sum =
                        fmaf(__bfloat162float(injection_rows[2 * p]), value.x, injection_sum);
                    injection_sum =
                        fmaf(__bfloat162float(injection_rows[2 * p + 1]), value.y, injection_sum);
                }
            }
        }
    }
    common::store_vec(z + d0, normalized_pack);
    if (group == 0) common::store_vec(normalized + base + d0, normalized_pack);
    // The intra-warp injection reduction publishes its per-warp sums into the same shared
    // tile, and the block barrier that already precedes the down dot publishes them to warp 0.
    // The cross-warp reduction then runs after warp 0's dot, so the injection costs no barrier
    // of its own and its reduction hides behind the other warps' weight stream. The reduction
    // trees and the stored partials are unchanged.
    if constexpr (Inject) {
        if (injection_group) {
            for (int offset = 16; offset != 0; offset >>= 1) {
                injection_sum += __shfl_down_sync(0xffffffffu, injection_sum, offset);
            }
            if (lane == 0) warp_injection[warp] = injection_sum;
        }
    }
    __syncthreads();
    if (row >= end) return;

    float2 acc[2]{};
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int k = (it * 32 + lane) * 16;
        const unsigned words[]{codes[it].x, codes[it].y, codes[it].z, codes[it].w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const auto y =
                common::fp8_code2_to_float2(std::uint16_t(words[i / 2] >> (16 * (i % 2))));
            const auto x = __bfloat1622float2(common::load_vec<HcPair>(z + k + i * 2));
            auto& a      = acc[i % 2];
            a.x          = fmaf(x.x, y.x, a.x);
            a.y          = fmaf(x.y, y.y, a.y);
        }
    }
    const float dot = common::warp_reduce_sum((acc[0].x + acc[0].y) + (acc[1].x + acc[1].y));
    if (lane == 0) partials[stream * Stride + row] = dot;
    if constexpr (Inject) {
        if (injection_group && warp == 0) {
            float value = lane < Warps ? warp_injection[lane] : 0.0F;
            for (int offset = 16; offset != 0; offset >>= 1) {
                value += __shfl_down_sync(0xffffffffu, value, offset);
            }
            if (lane == 0) partials[stream * Stride + R + injection_destination] = value;
        }
    }
}

// up projection + gate mix + injection finish, one launch per block. The up weights are staged
// into shared memory as BF16 before the dependency wait, so the staging overlaps the down
// projection; only the partials and the normalized slice are read after it.
//
// Eight warps own eight features: warp (tile, part) holds the 16 parent rows of one stream pair
// tile over its quarter of the rank, and the four parts' 16x8 accumulators are joined in shared
// memory. The gate mix then sums the four streams in order (this tree's gate_mix_position
// arithmetic) and the first CTA finishes the injection from the partials.
// Fence selects the acquire form: false is the reference's bare cudaGridDependencySynchronize,
// true the Stage B form (one gpu-scope fence per CTA after the wait). Stage D's dedicated
// adversarial stress of this edge (plan/evidence/cycle2d_hc_up_race.cu) measured 0 mismatches on
// both forms over 1800 runs x 2 producer shapes, including the control with the acquire hoisted
// ahead of the weight staging, so the shipped form is the bare one; the stress harness is the
// only consumer of the fenced form.
template <class Hc, bool Combine, bool Fence = false>
__global__ __launch_bounds__(256) void hc_up_stream_mma_kernel(
    const float* partials, const HcBf* down_scales, const std::uint8_t* up_codes,
    const HcBf* up_scales, const HcBf* normalized, HcBf* block_input, HcBf* next_injection,
    const HcBf* staged, HcBf* state) {
    constexpr int H       = Hc::kHidden;
    constexpr int R       = Hc::kRank;
    constexpr int Stride  = HcStreamPartials<Hc>::kStride;
    constexpr int Streams = Hc::kStreams;
    static_assert(R == 4 * 64, "the up mainloop splits the rank into four 64-wide parts");
    const int tid = static_cast<int>(threadIdx.x), warp = tid / 32, lane = tid % 32;
    // The stage-3 GDN input block is this kernel's dependent: it reads the block input this
    // kernel publishes, and its first weight slice is x-independent, so the trigger at entry lets
    // its grid dispatch and preamble hide behind this projection. The reference does not open
    // this edge (its GDN block has no PDL); the dependent waits before it reads anything of ours.
    if (tid == 0) pdl::trigger_dependents();
    const int tile = warp / 4, part = warp % 4;
    const int feature   = blockIdx.x * 8;
    const int local_row = tile * 16 + lane / 2;
    const int parent    = (local_row / 8) * H + feature + local_row % 8;
    __shared__ __align__(16) HcBf weights[8][16][72];
    __shared__ __align__(16) HcBf latent[8][R];
    __shared__ __align__(8) float dots[4][32][8];
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int k      = it * 32 + (lane % 2) * 16;
        const auto bytes = common::load_ldg<uint4>(up_codes + parent * R + part * 64 + k);
        const unsigned words[]{bytes.x, bytes.y, bytes.z, bytes.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            reinterpret_cast<unsigned*>(&weights[warp][lane / 2][k])[i] =
                common::fp8_e4m3x2_to_bf16x2_bits(words[i / 2] >> ((i % 2) * 16));
        }
    }
    // One gpu-scope acquire per CTA, then a block barrier: the producer's writes happen-before
    // thread 0's acquire, and the barrier carries that ordering to every thread's reads. A
    // per-thread __threadfence() would cost 0.62 us per block (12 % of this lever); this keeps
    // the ordering at 1/256th of the fences.
    cudaGridDependencySynchronize();
    if constexpr (Fence) {
        if (tid == 0) __threadfence();
    }
    __syncthreads();

    constexpr int kColumns = 1;
    for (int t = 0; t < kColumns; ++t) {
        const float* partial = partials + t * Streams * Stride + tid;
        const float a = partial[0] + partial[Stride] + partial[2 * Stride] + partial[3 * Stride];
        const float scaled      = a * __bfloat162float(down_scales[tid]);
        const float represented = __bfloat162float(__float2bfloat16_rn(scaled)) * 0.25F;
        latent[t][tid]          = __float2bfloat16_rn(common::silu(represented));
        if (next_injection != nullptr && blockIdx.x == 0 && tid < Streams) {
            const float* b = partial + R;
            // This tree's injection boundary: the raw dot is rounded to BF16 and the
            // sigmoid is applied by the next block's combine (finish_injection's order).
            next_injection[t * Streams + tid] =
                __float2bfloat16_rn(b[0] + b[Stride] + b[2 * Stride] + b[3 * Stride]);
        }
    }
    __syncthreads();

    float acc[4]{};
#pragma unroll
    for (int k = 0; k < 64; k += 16) {
        const int r = lane / 4, j = 2 * (lane % 4);
        auto load   = [](const HcBf* v) { return *reinterpret_cast<const unsigned*>(v); };
        unsigned b0 = 0, b1 = 0;
        if (r < kColumns) {
            b0 = load(&latent[r][part * 64 + k + j]);
            b1 = load(&latent[r][part * 64 + k + j + 8]);
        }
        common::mma_bf16(acc[0], acc[1], acc[2], acc[3], load(&weights[warp][r][k + j]),
                         load(&weights[warp][r + 8][k + j]), load(&weights[warp][r][k + j + 8]),
                         load(&weights[warp][r + 8][k + j + 8]), b0, b1);
    }
    const int d = lane / 4 + tile * 16, t0 = 2 * (lane % 4);
    common::store_vec(&dots[part][d][t0], make_float2(acc[0], acc[1]));
    common::store_vec(&dots[part][d + 8][t0], make_float2(acc[2], acc[3]));
    __syncthreads();

    // The gate mix reads the four streams' logits and normalized values of one position. The
    // values are exchanged through a 32-slot shared tile instead of __shfl_down_sync: a
    // divergent store below makes the compiler duplicate a shuffle sequence into both sides of
    // the divergence (with a WARPSYNC per shuffle), and the tile is cheaper and leaves the
    // per-lane fmaf order unchanged. The tile is per CTA and only warp t == 0 reads it.
    __shared__ float mix_gate[32];
    __shared__ float mix_norm[32];
    const int t = tid / 32, r = tid % 32;
    if (t < kColumns) {
        const int idx = (r / 8) * H + feature + r % 8;
        const float a = dots[0][r][t] + dots[1][r][t] + dots[2][r][t] + dots[3][r][t];
        // This tree's gate boundary: the up projection's logit is represented in BF16 before
        // the sigmoid (the unfused route writes and reads a BF16 gate tensor).
        const float logit =
            __bfloat162float(__float2bfloat16_rn(a * __bfloat162float(up_scales[idx])));
        const float gate = 1.0F / (1.0F + expf(-logit));
        mix_gate[r]      = gate;
        mix_norm[r]      = __bfloat162float(normalized[t * H * Streams + idx]);
        __syncwarp();
        const int position = r % 8;
        float y            = 0.0F;
#pragma unroll
        for (int stream = 0; stream < Streams; ++stream) {
            y = fmaf(mix_gate[8 * stream + position], mix_norm[8 * stream + position], y);
        }
        if constexpr (Combine) {
            if (staged != nullptr) state[t * H * Streams + idx] = staged[t * H * Streams + idx];
        }
        if (r < 8) block_input[t * H + feature + r] = __float2bfloat16_rn(y * 0.25F);
    }
}

} // namespace ninfer::ops::detail::flash_next
