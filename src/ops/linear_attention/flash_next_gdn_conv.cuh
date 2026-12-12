#pragma once

// The GDN decode input block: the reference tree's one-launch fused `conv_control` schedule
// (src/ops/linear_attention/gated_delta_net/input_conv/fp8/rtx5090/conv_control.cuh and
// convolution.cu at neroued-ninfer 2e805846), ported onto this tree's operands and this tree's
// BF16 boundaries.
//
// What it replaces (the decode trio plus the two projections it subsumes): the a/b control
// projection, the qkv projection, the z projection, and the causal conv + snapshot kernel become
// one launch. The schedule is a SIMT FP8 row-scaled projection: eight warps per CTA, two rows per
// warp, sixteen values per lane per phase; the control rows are computed by the first 64 warps
// out of the same activation registers, so the a/b dot costs no extra activation reads.
//
// Why the schedule is copied rather than re-derived: the reference's fused kernel carries the
// 762 MB/layer family at ~1480 GB/s (17.12 us) while our four launches carry the same bytes at
// ~1060 GB/s (24.04 us); the gap is the launch count and the schedule's tile shape, not the
// bytes. plan/evidence/nonmoe-port-scope.md §2.1 and §3 price this as a schedule port.
//
// The two boundaries that are OURS and are preserved here (plan/evidence/nonmoe-port-scope.md
// §5.1):
//   * the control dot is represented in BF16 before a_log/dt_bias (the unfused
//     project_control_gating_kernel rounds the raw dot first);
//   * the projected row is represented in BF16 before the convolution reads it and before it is
//     published as the state's newest column (the unfused route materializes the projection in a
//     BF16 tensor that the conv kernel reads).
// The reference applies both in FP32. Two accumulation orders change (the port's unavoidable
// ~1e-6 class): the projections' (this SIMT dot vs the sliced-K MMA the unfused route runs) and
// the control dot's (one warp's shuffle reduction vs the unfused control kernel's 8-warp shared
// reduction). Both changes sit inside the BF16 boundaries above, so they can only move an output
// where a rounding decision lands on the boundary itself.
//
// PDL: the kernel is launched through pdl::launch_dependent (the creation-time attribute path
// proven in plan/evidence/nonmoe-port-scope.md §6 and shipped in stage 2's
// fp8_hc_stream.cuh), so its first weight slice and its control slice are read while the
// preceding dense block (the HyperConnection up projection) is still running. Every thread
// blocks on the programmatic dependency before it reads the block input, and one thread per CTA
// carries the acquire to the rest through the barrier (the stage-2 form: a per-thread fence costs
// more than it buys). The kernel triggers at entry so a later consumer can be its dependent.

#include "core/pdl.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/linear/kernels/fp8/fp8_a16_simt.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail::flash_next_gdn {

// The a/b control rows: this tree's BF16 a and b projections plus the gate parameters. `g` and
// `beta` are [heads] (one token) FP32, head-fastest, the layout the recurrence reads.
struct GdnConvControlRows {
    const __nv_bfloat16* a;
    const __nv_bfloat16* b;
    const float* a_log;
    const float* dt_bias;
    float* g;
    float* beta;
};

// The convolution window: this tree's slotted [channels, 3, slots] BF16 state, selected
// device-side so the launch stays valid under stream capture, and the [4, channels] tap weights.
struct GdnConvControlWindow {
    __nv_bfloat16* states;
    const std::int32_t* source_slot;
    const std::int32_t* destination_slot;
    std::int64_t slot_stride;
    const __nv_bfloat16* weight;
};

// The fused schedule is instantiated for the 2048-hidden / 8192-channel geometry only: the
// reference's 12288 projected rows divide into 512 qkv CTAs and 256 z CTAs, and the 125B leaf
// keeps its current route.
template <class Shape>
inline constexpr bool gdn_conv_control_geometry =
    Shape::kHidden == 2048 && Shape::kQk == 2048 && Shape::kValue == 4096;

// One projected row's convolution epilogue: this tree's causal_conv4_silu on the BF16-rounded
// projection, the BF16 output column, and the slotted state publish. One lane owns the row, so
// the state read and write cannot race another row's.
template <class Shape>
__device__ __forceinline__ void
gdn_conv_store_row(int row, float value, const __nv_bfloat16* weight,
                   const __nv_bfloat16* state_read, __nv_bfloat16* state_write,
                   __nv_bfloat16* packed) {
    constexpr int C        = Shape::kConvolution;
    const __nv_bfloat16 b0 = state_read[row];
    const __nv_bfloat16 b1 = state_read[C + row];
    const __nv_bfloat16 b2 = state_read[2 * C + row];
    const float s0         = __bfloat162float(b0);
    const float s1         = __bfloat162float(b1);
    const float s2         = __bfloat162float(b2);
    const float w0         = __bfloat162float(weight[row]);
    const float w1         = __bfloat162float(weight[C + row]);
    const float w2         = __bfloat162float(weight[2 * C + row]);
    const float w3         = __bfloat162float(weight[3 * C + row]);
    // Our boundary: the convolution's fourth tap and the state's newest column are the BF16
    // representation of the projection, exactly as the unfused route's BF16 projected tensor.
    const __nv_bfloat16 projected = __float2bfloat16_rn(value);
    float conv                    = fmaf(w0, s0, 0.0F);
    conv                          = fmaf(w1, s1, conv);
    conv                          = fmaf(w2, s2, conv);
    conv                          = fmaf(w3, __bfloat162float(projected), conv);
    packed[row]                   = __float2bfloat16_rn(common::silu(conv));
    state_write[row]              = b1;
    state_write[C + row]          = b2;
    state_write[2 * C + row]      = projected;
}

// The projection body. `Controls` is a compile-time property of the CTA (only blocks 0..7 own
// control rows), so the 760 projection-only CTAs carry no control register, load or FMA — the
// reference splits the same way.
template <class Shape, bool Controls, bool Pdl>
__device__ __forceinline__ void gdn_conv_control_project(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ qkv_codes,
    const __nv_bfloat16* __restrict__ qkv_scales, const std::uint8_t* __restrict__ z_codes,
    const __nv_bfloat16* __restrict__ z_scales, GdnConvControlRows control,
    GdnConvControlWindow window, __nv_bfloat16* __restrict__ packed,
    __nv_bfloat16* __restrict__ z_out) {
    constexpr int K          = Shape::kHidden;
    constexpr int QkvRows    = Shape::kConvolution;
    constexpr int Heads      = Shape::kHeads;
    constexpr int QkvBlocks  = QkvRows / 16;
    constexpr int Phases     = K / (32 * 16);
    constexpr int ValuesLane = 16;
    static_assert(K == Phases * 32 * ValuesLane, "the projection K must tile the warp phases");

    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const bool in_z = static_cast<int>(blockIdx.x) >= QkvBlocks;
    // This CTA's first row's index in the operand it reads: qkv rows start at 0, z rows at the
    // value-row base of the fused parent.
    const int local_warp        = in_z ? warp - QkvRows / 2 : warp;
    const std::uint8_t* codes   = in_z ? z_codes : qkv_codes;
    const __nv_bfloat16* scales = in_z ? z_scales : qkv_scales;
    const __nv_bfloat16* control_row =
        Controls ? (warp < Heads ? control.a + static_cast<std::int64_t>(warp) * K
                                 : control.b + static_cast<std::int64_t>(warp - Heads) * K)
                 : nullptr;

    // x-independent preamble: this lane's first row-weight slice and, for the control warps, its
    // control-weight slice. This is the work the programmatic dependency overlaps with the
    // preceding dense block.
    Fp8CodePack<ValuesLane> weights[2];
    Fp8ActivationPack<ValuesLane> control_weight;
    {
        const int k = lane * ValuesLane;
        weights[0] =
            load_fp8_codes<Fp8CodeCache::Default, ValuesLane>(codes + (2 * local_warp) * K + k);
        weights[1] =
            load_fp8_codes<Fp8CodeCache::Default, ValuesLane>(codes + (2 * local_warp + 1) * K + k);
        if constexpr (Controls)
            control_weight = load_fp8_activation_pack<ValuesLane>(control_row + k);
    }

    // The block input is the preceding dense block's output: block every thread on the
    // programmatic dependency, then carry the acquire to the CTA through the barrier.
    if constexpr (Pdl) {
        cudaGridDependencySynchronize();
        if (threadIdx.x == 0) __threadfence();
        __syncthreads();
    }

    float accum[2]{};
    float ctrl{};
#pragma unroll
    for (int phase = 0; phase < Phases; ++phase) {
        const int k = (phase * 32 + lane) * ValuesLane;
        if (phase != 0) {
            weights[0] =
                load_fp8_codes<Fp8CodeCache::Default, ValuesLane>(codes + (2 * local_warp) * K + k);
            weights[1] = load_fp8_codes<Fp8CodeCache::Default, ValuesLane>(
                codes + (2 * local_warp + 1) * K + k);
            if constexpr (Controls)
                control_weight = load_fp8_activation_pack<ValuesLane>(control_row + k);
        }
        const Fp8ActivationPack<ValuesLane> activation =
            load_fp8_activation_pack<ValuesLane>(x + k);
#pragma unroll
        for (int pair = 0; pair < ValuesLane / 2; ++pair) {
            float2 weight[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const std::uint32_t word   = weights[r].words[pair >> 1];
                const std::uint16_t packed = static_cast<std::uint16_t>(word >> ((pair & 1) * 16));
                weight[r]                  = decode_fp8_e4m3x2(packed);
            }
            float2 control_pair;
            if constexpr (Controls)
                control_pair = common::bf16x2_bits_to_float2(control_weight.words[pair]);
            const float2 value = common::bf16x2_bits_to_float2(activation.words[pair]);
#pragma unroll
            for (int r = 0; r < 2; ++r)
                accum[r] = fmaf(value.y, weight[r].y, fmaf(value.x, weight[r].x, accum[r]));
            if constexpr (Controls)
                ctrl = fmaf(value.y, control_pair.y, fmaf(value.x, control_pair.x, ctrl));
        }
    }

    if constexpr (Controls) {
        const float value = common::warp_reduce_sum(ctrl);
        if (lane == 0) {
            // Our boundary: the raw control dot is represented in BF16 before the gate
            // preparation, as the unfused project_control_gating_kernel does.
            const float represented = __bfloat162float(__float2bfloat16_rn(value));
            if (warp < Heads) {
                control.g[warp] = -expf(control.a_log[warp]) *
                                  common::softplus(represented + control.dt_bias[warp]);
            } else {
                control.beta[warp - Heads] = common::sigmoid(represented);
            }
        }
    }

    const __nv_bfloat16* state_read =
        window.states + static_cast<std::int64_t>(*window.source_slot) * window.slot_stride;
    __nv_bfloat16* state_write =
        window.states + static_cast<std::int64_t>(*window.destination_slot) * window.slot_stride;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int local_row = 2 * local_warp + r;
        const float scale   = __bfloat162float(scales[local_row]);
        const float value   = common::warp_reduce_sum(accum[r]) * scale;
        if (lane == 0) {
            if (in_z)
                z_out[local_row] = __float2bfloat16_rn(value);
            else
                gdn_conv_store_row<Shape>(local_row, value, window.weight, state_read, state_write,
                                          packed);
        }
    }
}

// 12288 rows / 16 rows per CTA = 768 CTAs of 256 threads. Warps 0..63 (blocks 0..7) also own one
// control row each: rows 0..31 are the a projection and rows 32..63 the b projection.
template <class Shape, bool Pdl>
__global__ __launch_bounds__(256) void gdn_conv_control_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ qkv_codes,
    const __nv_bfloat16* __restrict__ qkv_scales, const std::uint8_t* __restrict__ z_codes,
    const __nv_bfloat16* __restrict__ z_scales, GdnConvControlRows control,
    GdnConvControlWindow window, __nv_bfloat16* __restrict__ packed,
    __nv_bfloat16* __restrict__ z_out) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    if (control.a != nullptr && blockIdx.x < 8)
        gdn_conv_control_project<Shape, true, Pdl>(x, qkv_codes, qkv_scales, z_codes, z_scales,
                                                   control, window, packed, z_out);
    else
        gdn_conv_control_project<Shape, false, Pdl>(x, qkv_codes, qkv_scales, z_codes, z_scales,
                                                    control, window, packed, z_out);
}

// One launch: the fused projection + convolution + snapshot + control gating for one token.
template <class Shape, bool Pdl = true>
inline void launch_gdn_conv_control(const __nv_bfloat16* x, Fp8A16Operands qkv, Fp8A16Operands z,
                                    GdnConvControlRows control, GdnConvControlWindow window,
                                    __nv_bfloat16* packed, __nv_bfloat16* z_out,
                                    cudaStream_t stream) {
    static_assert(gdn_conv_control_geometry<Shape>);
    constexpr int kBlocks = (Shape::kConvolution + Shape::kValue) / 16;
    if constexpr (Pdl) {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(kBlocks), dim3(256), 0, stream}, gdn_conv_control_kernel<Shape, Pdl>, x,
            qkv.codes, qkv.scales, z.codes, z.scales, control, window, packed, z_out));
    } else {
        gdn_conv_control_kernel<Shape, Pdl><<<kBlocks, 256, 0, stream>>>(
            x, qkv.codes, qkv.scales, z.codes, z.scales, control, window, packed, z_out);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops::detail::flash_next_gdn
