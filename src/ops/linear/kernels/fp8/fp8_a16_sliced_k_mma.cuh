#pragma once
#include "core/pdl.cuh"

#include "ops/common/cuda/pipeline.cuh"

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/quant/fp8.cuh"

// Small-T row-scaled E4M3 weight x BF16 activation Tensor Core mainloop.
//
// A CTA owns sixteen output rows and splits K across compile-time-selected warps. Persistent E4M3
// codes are widened exactly to BF16 MMA operands; the represented BF16 row multiplier is applied
// once to the complete FP32 dot product. The public activation is never quantized. K needs only be
// a multiple of one warp's 64-column tile: when it is not a whole number of K groups, the last
// group stages and multiplies only the tiles inside K, and the warps past it keep their sums.

#include "ops/linear/kernels/fp8/fp8_schedule.cuh"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/kernels/fp8/fp8_operands.h"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {

template <class Schedule, class Output, class Epilogue, class RowPolicy>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void fp8_a16_sliced_k_mma_kernel(
    Fp8A16Operands operands, Output output, Epilogue epilogue, RowPolicy row_policy,
    int token_offset) {
    // The producer side of the programmatic-dependency edge: a dependent launch of this kernel
    // may start once every CTA has reached this point, so an independent successor (another
    // projection reading the same activation, or the next consumer) overlaps this kernel's
    // weight stream instead of waiting for its completion. The trigger orders nothing: a
    // dependent that reads this kernel's output still calls cudaGridDependencySynchronize.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const auto* __restrict__ x            = operands.x;
    const auto* __restrict__ weight_codes = operands.codes;
    const auto* __restrict__ row_scales   = operands.scales;
    const int kHidden                     = Schedule::kStaticK ? Schedule::kStaticK : operands.k;
    constexpr int ActiveTokens =
        Schedule::kTokenCapacity ? Schedule::kTokenCapacity : Schedule::kBlockTokens;
    constexpr bool MaskedColumns = !Schedule::kExactTokens;
    constexpr int kTileK         = Schedule::kTileKPerWarp;
    constexpr int kWarps         = Schedule::kKWarps;
    constexpr int kBlockRows     = Schedule::kBlockRows;
    constexpr int kBlockK        = Schedule::kBlockK;
    const int kGroups            = (kHidden + kBlockK - 1) / kBlockK;
    constexpr int kBlockTokens   = Schedule::kBlockTokens;
    constexpr int kTokenMmas     = kBlockTokens / 8;
    static_assert(ActiveTokens >= 1 && ActiveTokens <= kBlockTokens);
    static_assert((kWarps & 1) == 0);
    constexpr unsigned kMask = 0xffffffffU;

    union SharedStorage {
        struct {
            std::uint8_t codes[Schedule::kStages][kBlockRows][kBlockK];
            __nv_bfloat16 activations[Schedule::kStages][kWarps][kBlockTokens * kTileK];
        } staging;

        float partial[kWarps * kTokenMmas * 32 * 4];
    };

    static_assert(sizeof(SharedStorage) == Schedule::kSharedBytes);
    auto& shared =
        *reinterpret_cast<SharedStorage*>(common::shared_storage<Schedule::kSharedBytes>());
    auto& code_shared = shared.staging.codes;
    auto& x_shared    = shared.staging.activations;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int row0 = static_cast<int>(blockIdx.x) * (kBlockRows / (RowPolicy::kPaired ? 2 : 1));
    const int token_begin = token_offset + static_cast<int>(blockIdx.y) * ActiveTokens;
    const int live_columns =
        MaskedColumns ? min(ActiveTokens, operands.tokens - token_begin) : ActiveTokens;

    const auto stage_activation = [&](int stage, int group_k0) {
        if (group_k0 + warp * kTileK >= kHidden) return;
        constexpr auto kActivationCache = Schedule::kActivationCache;
        constexpr bool kPadded     = Schedule::kActivationStage == Fp8ActivationStage::PaddedZero;
        constexpr int kStageTokens = kPadded ? kBlockTokens : ActiveTokens;
        constexpr int kItems       = kStageTokens * (kTileK / 8);
        for (int item = lane; item < kItems; item += 32) {
            const int token = item / (kTileK / 8);
            const int k8    = item - token * (kTileK / 8);
            auto* destination =
                &x_shared[stage][warp][token * kTileK + common::swizzle_xor_64(token, k8 * 8)];
            if constexpr (!MaskedColumns && (!kPadded || ActiveTokens == kBlockTokens)) {
                common::cp_async<16, kActivationCache>(
                    destination, x + static_cast<std::int64_t>(token_begin + token) * kHidden +
                                     group_k0 + warp * kTileK + k8 * 8);
            } else {
                const int source_token = token < live_columns ? token : 0;
                common::cp_async_zfill<16, kActivationCache>(
                    destination,
                    x + static_cast<std::int64_t>(token_begin + source_token) * kHidden + group_k0 +
                        warp * kTileK + k8 * 8,
                    token < live_columns ? 16 : 0);
            }
        }
    };

    const std::uint8_t* cta_codes = weight_codes;
    if constexpr (requires { row_policy.code_cta_base(row0); }) {
        cta_codes = row_policy.code_cta_base(row0);
    }
    const auto stage_codes = [&](int stage, int group_k0) {
        constexpr auto kWeightCache = Schedule::kWeightCache;
        const int group_chunks      = min(kBlockK, kHidden - group_k0) / 16;
#pragma unroll
        for (int row_item = 0; row_item < Schedule::kRowsPerLoaderWarp; ++row_item) {
            const int row = warp * Schedule::kRowsPerLoaderWarp + row_item;
            const std::uint8_t* row_codes;
            if constexpr (requires { row_policy.code_cta_base(row0); }) {
                row_codes = cta_codes + static_cast<std::int64_t>(row) * kHidden;
            } else {
                const int weight_row = row_policy.weight_row(row0, row, operands.rows);
                row_codes = weight_codes + static_cast<std::int64_t>(weight_row) * kHidden;
            }
            for (int chunk = lane; chunk < group_chunks; chunk += 32) {
                const int swizzled_chunk = chunk ^ (row & 7);
                common::cp_async<16, kWeightCache>(&code_shared[stage][row][swizzled_chunk * 16],
                                                   row_codes + group_k0 + chunk * 16);
            }
        }
    };

    const int b_row                   = lane & 7;
    const int b_k_offset              = ((lane >> 3) & 1) << 3;
    const int warp_k0                 = warp * kTileK;
    float accumulators[kTokenMmas][4] = {};

#pragma unroll
    for (int stage = 0; stage < Schedule::kStages; ++stage) {
        if (stage < kGroups) {
            stage_codes(stage, stage * kBlockK);
            stage_activation(stage, stage * kBlockK);
            common::cp_commit();
        }
    }
#pragma unroll
    for (int group_index = 0; group_index < kGroups; ++group_index) {
        const int stage = group_index % Schedule::kStages;
        if (group_index + Schedule::kStages - 1 < kGroups)
            common::cp_wait<Schedule::kStages - 1>();
        else
            common::cp_wait<0>();
        __syncthreads();
        const bool warp_in_k = group_index * kBlockK + warp_k0 < kHidden;
        if (warp_in_k) {
#pragma unroll
            for (int k_step = 0; k_step < kTileK / 16; ++k_step) {
                const int code_col        = k_step * 16 + lid * 2;
                const auto load_code_pair = [&](int row, int col) {
                    const int chunk  = (warp_k0 + col) >> 4;
                    const int offset = (chunk ^ (row & 7)) * 16 + (col & 15);
                    return static_cast<unsigned>(
                        *reinterpret_cast<const std::uint16_t*>(&code_shared[stage][row][offset]));
                };
                const unsigned a0 =
                    common::fp8_e4m3x2_to_bf16x2_bits(load_code_pair(gid, code_col));
                const unsigned a1 =
                    common::fp8_e4m3x2_to_bf16x2_bits(load_code_pair(gid + 8, code_col));
                const unsigned a2 =
                    common::fp8_e4m3x2_to_bf16x2_bits(load_code_pair(gid, code_col + 8));
                const unsigned a3 =
                    common::fp8_e4m3x2_to_bf16x2_bits(load_code_pair(gid + 8, code_col + 8));
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    unsigned b0;
                    unsigned b1;
                    const int row = token_mma * 8 + b_row;
                    common::ldmatrix_x2(
                        b0, b1,
                        common::smem_addr(
                            &x_shared[stage][warp]
                                     [row * kTileK +
                                      common::swizzle_xor_64(row, k_step * 16 + b_k_offset)]));
                    common::mma_bf16(accumulators[token_mma][0], accumulators[token_mma][1],
                                     accumulators[token_mma][2], accumulators[token_mma][3], a0, a1,
                                     a2, a3, b0, b1);
                }
            }
        }

        __syncthreads();
        const int next = group_index + Schedule::kStages;
        if (next < kGroups) {
            stage_codes(stage, next * kBlockK);
            stage_activation(stage, next * kBlockK);
            common::cp_commit();
        }
    }

    __syncthreads();
    auto* partial = shared.partial;
    if ((warp & 1) != 0) {
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            common::store_vec(partial + ((warp * kTokenMmas + token_mma) * 32 + lane) * 4,
                              make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                          accumulators[token_mma][2], accumulators[token_mma][3]));
        }
    }
    __syncthreads();

    if ((warp & 1) == 0) {
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            const float4 partner = common::load_vec<float4>(
                partial + (((warp + 1) * kTokenMmas + token_mma) * 32 + lane) * 4);
            accumulators[token_mma][0] += partner.x;
            accumulators[token_mma][1] += partner.y;
            accumulators[token_mma][2] += partner.z;
            accumulators[token_mma][3] += partner.w;
            if (warp != 0) {
                common::store_vec(
                    partial + ((warp * kTokenMmas + token_mma) * 32 + lane) * 4,
                    make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                accumulators[token_mma][2], accumulators[token_mma][3]));
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
        const auto destination =
            linear_output_tile<kBlockRows / (RowPolicy::kPaired ? 2 : 1)>(output, row0);
        unsigned lane_scale = 0;
        if (lid < 2) {
            const int scale_row = row_policy.weight_row(row0, gid + lid * 8, operands.rows);
            if constexpr (requires { row_policy.scale_cta_base(row0); }) {
                lane_scale = static_cast<unsigned>(reinterpret_cast<const std::uint16_t*>(
                    row_policy.scale_cta_base(row0))[scale_row - row0]);
            } else {
                lane_scale = static_cast<unsigned>(
                    reinterpret_cast<const std::uint16_t*>(row_scales)[scale_row]);
            }
        }
        const unsigned top_scale_bits    = __shfl_sync(kMask, lane_scale, lane & ~3);
        const unsigned bottom_scale_bits = __shfl_sync(kMask, lane_scale, (lane & ~3) + 1);
        const float top_scale =
            __bfloat162float(__ushort_as_bfloat16(static_cast<std::uint16_t>(top_scale_bits)));
        const float bottom_scale =
            __bfloat162float(__ushort_as_bfloat16(static_cast<std::uint16_t>(bottom_scale_bits)));

#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            float4 sum = make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                     accumulators[token_mma][2], accumulators[token_mma][3]);
#pragma unroll
            for (int split = 2; split < kWarps; split += 2) {
                const float4 value = common::load_vec<float4>(
                    partial + ((split * kTokenMmas + token_mma) * 32 + lane) * 4);
                sum.x += value.x;
                sum.y += value.y;
                sum.z += value.z;
                sum.w += value.w;
            }
            const int local_token = token_mma * 8 + 2 * lid;
            const int token0      = token_begin + local_token;
            if constexpr (fp8_stream_quad_rows<RowPolicy>) {
                // MOVED HERE from ops/linear/fp8/fp8_a16_sliced_k_mma.cuh with the fp8 tree merge.
                // Lane gid holds streams gid/4 and gid/4 + 2 of position gid % 4; lane ^ 16
                // (gid ^ 4) holds the other two. Both exchange, then the low half finishes
                // token0 and the high half token0 + 1, each with all four streams in order.
                const float own[4]{sum.x * top_scale, sum.y * top_scale, sum.z * bottom_scale,
                                   sum.w * bottom_scale};
                float other[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) other[i] = __shfl_xor_sync(kMask, own[i], 16);
                // Low lanes hold streams 0 and 2, high lanes streams 1 and 3.
                const bool low   = gid < 4;
                const int column = low ? 0 : 1;
                const float streams[4]{low ? own[0] : other[1], low ? other[0] : own[1],
                                       low ? own[2] : other[3], low ? other[2] : own[3]};
                if (local_token + column < live_columns)
                    epilogue.mix_streams((row0 >> 2) + (gid & 3), token0 + column, streams);
            } else {
                const int row_a = row_policy.weight_row(row0, gid, operands.rows);
                const int row_b = row_policy.weight_row(row0, gid + 8, operands.rows);
                if constexpr (RowPolicy::kPaired) {
                    if (local_token < live_columns)
                        epilogue.apply_pair(destination, row_a, token0, sum.x * top_scale,
                                            sum.z * bottom_scale);
                    if (local_token + 1 < live_columns)
                        epilogue.apply_pair(destination, row_a, token0 + 1, sum.y * top_scale,
                                            sum.w * bottom_scale);
                } else {
                    if (local_token < live_columns) {
                        destination.store(row_a, token0,
                                          epilogue.apply(row_a, token0, sum.x * top_scale));
                        destination.store(row_b, token0,
                                          epilogue.apply(row_b, token0, sum.z * bottom_scale));
                    }
                    if (local_token + 1 < live_columns) {
                        destination.store(row_a, token0 + 1,
                                          epilogue.apply(row_a, token0 + 1, sum.y * top_scale));
                        destination.store(row_b, token0 + 1,
                                          epilogue.apply(row_b, token0 + 1, sum.w * bottom_scale));
                    }
                }
            }
        }
    }
    // An epilogue may finish per-token work once per token tile, in the tile's first row CTA.
    if constexpr (requires(const Epilogue& e) { e.finish_cta(0, 0, 0); }) {
        if (blockIdx.x == 0) epilogue.finish_cta(token_begin, live_columns, tid);
    }
}

} // namespace ninfer::ops::detail
