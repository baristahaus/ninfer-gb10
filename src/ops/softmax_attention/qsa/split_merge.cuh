#pragma once

// Merge of the split-attention partials into the attention output (stage 1 of the non-MoE
// port: the official's `sparse_gqa_dimension_merge_kernel` schedule,
// `qsa/sparse_gqa/rtx5090/merge.cuh`).
//
// The partial layout is unchanged: the split kernel writes one `kHeadDim`-wide numerator row
// and the (maximum, denominator) pair per (head, token, split), and this kernel combines the
// splits. What changes is how. The previous kernel gave each warp one head, each lane 8 of the
// 256 features, and made every thread walk all `num_splits` splits serially, on a 4-block grid
// (one block per four heads): 20.7 us of latency for a 1 MB reduction. This kernel gives every
// (token, head, 64-feature slice) its own 128-thread block. Warp 0 computes the split weights
// lane-strided (32 splits per pass instead of 64 serial steps); all four warps accumulate a
// strided subset of the splits (8 accumulators per row); a pairwise lane exchange and then
// three cross-warp adds finish the row.
//
// Numerics: the only change is the fp32 addition tree over the splits instead of one serial
// accumulation. The maximum is a tree of `fmaxf` (exact, so bit-identical), the split-weight
// expression is unchanged, and the final normalisation keeps the correctly rounded division
// rather than the official's `__frcp_rn` multiply, so the epilogue is bit-identical for a
// given numerator. `plan/evidence/nonmoe-port-scope.md` §5.1 prices the tree at ~1e-7
// relative; `tests/ops/softmax_attention/qsa/test_qsa_split_merge.cu` is the oracle, and it
// instantiates both kernels with an FP32 output to measure that delta directly.
//
// `Out` is `__nv_bfloat16` for the op and `float` for the oracle's magnitude measurement; the
// two kernels are otherwise the same code.

#include "ops/common/math.cuh"
#include "ops/common/cuda/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops {

inline constexpr int kSplitMergeHeadDim    = 256;
inline constexpr int kSplitMergeSliceWidth = 64;
inline constexpr int kSplitMergeSlices     = kSplitMergeHeadDim / kSplitMergeSliceWidth;
inline constexpr int kSplitMergeWarps      = 4;
inline constexpr int kSplitMergeThreads    = kSplitMergeWarps * 32;
// 16 lanes hold one 64-feature slice at four features per lane, so a block carries
// 4 warps * 32 lanes / 16 lanes = 8 concurrent split accumulators.
inline constexpr int kSplitMergeLanes       = kSplitMergeSliceWidth / 4;
inline constexpr int kSplitMergeSplitStride = kSplitMergeThreads / kSplitMergeLanes;
inline constexpr int kSplitMergeMaxSplits   = 64;

// `G::kQueryHeads` is the only geometry fact the merge needs.
template <class G>
__device__ __forceinline__ std::int64_t split_merge_stats_offset(int head, int token, int tokens,
                                                                int split) {
    return head + static_cast<std::int64_t>(G::kQueryHeads) *
                      (token + static_cast<std::int64_t>(tokens) * split);
}

template <class Out>
__device__ __forceinline__ void split_merge_store(Out* row, const float* values) {
    if constexpr (std::is_same_v<Out, float>) {
        *reinterpret_cast<float4*>(row) =
            make_float4(values[0], values[1], values[2], values[3]);
    } else {
        *reinterpret_cast<uint2*>(row) =
            make_uint2(pack_bf16x2(values[0], values[1]), pack_bf16x2(values[2], values[3]));
    }
}

template <class Out>
__device__ __forceinline__ void split_merge_store_zero(Out* row) {
    if constexpr (std::is_same_v<Out, float>) {
        *reinterpret_cast<float4*>(row) = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    } else {
        *reinterpret_cast<uint2*>(row) = make_uint2(0U, 0U);
    }
}

// Split weights for one (head, token) row: lane-strided maximum, then lane-strided weight and
// denominator. `kLog2E` keeps this file's natural-log maximum convention: the split kernel
// stores `maximum` in nats, while the official's merge is in log2 because its split kernel
// scales the scores by log2(e) first.
__device__ __forceinline__ void split_merge_weights(const float* partial_maximum,
                                                    const float* partial_denominator,
                                                    std::int64_t row0, std::int64_t stride,
                                                    int num_splits, float* weights,
                                                    float& denominator) {
    constexpr float kLog2E = 1.4426950408889634F;
    const int lane         = static_cast<int>(threadIdx.x) & 31;
    float maximum          = -INFINITY;
    for (int split = lane; split < num_splits; split += 32) {
        maximum = fmaxf(maximum, partial_maximum[row0 + split * stride]);
    }
    maximum   = common::warp_max(maximum);
    float sum = 0.0F;
    for (int split = lane; split < num_splits; split += 32) {
        const auto row                = row0 + split * stride;
        const float split_denominator = partial_denominator[row];
        // A split with no contributing key carries weight exactly zero. Guarding the
        // exponential also keeps an all-empty row (maximum -inf) from producing a NaN weight.
        const float weight =
            split_denominator == 0.0F
                ? 0.0F
                : exp2_approx(__fmaf_rn(partial_maximum[row], kLog2E, -maximum * kLog2E));
        weights[split] = weight;
        sum += weight * split_denominator;
    }
    sum = common::warp_sum(sum);
    if (lane == 0) { denominator = sum; }
}

template <class G, class Out>
__global__ void merge_selected_attention_splits_kernel(
    const float* __restrict__ partial_maximum,
    const float* __restrict__ partial_denominator,
    const float* __restrict__ partial_numerator, const int* __restrict__ valid_columns, int width,
    int tokens, Out* __restrict__ output, int num_splits) {
    // blockIdx.x = (token * heads + head) * slices + slice, so the four slices of one row are
    // adjacent blocks and every block writes a distinct 64-feature run of that row.
    const int group   = static_cast<int>(blockIdx.x) / kSplitMergeSlices;
    const int slice   = static_cast<int>(blockIdx.x) % kSplitMergeSlices;
    const int head    = group % G::kQueryHeads;
    const int token   = group / G::kQueryHeads;
    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int column  = token - (token / width) * width;
    const int feature = slice * kSplitMergeSliceWidth + (lane % kSplitMergeLanes) * 4;
    Out* row =
        output + kSplitMergeHeadDim * (head + static_cast<std::int64_t>(G::kQueryHeads) * token) +
        feature;
    if (column >= valid_columns[token / width]) {
        if (warp == 0 && lane < kSplitMergeLanes) { split_merge_store_zero(row); }
        return;
    }
    const std::int64_t row0   = split_merge_stats_offset<G>(head, token, tokens, 0);
    const std::int64_t stride = static_cast<std::int64_t>(G::kQueryHeads) * tokens;
    __shared__ float weights[kSplitMergeMaxSplits];
    __shared__ float denominator;
    if (warp == 0) {
        split_merge_weights(partial_maximum, partial_denominator, row0, stride, num_splits,
                            weights, denominator);
    }
    __syncthreads();
    float values[4]{};
    for (int split = static_cast<int>(threadIdx.x) / kSplitMergeLanes; split < num_splits;
         split += kSplitMergeSplitStride) {
        const float weight     = weights[split];
        const float4 numerator = *reinterpret_cast<const float4*>(
            partial_numerator + kSplitMergeHeadDim * (row0 + split * stride) + feature);
        values[0] += weight * numerator.x;
        values[1] += weight * numerator.y;
        values[2] += weight * numerator.z;
        values[3] += weight * numerator.w;
    }
    // Lanes 0-15 and 16-31 of a warp hold the same four features under different split
    // subsets; the pairwise exchange joins them, then the four warps join through shared
    // memory.
    __shared__ float warp_values[kSplitMergeWarps][kSplitMergeLanes][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        values[j] += __shfl_xor_sync(0xffffffffU, values[j], kSplitMergeLanes);
        if (lane < kSplitMergeLanes) { warp_values[warp][lane][j] = values[j]; }
    }
    __syncthreads();
    if (warp != 0 || lane >= kSplitMergeLanes) { return; }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int w = 1; w < kSplitMergeWarps; ++w) { values[j] += warp_values[w][lane][j]; }
        values[j] /= denominator;
    }
    split_merge_store(row, values);
}

// Reference implementation: the serial accumulation this port replaced. Kept as the oracle's
// baseline — the op never launches it.
template <class G, class Out>
__global__ void reduce_selected_attention_splits_serial_kernel(
    const float* partial_maximum, const float* partial_denominator, const float* partial_numerator,
    const int* valid_columns, int width, int tokens, Out* output, int num_splits,
    int heads_per_block) {
    constexpr float kLog2E = 1.4426950408889634F;
    const int head_group   = static_cast<int>(blockIdx.x);
    const int head         = head_group * heads_per_block + (static_cast<int>(threadIdx.x) >> 5);
    const int token        = static_cast<int>(blockIdx.y);
    const int lane_id      = static_cast<int>(threadIdx.x) & 31;
    const int batch_lane   = token / width;
    const int column       = token - batch_lane * width;
    if (column >= valid_columns[batch_lane]) {
#pragma unroll
        for (int item = 0; item < 8; ++item) {
            Out& destination =
                output[lane_id + 32 * item +
                       kSplitMergeHeadDim *
                           (head + static_cast<std::int64_t>(G::kQueryHeads) * token)];
            if constexpr (std::is_same_v<Out, float>) {
                destination = 0.0F;
            } else {
                destination = __float2bfloat16_rn(0.0F);
            }
        }
        return;
    }
    float maximum = -INFINITY;
#pragma unroll
    for (int split = 0; split < num_splits; ++split) {
        maximum = fmaxf(
            maximum, partial_maximum[split_merge_stats_offset<G>(head, token, tokens, split)]);
    }
    float denominator  = 0.0F;
    float numerator[8] = {};
#pragma unroll
    for (int split = 0; split < num_splits; ++split) {
        const auto stats_offset       = split_merge_stats_offset<G>(head, token, tokens, split);
        const float split_denominator = partial_denominator[stats_offset];
        if (split_denominator == 0.0F) { continue; }
        const float scale =
            exp2_approx(__fmaf_rn(partial_maximum[stats_offset], kLog2E, -maximum * kLog2E));
        denominator += split_denominator * scale;
        const auto numerator_base = kSplitMergeHeadDim * stats_offset;
#pragma unroll
        for (int item = 0; item < 8; ++item) {
            numerator[item] += partial_numerator[numerator_base + lane_id + 32 * item] * scale;
        }
    }
    const auto row = head + static_cast<std::int64_t>(G::kQueryHeads) * token;
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const float value = numerator[item] / denominator;
        if constexpr (std::is_same_v<Out, float>) {
            output[lane_id + 32 * item + kSplitMergeHeadDim * row] = value;
        } else {
            output[lane_id + 32 * item + kSplitMergeHeadDim * row] =
                __float2bfloat16_rn(value);
        }
    }
}

template <class G, class Out>
void launch_merge_selected_attention_splits(const float* partial_maximum,
                                            const float* partial_denominator,
                                            const float* partial_numerator,
                                            const int* valid_columns, int width, int tokens,
                                            Out* output, int num_splits, cudaStream_t stream) {
    if (num_splits < 1 || num_splits > kSplitMergeMaxSplits) {
        throw std::invalid_argument("QSA split merge: split count out of range");
    }
    merge_selected_attention_splits_kernel<G, Out>
        <<<dim3(tokens * G::kQueryHeads * kSplitMergeSlices), kSplitMergeThreads, 0, stream>>>(
            partial_maximum, partial_denominator, partial_numerator, valid_columns, width, tokens,
            output, num_splits);
}

} // namespace ninfer::ops
