#pragma once

// QSA decode prepare: the individual norm/rope/append/index kernels and one fused launch that
// runs the whole block for one token. The fused kernel calls the same device functions as the
// individual kernels, so its outputs are bitwise the individual launches' outputs.

#include "core/pdl.cuh"
#include "ops/kv_cache/fp8_e4m3_row_codec.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/normalization/rmsnorm/kernel/epilogue.cuh"
#include "ops/rope/kernels/rotate.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail::qsa_prepare {

constexpr int kHeadDim    = 256;
constexpr int kIndexDim   = 128;
constexpr int kIndexHeads = 4;
constexpr int kRatio      = 4;
constexpr float kTheta    = 1.0e7F;

template <class G>
struct FlashQsaKVGeometry {
    static constexpr int KVHeads = G::kKvHeads;
};

__device__ float block_sum(float value, float* partial) {
    for (int offset = 16; offset != 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffU, value, offset);
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) { partial[warp] = value; }
    __syncthreads();
    if (warp == 0) {
        value = lane < static_cast<int>(blockDim.x) / 32 ? partial[lane] : 0.0F;
        for (int offset = 16; offset != 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffffU, value, offset);
        }
        if (lane == 0) { partial[0] = value; }
    }
    __syncthreads();
    return partial[0];
}

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset != 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffU, value, offset);
    }
    return value;
}

__device__ int physical_page(const int* tables, int logical_pages, int table_row, int position) {
    return tables[position / kPagedKVPageSize + logical_pages * table_row];
}

// One index-query head: RMSNorm over the 128-wide row, then the axial rope on its first 64
// values. One thread per element; the reduction is the block-wide four-warp sum.
__device__ __forceinline__ void prepare_index_query_head(const __nv_bfloat16* projected,
                                                         const __nv_bfloat16* norm_weight,
                                                         const int* positions, int tokens, int head,
                                                         int token, __nv_bfloat16* output,
                                                         float* values, float* partial) {
    const int d = static_cast<int>(threadIdx.x);
    const std::int64_t base =
        static_cast<std::int64_t>(token) * kIndexHeads * kIndexDim + head * kIndexDim;
    const float x      = __bfloat162float(projected[base + d]);
    const float square = block_sum(x * x, partial);
    const float normalized =
        x * rsqrtf(square / kIndexDim + 1.0e-6F) * (1.0F + __bfloat162float(norm_weight[d]));
    values[d] = normalized;
    __syncthreads();
    float result = normalized;
    if (d < 64) {
        const int pair     = d & 31;
        const int other    = d < 32 ? d + 32 : d - 32;
        const int axis     = pair % 3;
        const float angle  = static_cast<float>(positions[token + tokens * axis]) *
                             powf(kTheta, -2.0F * pair / 64.0F);
        const float first  = d < 32 ? values[d] : values[other];
        const float second = d < 32 ? values[other] : values[d];
        result             = d < 32 ? first * cosf(angle) - second * sinf(angle)
                                    : second * cosf(angle) + first * sinf(angle);
    }
    output[base + d] = __float2bfloat16_rn(result);
}

__global__ void prepare_index_query_kernel(const __nv_bfloat16* projected,
                                           const __nv_bfloat16* norm_weight, const int* positions,
                                           int tokens, __nv_bfloat16* output) {
    __shared__ float partial[4];
    __shared__ float values[kIndexDim];
    prepare_index_query_head(projected, norm_weight, positions, tokens,
                             static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), output,
                             values, partial);
}

__global__ void hadamard_rows_kernel(__nv_bfloat16* rows, int row_count) {
    const int row  = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (row >= row_count || lane >= 32) { return; }
    float values[8];
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        values[item] =
            __bfloat162float(rows[static_cast<std::int64_t>(row) * kHeadDim + lane + 32 * item]);
    }
    normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        rows[static_cast<std::int64_t>(row) * kHeadDim + lane + 32 * item] =
            __float2bfloat16_rn(values[item]);
    }
}

// Appends one KV head's K/V rows to the paged cache (one warp per head).
template <class G>
__device__ __forceinline__ void
append_kv_head(const __nv_bfloat16* key, const __nv_bfloat16* value, const int* cache_positions,
               const int* valid_columns, const int* table_rows, int width, int batch,
               int logical_pages, const int* tables, std::uint8_t* key_pages,
               std::uint8_t* value_pages, __half* key_scales, __half* value_scales, int token,
               int kv_head, int lane) {
    const int lane_index = token / width;
    const int column     = token - lane_index * width;
    if (lane_index >= batch || column >= valid_columns[lane_index]) { return; }
    const int position    = cache_positions[token];
    const int page        = physical_page(tables, logical_pages, table_rows[lane_index], position);
    const int page_offset = position % kPagedKVPageSize;
    kv_cache_append_full_fp8_row<FlashQsaKVGeometry<G>>(key, value, key_pages, value_pages,
                                                        key_scales, value_scales, token, kv_head,
                                                        page, page_offset, lane);
}

// Appends the raw index key and the three rope positions (thread mapping is the caller's).
__device__ __forceinline__ void
append_raw_index(const __nv_bfloat16* raw_index_key, const int* cache_positions,
                 const int* rope_positions, const int* valid_columns, const int* table_rows,
                 int width, int batch, int logical_pages, const int* tables,
                 __nv_bfloat16* raw_pages, int* position_pages, int token, int thread,
                 int threads) {
    const int lane_index = token / width;
    const int column     = token - lane_index * width;
    if (lane_index >= batch || column >= valid_columns[lane_index]) { return; }
    const int position    = cache_positions[token];
    const int page        = physical_page(tables, logical_pages, table_rows[lane_index], position);
    const int page_offset = position % kPagedKVPageSize;
    for (int d = thread; d < kIndexDim; d += threads) {
        raw_pages[d +
                  static_cast<std::int64_t>(kIndexDim) * (page_offset + kPagedKVPageSize * page)] =
            raw_index_key[d + static_cast<std::int64_t>(kIndexDim) * token];
    }
    if (thread < 3) {
        position_pages[thread + 3LL * (page_offset + kPagedKVPageSize * page)] =
            rope_positions[token + static_cast<std::int64_t>(width * batch) * thread];
    }
}

template <class G>
__global__ void
append_cache_fp8_kernel(const __nv_bfloat16* key, const __nv_bfloat16* value,
                        const __nv_bfloat16* raw_index_key, const int* cache_positions,
                        const int* rope_positions, const int* valid_columns, const int* table_rows,
                        int width, int batch, int logical_pages, const int* tables,
                        std::uint8_t* key_pages, std::uint8_t* value_pages, __half* key_scales,
                        __half* value_scales, __nv_bfloat16* raw_pages, int* position_pages) {
    const int token = static_cast<int>(blockIdx.x);
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    if (warp < G::kKvHeads) {
        append_kv_head<G>(key, value, cache_positions, valid_columns, table_rows, width, batch,
                          logical_pages, tables, key_pages, value_pages, key_scales, value_scales,
                          token, warp, lane);
    }
    append_raw_index(raw_index_key, cache_positions, rope_positions, valid_columns, table_rows,
                     width, batch, logical_pages, tables, raw_pages, position_pages, token,
                     static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
}

// Pools the four raw index keys of a completed group, normalizes and ropes the pooled row, and
// writes it over the group's last raw page. `current_raw` is the current token's index-key row
// when the group's last member is this token (the fused launch reads the projection instead of
// the page the same launch is writing); pass nullptr for the standalone kernel.
__device__ __forceinline__ void
compress_index_group(__nv_bfloat16* raw_pages, const int* position_pages,
                     const __nv_bfloat16* key_norm, const int* cache_positions,
                     const int* valid_columns, const int* table_rows, int width, int batch,
                     int logical_pages, const int* tables, int token,
                     const __nv_bfloat16* current_raw, float* values, float* partial) {
    const int batch_lane = token / width;
    const int column     = token - batch_lane * width;
    if (batch_lane >= batch || column >= valid_columns[batch_lane]) { return; }
    const int end_position = cache_positions[token];
    if ((end_position & (kRatio - 1)) != kRatio - 1) { return; }
    const int d              = static_cast<int>(threadIdx.x);
    const int first_position = end_position - (kRatio - 1);
    const int table_row      = table_rows[batch_lane];
    float pooled             = 0.0F;
#pragma unroll
    for (int member = 0; member < kRatio; ++member) {
        const int position = first_position + member;
        if (current_raw != nullptr && position == end_position) {
            pooled += __bfloat162float(current_raw[d]);
            continue;
        }
        const int page = physical_page(tables, logical_pages, table_row, position);
        pooled += __bfloat162float(
            raw_pages[d + static_cast<std::int64_t>(kIndexDim) *
                              (position % kPagedKVPageSize + kPagedKVPageSize * page)]);
    }
    pooled             = __bfloat162float(__float2bfloat16_rn(pooled * 0.25F));
    const float square = block_sum(pooled * pooled, partial);
    pooled *= rsqrtf(square / kIndexDim + 1.0e-6F) * (1.0F + __bfloat162float(key_norm[d]));
    values[d] = pooled;
    __syncthreads();
    if (d < 64) {
        const int pair          = d & 31;
        const int other         = d < 32 ? d + 32 : d - 32;
        const int page          = physical_page(tables, logical_pages, table_row, first_position);
        const int axis          = pair % 3;
        const int rope_position = position_pages[axis + 3LL * (first_position % kPagedKVPageSize +
                                                               kPagedKVPageSize * page)];
        const float angle  = static_cast<float>(rope_position) * powf(kTheta, -2.0F * pair / 64.0F);
        const float first  = d < 32 ? values[d] : values[other];
        const float second = d < 32 ? values[other] : values[d];
        pooled             = d < 32 ? first * cosf(angle) - second * sinf(angle)
                                    : second * cosf(angle) + first * sinf(angle);
    }
    const int page = physical_page(tables, logical_pages, table_row, end_position);
    raw_pages[d + static_cast<std::int64_t>(kIndexDim) *
                      (end_position % kPagedKVPageSize + kPagedKVPageSize * page)] =
        __float2bfloat16_rn(pooled);
}

__global__ void compress_index_groups_kernel(__nv_bfloat16* raw_pages, const int* position_pages,
                                             const __nv_bfloat16* key_norm,
                                             const int* cache_positions, const int* valid_columns,
                                             const int* table_rows, int width, int batch,
                                             int logical_pages, const int* tables) {
    __shared__ float partial[4];
    __shared__ float values[kIndexDim];
    compress_index_group(raw_pages, position_pages, key_norm, cache_positions, valid_columns,
                         table_rows, width, batch, logical_pages, tables,
                         static_cast<int>(blockIdx.x), nullptr, values, partial);
}

// One RMSNorm+rope head of the query (with the follow-on Hadamard rotation) or the key. The
// arithmetic, the per-lane pair mapping and the warp reduction are the rmsnorm warp kernel's and
// the rope fixed kernel's; the norm's bf16 output is staged in shared memory instead of global
// because nothing else reads it.
template <bool Query, int Heads>
__device__ __forceinline__ void
prepare_norm_rope_head(const __nv_bfloat16* projected, const __nv_bfloat16* norm_weight,
                       const int* positions, int token, int head, __nv_bfloat16* out,
                       __nv_bfloat162* staged, float* cosine, float* sine) {
    constexpr int pairs = kHeadDim / 2;
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const auto* x2      = reinterpret_cast<const __nv_bfloat162*>(projected) +
                          (static_cast<std::int64_t>(token) * Heads + head) * pairs;
    const auto* w2      = reinterpret_cast<const __nv_bfloat162*>(norm_weight);
    __nv_bfloat162 values[4], weights[4];
    float sum = 0.0F;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int pair  = lane + k * 32;
        values[k]       = x2[pair];
        weights[k]      = w2[pair];
        const float2 xf = __bfloat1622float2(values[k]);
        sum += xf.x * xf.x + xf.y * xf.y;
    }
    sum       = common::warp_reduce_sum(sum);
    float inv = lane == 0 ? rsqrtf(sum / static_cast<float>(kHeadDim) + 1.0e-6F) : 0.0F;
    inv       = __shfl_sync(0xffffffffU, inv, 0);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int pair  = lane + k * 32;
        const float2 xf = __bfloat1622float2(values[k]);
        const float2 wf = __bfloat1622float2(weights[k]);
        staged[pair]    = __floats2bfloat162_rn(
            rmsnorm::apply_epilogue<rmsnorm::Epilogue::Offset>(xf.x, inv, wf.x, 0.0F),
            rmsnorm::apply_epilogue<rmsnorm::Epilogue::Offset>(xf.y, inv, wf.y, 0.0F));
    }
    __syncwarp();
    if (lane < 32) {
        fixed_sincos<RopeKernelMode::D256R64>(positions, 1, token, lane, &sine[lane], &cosine[lane],
                                              RopeYarnDevice{});
    }
    __syncwarp();
    float c0 = 0.0F, c1 = 0.0F, s0 = 0.0F, s1 = 0.0F;
    if (lane < 16) {
        const int pair = lane * 2;
        c0             = cosine[pair];
        c1             = cosine[pair + 1];
        s0             = sine[pair];
        s1             = sine[pair + 1];
    }
    apply_rope_head<kHeadDim, 32>(reinterpret_cast<__nv_bfloat16*>(staged), 0, 0, 0, lane, c0, c1,
                                  s0, s1);
    __syncwarp();
    if constexpr (Query) {
        float hadamard[8];
#pragma unroll
        for (int item = 0; item < 8; ++item) {
            hadamard[item] =
                __bfloat162float(reinterpret_cast<__nv_bfloat16*>(staged)[lane + 32 * item]);
        }
        normalized_hadamard_d256_inplace(hadamard, lane);
#pragma unroll
        for (int item = 0; item < 8; ++item) {
            out[lane + 32 * item] = __float2bfloat16_rn(hadamard[item]);
        }
    } else {
#pragma unroll
        for (int item = 0; item < 8; ++item) {
            out[lane + 32 * item] = reinterpret_cast<__nv_bfloat16*>(staged)[lane + 32 * item];
        }
    }
}

// The fused decode prepare. Grid: (q_blocks + 1 + kIndexHeads, tokens), block 128.
//   q_blocks        blocks of four query heads (norm + rope + Hadamard)
//   +1              the key block: one warp per KV head (norm + rope + that head's paged K/V
//                   append), one warp for the raw index key and the three rope positions, then
//                   the block-wide index-group compression after a barrier
//   +kIndexHeads    one block per index-query head (block-wide norm + rope)
// The K/V append runs in the same warp as its head's norm+rope, and the compression runs after the
// barrier that orders it after the raw append, so the launch has no cross-block dependency.
template <class G>
__global__ void prepare_decode_kernel(
    const __nv_bfloat16* query, const __nv_bfloat16* key, const __nv_bfloat16* value,
    const __nv_bfloat16* index_query_projected, const __nv_bfloat16* index_key,
    const __nv_bfloat16* query_norm, const __nv_bfloat16* key_norm,
    const __nv_bfloat16* index_query_norm, const __nv_bfloat16* index_key_norm,
    const int* positions, const int* cache_positions, const int* valid_columns,
    const int* table_rows, int width, int batch, int logical_pages, const int* tables,
    std::uint8_t* key_pages, std::uint8_t* value_pages, __half* key_scales, __half* value_scales,
    __nv_bfloat16* raw_pages, int* position_pages, __nv_bfloat16* normalized_query,
    __nv_bfloat16* normalized_key, __nv_bfloat16* index_query, int tokens) {
    constexpr int kQueryHeads = G::kQueryHeads;
    constexpr int q_blocks    = (kQueryHeads + 3) / 4;
    constexpr int key_block   = q_blocks;
    constexpr int iq_block    = key_block + 1;

    __shared__ alignas(16) unsigned char arena[4 * 768];
    const int group = static_cast<int>(blockIdx.x);
    const int token = static_cast<int>(blockIdx.y);
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;

    if (group < q_blocks) {
        const int head = group * 4 + warp;
        if (head < kQueryHeads) {
            auto* staged = reinterpret_cast<__nv_bfloat162*>(arena + warp * 768);
            auto* cosine = reinterpret_cast<float*>(arena + warp * 768 + 512);
            auto* sine   = cosine + 32;
            prepare_norm_rope_head<true, kQueryHeads>(
                query, query_norm, positions, token, head,
                normalized_query +
                    (static_cast<std::int64_t>(token) * kQueryHeads + head) * kHeadDim,
                staged, cosine, sine);
        }
        return;
    }
    if (group == key_block) {
        if (warp < G::kKvHeads) {
            auto* staged = reinterpret_cast<__nv_bfloat162*>(arena + warp * 768);
            auto* cosine = reinterpret_cast<float*>(arena + warp * 768 + 512);
            auto* sine   = cosine + 32;
            prepare_norm_rope_head<false, G::kKvHeads>(
                key, key_norm, positions, token, warp,
                normalized_key + (static_cast<std::int64_t>(token) * G::kKvHeads + warp) * kHeadDim,
                staged, cosine, sine);
            __syncwarp();
            append_kv_head<G>(normalized_key, value, cache_positions, valid_columns, table_rows,
                              width, batch, logical_pages, tables, key_pages, value_pages,
                              key_scales, value_scales, token, warp, lane);
        } else if (warp == G::kKvHeads) {
            append_raw_index(index_key, cache_positions, positions, valid_columns, table_rows,
                             width, batch, logical_pages, tables, raw_pages, position_pages, token,
                             lane, 32);
        }
        __syncthreads();
        auto* values  = reinterpret_cast<float*>(arena);
        auto* partial = values + kIndexDim;
        compress_index_group(raw_pages, position_pages, index_key_norm, cache_positions,
                             valid_columns, table_rows, width, batch, logical_pages, tables, token,
                             index_key + static_cast<std::int64_t>(token) * kIndexDim, values,
                             partial);
        return;
    }
    auto* values  = reinterpret_cast<float*>(arena);
    auto* partial = values + kIndexDim;
    prepare_index_query_head(index_query_projected, index_query_norm, positions, tokens,
                             group - iq_block, token, index_query, values, partial);
}

} // namespace ninfer::ops::detail::qsa_prepare
