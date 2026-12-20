#include "ninfer/ops/flash_next_qsa.h"
#include <atomic>

extern std::atomic<int> ninfer_mtp_phase;
extern std::atomic<int> ninfer_moe_parity_window;
#include <cstdio>
#include <cstdlib>

#include "ops/flash_next_work.h"

#include "core/device.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sigmoid_mul.h"
#include "ops/linear/bf16/flash_next/bf16_launch.h"
#include "ops/linear/projection/fp8/fp8_flash_next.h"
#include "ops/linear/common/weight_validation.h"
#include "ops/linear/kernels/fp8/fp8_format.h"
#include "ops/common/device_info.h"
#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kv_cache/fp8_e4m3_row_codec.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"
#include "ops/softmax_attention/qsa/geometry.h"
#include "ops/softmax_attention/qsa/prepare_decode.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cub/block/block_radix_sort.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops {
namespace {

// XOR-swizzled b16 element address for the 64-row MMA staging tiles, and the matching
// ldmatrix lane address.
__device__ __forceinline__ int qsa_swz(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

__device__ __forceinline__ unsigned qsa_swz_addr(unsigned lane_base, unsigned ck, unsigned as,
                                                 unsigned r) {
    return lane_base + ((ck | as) ^ r);
}

using detail::WeightFormats;
using detail::fp8_row_weight;
using detail::require_weight;


using detail::qsa::kHeadDim;
using detail::qsa::kIndexDim;
using detail::qsa::kIndexHeads;
constexpr int kTopGroups   = 512;
using detail::qsa::kRatio;
constexpr int kOutputWidth = kTopGroups * kRatio + kRatio - 1;
// Prefill score/selection runs in query-token windows. Selection is independent per query
// token, so the window only bounds the scores/selected-group slabs; every token produces the
// same scores and selected indices as the full-chunk slab.
constexpr int kQsaSelectWindow = 256;
// Selection/score windows are small; the attention/index slab is drained in larger chunks so
// the batched attention grid stays evenly spread over the SM count.
constexpr int kQsaAttnWindow = 1024;
static_assert(kOutputWidth == kFlashNextQsaSelectedTokens);
using detail::qsa::kTheta;
constexpr int kTopkBlockThreads   = 256;
constexpr int kTopkItemsPerThread = 8;
constexpr int kTopkBlockItems     = kTopkBlockThreads * kTopkItemsPerThread;

// One fused-route head geometry. The Flash-Next 125B-A6B instance and the Qwen4-35B-A3B
// sibling share the head width, the indexer (four 128-wide index-query slots, 512 top
// groups, 4:1 token compression) and the selected-token budget; they differ in hidden
// width and query/KV head counts. The checkpoint packs one [query(256), gate(256)] row
// pair per query head, so the packed projection has kPackedRows rows.
template <int Hidden, int QueryHeads, int KvHeads>
struct QsaShape {
    static constexpr int kHidden     = Hidden;
    static constexpr int kQueryHeads = QueryHeads;
    static constexpr int kKvHeads    = KvHeads;
    static constexpr int kHeadsPerKv = QueryHeads / KvHeads;
    static constexpr int kQuerySize  = QueryHeads * kHeadDim;
    static constexpr int kKvSize     = KvHeads * kHeadDim;
    static constexpr int kPackedRows = 2 * kQuerySize;
    // Peak BF16 workspace rows per token: query, gate, normalized query and attention (the
    // packed query/gate projection output is released before the last two are allocated), plus
    // key, value, normalized key, projected index-query, index-key, and prepared index-query.
    static constexpr int kBf16Rows = 4 * kQuerySize + 3 * kKvSize + 9 * kIndexDim;
    // The split-count heuristics keep four query heads per split block at every geometry.
    static constexpr int kSplitHeadGroups    = QueryHeads / 4;
    static constexpr int kSplitHeadsPerBlock = kHeadsPerKv;
};

using Qsa125B = QsaShape<2560, 24, 2>;
using Qsa35B  = QsaShape<2048, 16, 2>;
static_assert(Qsa125B::kPackedRows == 12288 && Qsa125B::kBf16Rows == 27264 &&
              Qsa125B::kQuerySize % Qsa125B::kSplitHeadGroups == 0);
static_assert(Qsa35B::kPackedRows == 8192 && Qsa35B::kBf16Rows == 19072 &&
              Qsa35B::kHeadsPerKv == 8 && Qsa35B::kQuerySize % Qsa35B::kSplitHeadGroups == 0);

using detail::qsa_prepare::append_cache_fp8_kernel;
using detail::qsa_prepare::compress_index_groups_kernel;
using detail::qsa_prepare::FlashQsaKVGeometry;
using detail::qsa_prepare::hadamard_rows_kernel;
using detail::qsa_prepare::prepare_decode_kernel;
using detail::qsa_prepare::prepare_index_query_kernel;

template <class G>
__global__ void split_query_gate_kernel(const __nv_bfloat16* packed, __nv_bfloat16* query,
                                        __nv_bfloat16* gate, int tokens) {
    const std::int64_t count = static_cast<std::int64_t>(G::kQueryHeads) * kHeadDim * tokens;
    for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const int d                    = static_cast<int>(index % kHeadDim);
        const std::int64_t row         = index / kHeadDim;
        const int head                 = static_cast<int>(row % G::kQueryHeads);
        const int token                = static_cast<int>(row / G::kQueryHeads);
        const std::int64_t packed_base = static_cast<std::int64_t>(token) * G::kPackedRows +
                                         static_cast<std::int64_t>(head) * 2 * kHeadDim;
        query[index]                   = packed[packed_base + d];
        gate[index]                    = packed[packed_base + kHeadDim + d];
    }
}

__global__ void expand_text_positions_kernel(const int* input, int* output, int tokens) {
    const int index = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < 3 * tokens) { output[index] = input[index % tokens]; }
}

__global__ void select_shared_indices_kernel(const int* input, const int* selectors, int* output,
                                             int width, int batch) {
    const int item = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int lane = static_cast<int>(blockIdx.y);
    if (item >= kOutputWidth || lane >= batch) { return; }
    const int column = selectors[lane];
    if (column < 0 || column >= width) { return; }
    output[item + static_cast<std::int64_t>(kOutputWidth) * lane] =
        input[item + static_cast<std::int64_t>(kOutputWidth) * (column + width * lane)];
}

using detail::qsa_prepare::block_sum;
using detail::qsa_prepare::physical_page;
using detail::qsa_prepare::warp_sum;

template <class G>
__global__ void append_cache_kernel(const __nv_bfloat16* key, const __nv_bfloat16* value,
                                    const __nv_bfloat16* raw_index_key, const int* cache_positions,
                                    const int* rope_positions, const int* valid_columns,
                                    const int* table_rows, int width, int batch, int logical_pages,
                                    const int* tables, __nv_bfloat16* key_pages,
                                    __nv_bfloat16* value_pages, __nv_bfloat16* raw_pages,
                                    int* position_pages) {
    const int token  = static_cast<int>(blockIdx.x);
    const int lane   = token / width;
    const int column = token - lane * width;
    if (lane >= batch || column >= valid_columns[lane]) { return; }
    const int position    = cache_positions[token];
    const int page        = physical_page(tables, logical_pages, table_rows[lane], position);
    const int page_offset = position % kPagedKVPageSize;
    for (int index = static_cast<int>(threadIdx.x); index < 2 * G::kKvHeads * kHeadDim;
         index += static_cast<int>(blockDim.x)) {
        const int is_value = index >= G::kKvHeads * kHeadDim;
        const int local    = index - is_value * G::kKvHeads * kHeadDim;
        const int head     = local / kHeadDim;
        const int d        = local - head * kHeadDim;
        const std::int64_t cache_offset =
            d + static_cast<std::int64_t>(kHeadDim) *
                    (page_offset + kPagedKVPageSize * (head + G::kKvHeads * page));
        const std::int64_t source =
            d + static_cast<std::int64_t>(kHeadDim) * (head + G::kKvHeads * token);
        if (is_value) {
            value_pages[cache_offset] = value[source];
        } else {
            key_pages[cache_offset] = key[source];
        }
    }
    for (int d = static_cast<int>(threadIdx.x); d < kIndexDim; d += static_cast<int>(blockDim.x)) {
        raw_pages[d +
                  static_cast<std::int64_t>(kIndexDim) * (page_offset + kPagedKVPageSize * page)] =
            raw_index_key[d + static_cast<std::int64_t>(kIndexDim) * token];
    }
    if (threadIdx.x < 3) {
        position_pages[threadIdx.x + 3LL * (page_offset + kPagedKVPageSize * page)] =
            rope_positions[token + static_cast<std::int64_t>(width * batch) * threadIdx.x];
    }
}

__global__ void score_groups_batched_kernel(const __nv_bfloat16* query,
                                            const __nv_bfloat16* compressed_pages,
                                            const int* tables, int logical_pages,
                                            const int* cache_positions, const int* valid_columns,
                                            const int* table_rows, int width, int tokens,
                                            int group_extent, int score_stride, float* scores) {
    constexpr int kGroupsPerBlock = 8;
    const int warp                = static_cast<int>(threadIdx.x) >> 5;
    const int lane_id             = static_cast<int>(threadIdx.x) & 31;
    const int query_token         = static_cast<int>(blockIdx.y);
    const int batch_lane          = query_token / width;
    const int column              = query_token - batch_lane * width;
    const int sequence_length     = cache_positions[query_token] + 1;
    const int groups              = sequence_length / kRatio;
    for (int group = static_cast<int>(blockIdx.x) * kGroupsPerBlock + warp; group < group_extent;
         group += static_cast<int>(gridDim.x) * kGroupsPerBlock) {
        if (column >= valid_columns[batch_lane] || group >= groups) {
            if (lane_id == 0) {
                scores[group + static_cast<std::int64_t>(score_stride) * query_token] = -INFINITY;
            }
            continue;
        }
        const int table_row = table_rows[batch_lane];
        float compressed[4];
#pragma unroll
        for (int item = 0; item < 4; ++item) {
            const int d        = lane_id + 32 * item;
            const int position = group * kRatio + (kRatio - 1);
            const int page     = physical_page(tables, logical_pages, table_row, position);
            compressed[item]   = __bfloat162float(
                compressed_pages[d + static_cast<std::int64_t>(kIndexDim) *
                                         (position % kPagedKVPageSize + kPagedKVPageSize * page)]);
        }
        float score = 0.0F;
#pragma unroll
        for (int head = 0; head < kIndexHeads; ++head) {
            float dot = 0.0F;
#pragma unroll
            for (int item = 0; item < 4; ++item) {
                const int d = lane_id + 32 * item;
                dot =
                    fmaf(compressed[item],
                         __bfloat162float(
                             query[d + kIndexDim * (head + static_cast<std::int64_t>(kIndexHeads) *
                                                               query_token)]),
                         dot);
            }
            dot = warp_sum(dot);
            dot = __shfl_sync(0xffffffffU, dot, 0) * rsqrtf(static_cast<float>(kIndexDim));
            score += fmaxf(dot, 0.0F);
        }
        if (lane_id == 0) {
            scores[group + static_cast<std::int64_t>(score_stride) * query_token] = score;
        }
    }
}

constexpr int kScoreRows          = 16;
constexpr int kScoreColumns       = 64;
constexpr int kScoreTilesPerBlock = 8;
constexpr int kScoreSharedBytes = (kScoreRows + kScoreColumns) * kIndexDim * sizeof(__nv_bfloat16);

// Score one 64-group tile as Q[16,128] x K[128,64]. Four query tokens are packed into the
// 16 MMA rows (four index heads per token: rows 0..3 token 0, 4..7 token 1, 8..11 token 2,
// 12..15 token 3), so one key tile is loaded and multiplied for four tokens instead of one.
// The per-token head reduction keeps the exact (row 0..3) ReLU + shfl_down(4) + shfl_down(8)
// tree, so the packed scores are bitwise the single-token scores.
__launch_bounds__(64, 4) __global__
    void score_groups_mma_kernel(const __nv_bfloat16* query, const __nv_bfloat16* compressed_pages,
                                 const int* tables, int logical_pages, const int* cache_positions,
                                 const int* valid_columns, const int* table_rows, int width,
                                 int tokens, int token_offset, int window_tokens, int lane_groups,
                                 int group_extent, int score_stride, float* scores) {
    constexpr int kNTiles = (kScoreColumns / 2) / 8;
    constexpr int kKSteps = kIndexDim / 16;
    int token_global[4];
    int token_local[4];
    bool token_valid[4];
    if (lane_groups > 0) {
        // Full-tensor launch: blocks are grouped inside one batch lane so the four packed
        // tokens always share the lane's block table.
        const int lane      = static_cast<int>(blockIdx.y) / lane_groups;
        const int col_group = static_cast<int>(blockIdx.y) - lane * lane_groups;
        const int col_base  = col_group * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int column = col_base + i;
            const int t      = lane * width + column;
            token_global[i]  = t;
            token_local[i]   = t;
            token_valid[i]   = column < width && t < tokens;
        }
    } else {
        // Windowed prefill launch: blockIdx.y indexes 4-token groups in the current window.
        const int local_base = static_cast<int>(blockIdx.y) * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int local = local_base + i;
            const int t     = token_offset + local;
            token_global[i] = t;
            token_local[i]  = local;
            token_valid[i]  = local < window_tokens && t < tokens;
        }
    }
    const int batch_lane = token_global[0] / width;
    const int table_row  = table_rows[batch_lane];
    int groups[4];
    int max_groups = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int g = 0;
        if (token_valid[i]) {
            const int lane_i = token_global[i] / width;
            const int col_i  = token_global[i] - lane_i * width;
            if (col_i < valid_columns[lane_i]) {
                g = min((cache_positions[token_global[i]] + 1) / kRatio, group_extent);
            } else {
                token_valid[i] = false;
            }
        }
        groups[i]  = g;
        max_groups = max(max_groups, g);
    }
    const int tile_base = static_cast<int>(blockIdx.x) * (kScoreColumns * kScoreTilesPerBlock);
    if (max_groups <= 0 || tile_base >= max_groups) { return; }

    extern __shared__ __align__(16) __nv_bfloat16 shared[];
    __nv_bfloat16* query_shared  = shared;
    __nv_bfloat16* key_shared    = query_shared + kScoreRows * kIndexDim;
    constexpr int kVectorsPerRow = kIndexDim / 8;
    const int tid                = static_cast<int>(threadIdx.x);
    for (int vector = tid; vector < kScoreRows * kVectorsPerRow; vector += 64) {
        const int row              = vector / kVectorsPerRow;
        const int d                = (vector % kVectorsPerRow) * 8;
        const int token_in_group   = row >> 2;
        const int head             = row & 3;
        __nv_bfloat16* destination = query_shared + row * kIndexDim + qsa_swz(row, d);
        if (token_valid[token_in_group]) {
            const __nv_bfloat16* source =
                query + d +
                kIndexDim *
                    (head + static_cast<std::int64_t>(kIndexHeads) * token_global[token_in_group]);
            cp_async<16, Cache::cg>(destination, source);
        } else {
            store_vec(destination, make_int4(0, 0, 0, 0));
        }
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int gid         = lane >> 2;
    const int lid         = lane & 3;
    const int a_matrix    = lane >> 3;
    const int a_row       = (lane & 7) + ((a_matrix & 1) << 3);
    const int b_row       = lane & 7;
    const int b_k         = ((lane >> 3) & 1) << 3;
    const unsigned q_base = smem_addr(query_shared) + static_cast<unsigned>(a_row * 256);
    const unsigned q_a    = static_cast<unsigned>((a_matrix >> 1) << 4);
    const unsigned q_r    = static_cast<unsigned>((lane & 7) << 4);
    const unsigned k_base = smem_addr(key_shared) + static_cast<unsigned>(warp * 8192) +
                            static_cast<unsigned>(b_row * 256) +
                            (static_cast<unsigned>(lane >> 4) << 11);
    const unsigned k_a    = static_cast<unsigned>((b_k >> 3) << 4);
    const unsigned k_r    = static_cast<unsigned>(b_row << 4);

#pragma unroll
    for (int tile = 0; tile < kScoreTilesPerBlock; ++tile) {
        const int tile_begin = tile_base + tile * kScoreColumns;
        if (tile_begin >= max_groups) { break; }
        for (int vector = tid; vector < kScoreColumns * kVectorsPerRow; vector += 64) {
            const int row              = vector / kVectorsPerRow;
            const int d                = (vector % kVectorsPerRow) * 8;
            __nv_bfloat16* destination = key_shared + row * kIndexDim + qsa_swz(row, d);
            const int group            = tile_begin + row;
            if (group < max_groups) {
                const int position = group * kRatio + (kRatio - 1);
                const int page     = physical_page(tables, logical_pages, table_row, position);
                const std::int64_t offset =
                    d + static_cast<std::int64_t>(kIndexDim) *
                            (position % kPagedKVPageSize + kPagedKVPageSize * page);
                cp_async<16, Cache::cg>(destination, compressed_pages + offset);
            } else {
                store_vec(destination, make_int4(0, 0, 0, 0));
            }
        }
        cp_commit();
        cp_wait<0>();
        __syncthreads();

        float accumulator[kNTiles][4] = {};
        unsigned af[2][4];
        unsigned bf[2][kNTiles][2];
        ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3], qsa_swz_addr(q_base, 0U, q_a, q_r));
#pragma unroll
        for (int nt = 0; nt < kNTiles; nt += 2) {
            ldmatrix_x4(bf[0][nt][0], bf[0][nt][1], bf[0][nt + 1][0], bf[0][nt + 1][1],
                        qsa_swz_addr(k_base + static_cast<unsigned>(nt * 2048), 0U, k_a, k_r));
        }
#pragma unroll
        for (int step = 0; step < kKSteps; ++step) {
            const int current = step & 1;
            const int next    = current ^ 1;
            if (step + 1 < kKSteps) {
                const unsigned contraction = static_cast<unsigned>((step + 1) << 5);
                ldmatrix_x4(af[next][0], af[next][1], af[next][2], af[next][3],
                            qsa_swz_addr(q_base, contraction, q_a, q_r));
#pragma unroll
                for (int nt = 0; nt < kNTiles; nt += 2) {
                    ldmatrix_x4(bf[next][nt][0], bf[next][nt][1], bf[next][nt + 1][0],
                                bf[next][nt + 1][1],
                                qsa_swz_addr(k_base + static_cast<unsigned>(nt * 2048), contraction,
                                             k_a, k_r));
                }
            }
#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
                mma_bf16(accumulator[nt][0], accumulator[nt][1], accumulator[nt][2],
                         accumulator[nt][3], af[current][0], af[current][1], af[current][2],
                         af[current][3], bf[current][nt][0], bf[current][nt][1]);
            }
        }

#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            float sums[4][2];
            sums[0][0] = gid < 4 ? fmaxf(accumulator[nt][0], 0.0F) : 0.0F;
            sums[0][1] = gid < 4 ? fmaxf(accumulator[nt][1], 0.0F) : 0.0F;
            sums[1][0] = gid >= 4 ? fmaxf(accumulator[nt][0], 0.0F) : 0.0F;
            sums[1][1] = gid >= 4 ? fmaxf(accumulator[nt][1], 0.0F) : 0.0F;
            sums[2][0] = gid < 4 ? fmaxf(accumulator[nt][2], 0.0F) : 0.0F;
            sums[2][1] = gid < 4 ? fmaxf(accumulator[nt][3], 0.0F) : 0.0F;
            sums[3][0] = gid >= 4 ? fmaxf(accumulator[nt][2], 0.0F) : 0.0F;
            sums[3][1] = gid >= 4 ? fmaxf(accumulator[nt][3], 0.0F) : 0.0F;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sums[i][0] += __shfl_down_sync(0xffffffffU, sums[i][0], 4);
                sums[i][1] += __shfl_down_sync(0xffffffffU, sums[i][1], 4);
                sums[i][0] += __shfl_down_sync(0xffffffffU, sums[i][0], 8);
                sums[i][1] += __shfl_down_sync(0xffffffffU, sums[i][1], 8);
            }
            if (gid == 0 || gid == 4) {
                const int group0 = tile_begin + warp * 32 + nt * 8 + 2 * lid;
                const int group1 = group0 + 1;
                const int first  = gid == 0 ? 0 : 1;
#pragma unroll
                for (int step = 0; step < 2; ++step) {
                    const int i = first + 2 * step;
                    if (!token_valid[i]) { continue; }
                    if (group0 < groups[i]) {
                        scores[group0 + static_cast<std::int64_t>(score_stride) * token_local[i]] =
                            sums[i][0] * rsqrtf(static_cast<float>(kIndexDim));
                    }
                    if (group1 < groups[i]) {
                        scores[group1 + static_cast<std::int64_t>(score_stride) * token_local[i]] =
                            sums[i][1] * rsqrtf(static_cast<float>(kIndexDim));
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Exact radix selection of the 512 greatest non-negative QSA scores.  Keeping
// only the threshold lets one block select a token without materializing a
// second score buffer or capturing CUB's size-dependent graph topology.
__global__ void select_top_groups_kernel(const float* scores, const int* cache_positions,
                                         int token_offset, int score_stride, int group_extent,
                                         int* selected) {
    const int token       = static_cast<int>(blockIdx.x);
    const int query_token = token + token_offset;
    const int groups      = min((cache_positions[query_token] + 1) / kRatio, group_extent);
    int* output           = selected + static_cast<std::int64_t>(kTopGroups) * token;
    // Every visible group is selected before the compressed history exceeds the budget.  Emit
    // those groups directly in causal order.  Routing the degenerate case through the atomic
    // threshold compaction below made their order CTA-scheduler dependent; the selected-attention
    // reduction consequently changed between CUDA Graph replays even though the selected set was
    // identical.
    if (groups <= kTopGroups) {
        for (int item = static_cast<int>(threadIdx.x); item < kTopGroups;
             item += static_cast<int>(blockDim.x)) {
            output[item] = item < groups ? item : -1;
        }
        return;
    }
    for (int item = static_cast<int>(threadIdx.x); item < kTopGroups;
         item += static_cast<int>(blockDim.x)) {
        output[item] = -1;
    }
    __shared__ int histogram[256];
    __shared__ unsigned prefix;
    __shared__ int rank;
    __shared__ int write_count;
    if (threadIdx.x == 0) {
        prefix = 0;
        rank   = min(kTopGroups, groups);
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        histogram[threadIdx.x] = 0;
        __syncthreads();
        const unsigned mask = shift == 24 ? 0U : (0xffffffffU << (shift + 8));
        for (int group = static_cast<int>(threadIdx.x); group < groups;
             group += static_cast<int>(blockDim.x)) {
            const unsigned bits =
                __float_as_uint(scores[group + static_cast<std::int64_t>(score_stride) * token]);
            if ((bits & mask) == prefix) { atomicAdd(histogram + ((bits >> shift) & 255U), 1); }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int above = 0;
            for (int digit = 255; digit >= 0; --digit) {
                if (above + histogram[digit] >= rank) {
                    prefix |= static_cast<unsigned>(digit) << shift;
                    rank -= above;
                    break;
                }
                above += histogram[digit];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { write_count = 0; }
    __syncthreads();
    // Compact in fixed 256-group chunks.  Atomically reserving one slot per selected group makes
    // both output order and the chosen subset of threshold ties scheduler-dependent.  The block
    // prefix below emits all scores above the threshold first, then the lowest-id equal scores.
    // This is the exact (score descending, group id ascending) top-k contract used by the
    // hierarchical selector as well.
    for (int pass = 0; pass < 2; ++pass) {
        for (int begin = 0; begin < groups && write_count < kTopGroups;
             begin += static_cast<int>(blockDim.x)) {
            const int group = begin + static_cast<int>(threadIdx.x);
            const unsigned bits =
                group < groups
                    ? __float_as_uint(
                          scores[group + static_cast<std::int64_t>(score_stride) * token])
                    : 0U;
            const bool take     = group < groups && (pass == 0 ? bits > prefix : bits == prefix);
            const int lane      = static_cast<int>(threadIdx.x) & 31;
            const int warp      = static_cast<int>(threadIdx.x) >> 5;
            const unsigned mask = __ballot_sync(0xffffffffU, take);
            const int local     = __popc(mask & ((1U << lane) - 1U));
            if (lane == 0) { histogram[warp] = __popc(mask); }
            __syncthreads();
            if (warp == 0) {
                int count = lane < 8 ? histogram[lane] : 0;
#pragma unroll
                for (int offset = 1; offset < 8; offset <<= 1) {
                    const int add = __shfl_up_sync(0xffffffffU, count, offset);
                    if (lane >= offset && lane < 8) { count += add; }
                }
                if (lane < 8) { histogram[lane] = count; }
            }
            __syncthreads();
            const int warp_base = warp == 0 ? 0 : histogram[warp - 1];
            const int slot      = write_count + warp_base + local;
            if (take && slot < kTopGroups) { output[slot] = group; }
            __syncthreads();
            if (threadIdx.x == 0) { write_count = min(kTopGroups, write_count + histogram[7]); }
            __syncthreads();
        }
    }
}

// Exact hierarchical top-k: every global top-512 item must be in the local top-512 of the
// 2048-item partition that contains it. Repeating that reduction exposes enough parallelism for
// long-context decode, where a single-CTA radix scan otherwise dominates all QSA work.
__global__ void hierarchical_top_groups_kernel(const float* input_scores, const int* input_indices,
                                               int input_count, int input_stride,
                                               float* output_scores, int* output_indices,
                                               int output_stride, const int* cache_positions,
                                               const int* valid_columns, int width,
                                               int reduction_level, bool expand_final) {
    // Scores are non-negative.  Encode the global group id into the low key bits so equal-score
    // selection has one exact ordering at every hierarchy level: greater score first, then lower
    // group id.  Sorting float keys alone lets CUB choose different tied groups between graph
    // replays, which changes the subsequent attention reduction and can alter an MTP draft.
    using Sort = cub::BlockRadixSort<std::uint64_t, kTopkBlockThreads, kTopkItemsPerThread, int>;
    __shared__ typename Sort::TempStorage storage;
    const int token = static_cast<int>(blockIdx.y);
    const int begin = static_cast<int>(blockIdx.x) * kTopkBlockItems;
    int visible     = (cache_positions[token] + 1) / kRatio;
    for (int level = 0; level < reduction_level; ++level) {
        visible = ((visible + kTopkBlockItems - 1) / kTopkBlockItems) * kTopGroups;
    }
    if (begin >= visible && !expand_final) {
        for (int rank = static_cast<int>(threadIdx.x); rank < kTopGroups;
             rank += static_cast<int>(blockDim.x)) {
            const int output       = static_cast<int>(blockIdx.x) * kTopGroups + rank +
                                     static_cast<std::int64_t>(output_stride) * token;
            output_scores[output]  = -INFINITY;
            output_indices[output] = -1;
        }
        return;
    }
    std::uint64_t keys[kTopkItemsPerThread];
    int values[kTopkItemsPerThread];
#pragma unroll
    for (int item = 0; item < kTopkItemsPerThread; ++item) {
        const int local = static_cast<int>(threadIdx.x) * kTopkItemsPerThread + item;
        const int index = begin + local;
        if (index < min(visible, input_count)) {
            values[item] =
                input_indices == nullptr
                    ? index
                    : input_indices[index + static_cast<std::int64_t>(input_stride) * token];
            const float score =
                input_scores[index + static_cast<std::int64_t>(input_stride) * token];
            keys[item] = values[item] < 0
                             ? 0ULL
                             : (static_cast<std::uint64_t>(__float_as_uint(score)) << 32U) |
                                   static_cast<std::uint32_t>(INT_MAX - values[item]);
        } else {
            keys[item]   = 0ULL;
            values[item] = -1;
        }
    }
    Sort(storage).SortDescending(keys, values);
#pragma unroll
    for (int item = 0; item < kTopkItemsPerThread; ++item) {
        const int rank = static_cast<int>(threadIdx.x) * kTopkItemsPerThread + item;
        if (rank < kTopGroups) {
            if (expand_final) {
                const int batch_lane     = token / width;
                const int column         = token - batch_lane * width;
                const int selected_count = min((cache_positions[token] + 1) / kRatio, kTopGroups);
                const int group =
                    column < valid_columns[batch_lane] && rank < selected_count ? values[item] : -1;
#pragma unroll
                for (int member = 0; member < kRatio; ++member) {
                    output_indices[rank * kRatio + member +
                                   static_cast<std::int64_t>(kOutputWidth) * token] =
                        group < 0 ? -1 : group * kRatio + member;
                }
            } else {
                const int output = static_cast<int>(blockIdx.x) * kTopGroups + rank +
                                   static_cast<std::int64_t>(output_stride) * token;
                output_scores[output] =
                    values[item] < 0 ? -INFINITY
                                     : __uint_as_float(static_cast<unsigned>(keys[item] >> 32U));
                output_indices[output] = values[item];
            }
        }
    }
    if (expand_final && threadIdx.x < kRatio - 1) {
        const int batch_lane      = token / width;
        const int column          = token - batch_lane * width;
        const int sequence_length = cache_positions[token] + 1;
        const int tail_begin      = (sequence_length / kRatio) * kRatio;
        const int selected_count  = min(sequence_length / kRatio, kTopGroups);
        const int tail            = static_cast<int>(threadIdx.x);
        output_indices[selected_count * kRatio + tail +
                       static_cast<std::int64_t>(kOutputWidth) * token] =
            column < valid_columns[batch_lane] && tail_begin + tail < sequence_length
                ? tail_begin + tail
                : -1;
    }
}

__global__ void expand_indices_batched_kernel(const int* selected_groups,
                                              const int* cache_positions, const int* valid_columns,
                                              int width, int token_offset, int output_token_offset,
                                              int* output) {
    const int token       = static_cast<int>(blockIdx.y);
    const int query_token = token + token_offset;
    const int index       = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= kOutputWidth) { return; }
    const int batch_lane = query_token / width;
    const int column     = query_token - batch_lane * width;
    int* token_output =
        output + static_cast<std::int64_t>(kOutputWidth) * (token + output_token_offset);
    if (column >= valid_columns[batch_lane]) {
        token_output[index] = -1;
        return;
    }
    const int sequence_length = cache_positions[query_token] + 1;
    const int groups          = sequence_length / kRatio;
    const int selected_count  = min(groups, kTopGroups);
    const int selected_tokens = selected_count * kRatio;
    if (index < selected_tokens) {
        const int group =
            selected_groups[index / kRatio + static_cast<std::int64_t>(kTopGroups) * token];
        token_output[index] = group < 0 ? -1 : group * kRatio + index % kRatio;
    } else {
        const int tail       = index - selected_tokens;
        const int tail_begin = groups * kRatio;
        token_output[index]  = tail < sequence_length - tail_begin ? tail_begin + tail : -1;
    }
}

// Within the selection budget every causally visible key is selected. The dense attention route
// publishes that complete selection so a later reuse call sees the same index contract as the
// selected-group route.
__global__ void dense_indices_batched_kernel(const int* cache_positions, const int* valid_columns,
                                             int width, int* output) {
    const int token = static_cast<int>(blockIdx.y);
    const int index = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= kOutputWidth) { return; }
    const int batch_lane = token / width;
    const int column     = token - batch_lane * width;
    output[index + static_cast<std::int64_t>(kOutputWidth) * token] =
        column < valid_columns[batch_lane] && index <= cache_positions[token] ? index : -1;
}

// Match the collection order used by vLLM's short-row persistent top-k: its vectorized
// histogram collector visits one element from each float4 before advancing to the next lane.
// The selected set is unchanged; only the deterministic accumulation order is reproduced.
__global__ void order_groups_like_persistent_topk_kernel(int* selected_groups,
                                                         const int* cache_positions,
                                                         int group_extent) {
    using Sort = cub::BlockRadixSort<std::uint64_t, kTopkBlockThreads, 2, int>;
    __shared__ typename Sort::TempStorage storage;
    const int token  = static_cast<int>(blockIdx.x);
    const int groups = min((cache_positions[token] + 1) / kRatio, group_extent);
    if (groups <= kTopGroups) { return; }
    std::uint64_t keys[2];
    int values[2];
#pragma unroll
    for (int item = 0; item < 2; ++item) {
        const int rank  = static_cast<int>(threadIdx.x) * 2 + item;
        const int group = selected_groups[rank + static_cast<std::int64_t>(kTopGroups) * token];
        values[item]    = group;
        if (group < 0) {
            keys[item] = UINT64_MAX;
        } else if (group_extent <= 8192) {
            keys[item] = (static_cast<std::uint64_t>(group & 3) << 32U) |
                         static_cast<std::uint32_t>(group >> 2);
        } else if (group_extent <= 32768) {
            // vLLM's medium collector uses one 1024-thread CTA and walks the row at a
            // 1024-element stride.  Preserve its warp/iteration/lane visitation order.
            keys[item] = (static_cast<std::uint64_t>((group & 1023) >> 5) << 48U) |
                         (static_cast<std::uint64_t>(group >> 10) << 16U) |
                         static_cast<std::uint32_t>(group & 31);
        } else {
            // Decode logits have the full 65536-group capacity.  With vLLM's 35968-byte
            // decode shared-memory cap this is eight 8192-element CTAs.  Each CTA reserves
            // one contiguous output span, then its 1024 threads collect at stride 1024.
            constexpr int kRadixChunk = 8192;
            const int local           = group & (kRadixChunk - 1);
            keys[item]                = (static_cast<std::uint64_t>(group / kRadixChunk) << 52U) |
                                        (static_cast<std::uint64_t>((local & 1023) >> 5) << 44U) |
                                        (static_cast<std::uint64_t>(local >> 10) << 16U) |
                                        static_cast<std::uint32_t>(local & 31);
        }
    }
    Sort(storage).Sort(keys, values);
#pragma unroll
    for (int item = 0; item < 2; ++item) {
        const int rank = static_cast<int>(threadIdx.x) * 2 + item;
        selected_groups[rank + static_cast<std::int64_t>(kTopGroups) * token] = values[item];
    }
}

constexpr int kPrefillRows    = 16;
constexpr int kPrefillColumns = 16;
constexpr int kPrefillSharedBytes =
    (kPrefillRows + 2 * kPrefillColumns) * kHeadDim * sizeof(__nv_bfloat16) +
    kPrefillColumns * sizeof(int);

template <class G, bool Fp8>
__device__ __forceinline__ void
stage_selected_qsa_tile(__nv_bfloat16* destination, int* staged_positions, const void* cache,
                        const __half* scales, const int* indices, const int* tables,
                        int logical_pages, int table_row, int kv_head, int token, int tile_begin,
                        int item_count) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int row = tid; row < kPrefillColumns; row += static_cast<int>(blockDim.x)) {
        const int item = tile_begin + row;
        staged_positions[row] =
            item < item_count
                ? (indices == nullptr
                       ? item
                       : indices[item + static_cast<std::int64_t>(kOutputWidth) * token])
                : -1;
    }
    __syncthreads();
    constexpr int kVectorsPerRow = kHeadDim / 8;
    for (int vector = tid; vector < kPrefillColumns * kVectorsPerRow;
         vector += static_cast<int>(blockDim.x)) {
        const int row         = vector / kVectorsPerRow;
        const int d           = (vector % kVectorsPerRow) * 8;
        __nv_bfloat16* output = destination + row * kHeadDim + qsa_swz(row, d);
        const int position    = staged_positions[row];
        if (position >= 0) {
            const int page            = physical_page(tables, logical_pages, table_row, position);
            const std::int64_t offset = d + static_cast<std::int64_t>(kHeadDim) *
                                                (position % kPagedKVPageSize +
                                                 kPagedKVPageSize * (kv_head + G::kKvHeads * page));
            if constexpr (Fp8) {
                const auto* codes = static_cast<const std::uint8_t*>(cache);
                const std::int64_t scale_offset =
                    position % kPagedKVPageSize +
                    static_cast<std::int64_t>(kPagedKVPageSize) * (kv_head + G::kKvHeads * page);
#pragma unroll
                for (int item = 0; item < 8; ++item) {
                    output[item] = __float2bfloat16_rn(kv_cache_fp8_dequant_code_to_float(
                        codes[offset + item], scales[scale_offset]));
                }
            } else {
                cp_async<16, Cache::cg>(output, static_cast<const __nv_bfloat16*>(cache) + offset);
            }
        } else {
            store_vec(output, make_int4(0, 0, 0, 0));
        }
    }
}

// Four warps share QK/softmax work for the twelve query heads of one KV head and split the
// 256-value output dimension. This preserves the compact 16-key tile while increasing resident
// PV warp-level work at the same dynamic shared-memory footprint.
template <class G, bool Fp8>
__device__ __forceinline__ void selected_attention_batched_body(
    const __nv_bfloat16* query, const void* key_pages, const void* value_pages,
    const __half* key_scales, const __half* value_scales, const int* indices, const int* tables,
    int logical_pages, const int* cache_positions, const int* valid_columns, const int* table_rows,
    int width, int tokens, int num_splits, float* partial_maximum, float* partial_denominator,
    float* partial_numerator, __nv_bfloat16* output) {
    constexpr int kHeadsPerKv  = G::kHeadsPerKv;
    constexpr int kQkTiles     = kPrefillColumns / 8;
    constexpr int kQkSteps     = kHeadDim / 16;
    constexpr int kValueWarps  = 4;
    constexpr int kPvTiles     = kHeadDim / (8 * kValueWarps);
    constexpr int kPvSteps     = kPrefillColumns / 16;
    constexpr float kScaleLog2 = (1.0F / 16.0F) * 1.4426950408889634F;
    const int token            = static_cast<int>(blockIdx.x);
    const int kv_head          = static_cast<int>(blockIdx.y);
    const int split            = static_cast<int>(blockIdx.z);
    const int tid              = static_cast<int>(threadIdx.x);
    const int warp             = tid >> 5;
    const int lane             = tid & 31;
    const int batch_lane       = token / width;
    const int column           = token - batch_lane * width;
    if (column >= valid_columns[batch_lane]) {
        if (num_splits > 1) {
            const int gid                 = lane >> 2;
            const int lid                 = lane & 3;
            const std::int64_t split_base = static_cast<std::int64_t>(G::kQueryHeads) *
                                            (token + static_cast<std::int64_t>(tokens) * split);
            if (warp == 0 && lid == 0) {
                if (gid < kHeadsPerKv) {
                    partial_maximum[split_base + kv_head * kHeadsPerKv + gid]     = -INFINITY;
                    partial_denominator[split_base + kv_head * kHeadsPerKv + gid] = 0.0F;
                }
                if (gid + 8 < kHeadsPerKv) {
                    partial_maximum[split_base + kv_head * kHeadsPerKv + gid + 8]     = -INFINITY;
                    partial_denominator[split_base + kv_head * kHeadsPerKv + gid + 8] = 0.0F;
                }
            }
            for (int nt = 0; nt < kPvTiles; ++nt) {
                const int d = warp * (kHeadDim / kValueWarps) + nt * 8 + 2 * lid;
                if (gid < kHeadsPerKv) {
                    const int head                  = kv_head * kHeadsPerKv + gid;
                    const std::int64_t base         = kHeadDim * (split_base + head);
                    partial_numerator[base + d]     = 0.0F;
                    partial_numerator[base + d + 1] = 0.0F;
                }
                if (gid + 8 < kHeadsPerKv) {
                    const int head                  = kv_head * kHeadsPerKv + gid + 8;
                    const std::int64_t base         = kHeadDim * (split_base + head);
                    partial_numerator[base + d]     = 0.0F;
                    partial_numerator[base + d + 1] = 0.0F;
                }
            }
        } else {
            // An inactive column's output is zero, as the split reduction writes it; it is never
            // left as the workspace's previous contents.
            for (int item = tid; item < kHeadsPerKv * kHeadDim;
                 item += static_cast<int>(blockDim.x)) {
                const int head = kv_head * kHeadsPerKv + item / kHeadDim;
                output[item % kHeadDim +
                       kHeadDim * (head + static_cast<std::int64_t>(G::kQueryHeads) * token)] =
                    __float2bfloat16_rn(0.0F);
            }
        }
        return;
    }

    extern __shared__ __align__(16) __nv_bfloat16 shared[];
    __nv_bfloat16* query_shared = shared;
    __nv_bfloat16* key_shared   = query_shared + kPrefillRows * kHeadDim;
    __nv_bfloat16* value_shared = key_shared + kPrefillColumns * kHeadDim;
    int* staged_positions       = reinterpret_cast<int*>(value_shared + kPrefillColumns * kHeadDim);

    constexpr int kVectorsPerRow = kHeadDim / 8;
    for (int vector = tid; vector < kPrefillRows * kVectorsPerRow;
         vector += static_cast<int>(blockDim.x)) {
        const int row              = vector / kVectorsPerRow;
        const int d                = (vector % kVectorsPerRow) * 8;
        __nv_bfloat16* destination = query_shared + row * kHeadDim + qsa_swz(row, d);
        if (row < kHeadsPerKv) {
            const int head = kv_head * kHeadsPerKv + row;
            const __nv_bfloat16* source =
                query + d + kHeadDim * (head + static_cast<std::int64_t>(G::kQueryHeads) * token);
            cp_async<16, Cache::cg>(destination, source);
        } else {
            store_vec(destination, make_int4(0, 0, 0, 0));
        }
    }

    const int gid         = lane >> 2;
    const int lid         = lane & 3;
    const int a_matrix    = lane >> 3;
    const int a_row       = (lane & 7) + ((a_matrix & 1) << 3);
    const int b_row       = lane & 7;
    const int b_k         = ((lane >> 3) & 1) << 3;
    const unsigned q_base = smem_addr(query_shared) + static_cast<unsigned>(a_row * 512);
    const unsigned q_a    = static_cast<unsigned>((a_matrix >> 1) << 4);
    const unsigned q_r    = static_cast<unsigned>((lane & 7) << 4);
    const unsigned k_base = smem_addr(key_shared) + static_cast<unsigned>(b_row * 512) +
                            (static_cast<unsigned>(lane >> 4) << 12);
    const unsigned k_a    = static_cast<unsigned>((b_k >> 3) << 4);
    const unsigned k_r    = static_cast<unsigned>(b_row << 4);
    const unsigned v_base = smem_addr(value_shared) +
                            static_cast<unsigned>(((lane >> 3) & 1) * 4096) +
                            static_cast<unsigned>(b_row * 512);
    const unsigned v_a    = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r    = static_cast<unsigned>(b_row << 4);

    __shared__ unsigned probability_shared[32][kPvSteps][4];
    __shared__ float previous_scale_shared[32][2];
    __shared__ float inverse_shared[32][2];
    float accumulator[kPvTiles][4] = {};
    float maximum0                 = -INFINITY;
    float maximum1                 = -INFINITY;
    float denominator0             = 0.0F;
    float denominator1             = 0.0F;
    const int sequence_length      = cache_positions[token] + 1;
    const int item_count           = indices == nullptr ? sequence_length : kOutputWidth;
    const int table_row            = table_rows[batch_lane];
    const int tile_count           = (item_count + kPrefillColumns - 1) / kPrefillColumns;
    const int tile_begin           = split * tile_count / num_splits;
    const int tile_end             = (split + 1) * tile_count / num_splits;

    cp_commit();
    stage_selected_qsa_tile<G, Fp8>(key_shared, staged_positions, key_pages, key_scales, indices,
                                    tables, logical_pages, table_row, kv_head, token,
                                    tile_begin * kPrefillColumns, item_count);
    cp_commit();
    for (int tile = tile_begin; tile < tile_end; ++tile) {
        cp_wait<0>();
        __syncthreads();
        stage_selected_qsa_tile<G, Fp8>(value_shared, staged_positions, value_pages, value_scales,
                                        indices, tables, logical_pages, table_row, kv_head, token,
                                        tile * kPrefillColumns, item_count);
        cp_commit();

        unsigned probabilities[kPvSteps][4] = {};
        float previous_scale0               = 0.0F;
        float previous_scale1               = 0.0F;
        if (warp == 0) {
            float scores[kQkTiles][4] = {};
            unsigned af[2][4];
            unsigned bf[2][kQkTiles][2];
            ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3], qsa_swz_addr(q_base, 0U, q_a, q_r));
#pragma unroll
            for (int nt = 0; nt < kQkTiles; nt += 2) {
                ldmatrix_x4(bf[0][nt][0], bf[0][nt][1], bf[0][nt + 1][0], bf[0][nt + 1][1],
                            qsa_swz_addr(k_base + static_cast<unsigned>(nt * 4096), 0U, k_a, k_r));
            }
#pragma unroll
            for (int step = 0; step < kQkSteps; ++step) {
                const int current = step & 1;
                const int next    = current ^ 1;
                if (step + 1 < kQkSteps) {
                    const unsigned contraction = static_cast<unsigned>((step + 1) << 5);
                    ldmatrix_x4(af[next][0], af[next][1], af[next][2], af[next][3],
                                qsa_swz_addr(q_base, contraction, q_a, q_r));
#pragma unroll
                    for (int nt = 0; nt < kQkTiles; nt += 2) {
                        ldmatrix_x4(bf[next][nt][0], bf[next][nt][1], bf[next][nt + 1][0],
                                    bf[next][nt + 1][1],
                                    qsa_swz_addr(k_base + static_cast<unsigned>(nt * 4096),
                                                 contraction, k_a, k_r));
                    }
                }
#pragma unroll
                for (int nt = 0; nt < kQkTiles; ++nt) {
                    mma_bf16(scores[nt][0], scores[nt][1], scores[nt][2], scores[nt][3],
                             af[current][0], af[current][1], af[current][2], af[current][3],
                             bf[current][nt][0], bf[current][nt][1]);
                }
            }

            float block_maximum0 = -INFINITY;
            float block_maximum1 = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < kQkTiles; ++nt) {
                const int key0    = nt * 8 + 2 * lid;
                const int key1    = key0 + 1;
                const bool valid0 = staged_positions[key0] >= 0;
                const bool valid1 = staged_positions[key1] >= 0;
                scores[nt][0]     = gid < kHeadsPerKv && valid0 ? scores[nt][0] : -INFINITY;
                scores[nt][1]     = gid < kHeadsPerKv && valid1 ? scores[nt][1] : -INFINITY;
                scores[nt][2]     = gid + 8 < kHeadsPerKv && valid0 ? scores[nt][2] : -INFINITY;
                scores[nt][3]     = gid + 8 < kHeadsPerKv && valid1 ? scores[nt][3] : -INFINITY;
                block_maximum0    = fmaxf(block_maximum0, fmaxf(scores[nt][0], scores[nt][1]));
                block_maximum1    = fmaxf(block_maximum1, fmaxf(scores[nt][2], scores[nt][3]));
            }
            block_maximum0            = warp_max<4>(block_maximum0, 0xffffffffU);
            block_maximum1            = warp_max<4>(block_maximum1, 0xffffffffU);
            const float next_maximum0 = fmaxf(maximum0, block_maximum0);
            const float next_maximum1 = fmaxf(maximum1, block_maximum1);
            const float scaled_maximum0 =
                next_maximum0 > -INFINITY ? next_maximum0 * kScaleLog2 : 0.0F;
            const float scaled_maximum1 =
                next_maximum1 > -INFINITY ? next_maximum1 * kScaleLog2 : 0.0F;
            // A tile with no live key is an exact identity: rescaling by
            // exp2(fma(max, s, -max*s)) could round to a neighbour of 1 and drift the
            // accumulators on every padded selection tile, which made the dense and
            // selected routes differ by one ULP chain. Keep the scale exactly one.
            previous_scale0  = block_maximum0 > -INFINITY
                                   ? exp2_approx(__fmaf_rn(maximum0, kScaleLog2, -scaled_maximum0))
                                   : 1.0F;
            previous_scale1  = block_maximum1 > -INFINITY
                                   ? exp2_approx(__fmaf_rn(maximum1, kScaleLog2, -scaled_maximum1))
                                   : 1.0F;
            float block_sum0 = 0.0F;
            float block_sum1 = 0.0F;
#pragma unroll
            for (int nt = 0; nt < kQkTiles; ++nt) {
                const float p00 =
                    scores[nt][0] > -INFINITY
                        ? exp2_approx(__fmaf_rn(scores[nt][0], kScaleLog2, -scaled_maximum0))
                        : 0.0F;
                const float p01 =
                    scores[nt][1] > -INFINITY
                        ? exp2_approx(__fmaf_rn(scores[nt][1], kScaleLog2, -scaled_maximum0))
                        : 0.0F;
                const float p10 =
                    scores[nt][2] > -INFINITY
                        ? exp2_approx(__fmaf_rn(scores[nt][2], kScaleLog2, -scaled_maximum1))
                        : 0.0F;
                const float p11 =
                    scores[nt][3] > -INFINITY
                        ? exp2_approx(__fmaf_rn(scores[nt][3], kScaleLog2, -scaled_maximum1))
                        : 0.0F;
                block_sum0 += p00 + p01;
                block_sum1 += p10 + p11;
                const int pk = nt >> 1;
                if ((nt & 1) == 0) {
                    probabilities[pk][0] = pack_bf16x2(p00, p01);
                    probabilities[pk][1] = pack_bf16x2(p10, p11);
                } else {
                    probabilities[pk][2] = pack_bf16x2(p00, p01);
                    probabilities[pk][3] = pack_bf16x2(p10, p11);
                }
            }
            denominator0 = __fmaf_rn(denominator0, previous_scale0, block_sum0);
            denominator1 = __fmaf_rn(denominator1, previous_scale1, block_sum1);
            maximum0     = next_maximum0;
            maximum1     = next_maximum1;
#pragma unroll
            for (int step = 0; step < kPvSteps; ++step) {
#pragma unroll
                for (int item = 0; item < 4; ++item) {
                    probability_shared[lane][step][item] = probabilities[step][item];
                }
            }
            previous_scale_shared[lane][0] = previous_scale0;
            previous_scale_shared[lane][1] = previous_scale1;
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < kPvTiles; ++nt) {
            accumulator[nt][0] *= previous_scale_shared[lane][0];
            accumulator[nt][1] *= previous_scale_shared[lane][0];
            accumulator[nt][2] *= previous_scale_shared[lane][1];
            accumulator[nt][3] *= previous_scale_shared[lane][1];
        }

        cp_wait<0>();
        __syncthreads();
        if (tile + 1 < tile_end) {
            stage_selected_qsa_tile<G, Fp8>(key_shared, staged_positions, key_pages, key_scales,
                                            indices, tables, logical_pages, table_row, kv_head,
                                            token, (tile + 1) * kPrefillColumns, item_count);
            cp_commit();
        }
        constexpr int kPvHalf  = kPvTiles / 2;
        constexpr int kPvLoads = kPvSteps * kPvHalf;
        unsigned vf[2][4];
        ldmatrix_x4_t(
            vf[0][0], vf[0][1], vf[0][2], vf[0][3],
            qsa_swz_addr(v_base, static_cast<unsigned>((warp * kPvTiles) << 4), v_a, v_r));
#pragma unroll
        for (int item = 0; item < kPvLoads; ++item) {
            const int step    = item / kPvHalf;
            const int nt      = (item % kPvHalf) * 2;
            const int current = item & 1;
            const int next    = current ^ 1;
            if (item + 1 < kPvLoads) {
                const int next_step = (item + 1) / kPvHalf;
                const int next_nt   = warp * kPvTiles + ((item + 1) % kPvHalf) * 2;
                ldmatrix_x4_t(vf[next][0], vf[next][1], vf[next][2], vf[next][3],
                              qsa_swz_addr(v_base + static_cast<unsigned>(next_step * 8192),
                                           static_cast<unsigned>(next_nt << 4), v_a, v_r));
            }
            mma_bf16(accumulator[nt][0], accumulator[nt][1], accumulator[nt][2], accumulator[nt][3],
                     probability_shared[lane][step][0], probability_shared[lane][step][1],
                     probability_shared[lane][step][2], probability_shared[lane][step][3],
                     vf[current][0], vf[current][1]);
            mma_bf16(accumulator[nt + 1][0], accumulator[nt + 1][1], accumulator[nt + 1][2],
                     accumulator[nt + 1][3], probability_shared[lane][step][0],
                     probability_shared[lane][step][1], probability_shared[lane][step][2],
                     probability_shared[lane][step][3], vf[current][2], vf[current][3]);
        }
    }

    if (warp == 0) {
        denominator0            = ninfer::ops::warp_sum<4>(denominator0, 0xffffffffU);
        denominator1            = ninfer::ops::warp_sum<4>(denominator1, 0xffffffffU);
        inverse_shared[lane][0] = denominator0 > 0.0F ? __frcp_rn(denominator0) : 0.0F;
        inverse_shared[lane][1] = denominator1 > 0.0F ? __frcp_rn(denominator1) : 0.0F;
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < kPvTiles; ++nt) {
        const int d = warp * (kHeadDim / kValueWarps) + nt * 8 + 2 * lid;
        if (gid < kHeadsPerKv) {
            const int head = kv_head * kHeadsPerKv + gid;
            if (num_splits == 1) {
                *reinterpret_cast<unsigned*>(
                    &output[d + kHeadDim *
                                    (head + static_cast<std::int64_t>(G::kQueryHeads) * token)]) =
                    pack_bf16x2(accumulator[nt][0] * inverse_shared[lane][0],
                                accumulator[nt][1] * inverse_shared[lane][0]);
            } else {
                const std::int64_t stats =
                    head + static_cast<std::int64_t>(G::kQueryHeads) *
                               (token + static_cast<std::int64_t>(tokens) * split);
                const std::int64_t base         = kHeadDim * stats;
                partial_numerator[base + d]     = accumulator[nt][0];
                partial_numerator[base + d + 1] = accumulator[nt][1];
            }
        }
        if (gid + 8 < kHeadsPerKv) {
            const int head = kv_head * kHeadsPerKv + gid + 8;
            if (num_splits == 1) {
                *reinterpret_cast<unsigned*>(
                    &output[d + kHeadDim *
                                    (head + static_cast<std::int64_t>(G::kQueryHeads) * token)]) =
                    pack_bf16x2(accumulator[nt][2] * inverse_shared[lane][1],
                                accumulator[nt][3] * inverse_shared[lane][1]);
            } else {
                const std::int64_t stats =
                    head + static_cast<std::int64_t>(G::kQueryHeads) *
                               (token + static_cast<std::int64_t>(tokens) * split);
                const std::int64_t base         = kHeadDim * stats;
                partial_numerator[base + d]     = accumulator[nt][2];
                partial_numerator[base + d + 1] = accumulator[nt][3];
            }
        }
    }
    if (num_splits > 1 && warp == 0 && lid == 0) {
        const std::int64_t split_base = static_cast<std::int64_t>(G::kQueryHeads) *
                                        (token + static_cast<std::int64_t>(tokens) * split);
        if (gid < kHeadsPerKv) {
            const int head                         = kv_head * kHeadsPerKv + gid;
            partial_maximum[split_base + head]     = maximum0 * (1.0F / 16.0F);
            partial_denominator[split_base + head] = denominator0;
        }
        if (gid + 8 < kHeadsPerKv) {
            const int head                         = kv_head * kHeadsPerKv + gid + 8;
            partial_maximum[split_base + head]     = maximum1 * (1.0F / 16.0F);
            partial_denominator[split_base + head] = denominator1;
        }
    }
}

template <class G>
__launch_bounds__(128, 1) __global__ void selected_attention_batched_bf16_kernel(
    const __nv_bfloat16* query, const __nv_bfloat16* key_pages, const __nv_bfloat16* value_pages,
    const int* indices, const int* tables, int logical_pages, const int* cache_positions,
    const int* valid_columns, const int* table_rows, int width, int tokens, int num_splits,
    float* partial_maximum, float* partial_denominator, float* partial_numerator,
    __nv_bfloat16* output) {
    selected_attention_batched_body<G, false>(
        query, key_pages, value_pages, nullptr, nullptr, indices, tables, logical_pages,
        cache_positions, valid_columns, table_rows, width, tokens, num_splits, partial_maximum,
        partial_denominator, partial_numerator, output);
}

template <class G>
__launch_bounds__(128, 1) __global__ void selected_attention_batched_fp8_kernel(
    const __nv_bfloat16* query, const std::uint8_t* key_pages, const std::uint8_t* value_pages,
    const __half* key_scales, const __half* value_scales, const int* indices, const int* tables,
    int logical_pages, const int* cache_positions, const int* valid_columns, const int* table_rows,
    int width, int tokens, int num_splits, float* partial_maximum, float* partial_denominator,
    float* partial_numerator, __nv_bfloat16* output) {
    selected_attention_batched_body<G, true>(
        query, key_pages, value_pages, key_scales, value_scales, indices, tables, logical_pages,
        cache_positions, valid_columns, table_rows, width, tokens, num_splits, partial_maximum,
        partial_denominator, partial_numerator, output);
}

constexpr int kMaxDecodeAttentionSplits = 64;
// The split-reduce kernel's block shape (independent of the geometry and the split block): one
// 128-thread block per (head, token) pair, so four warps each cover a quarter of the head width
// with two output elements per lane. The earlier 4-heads-per-block shape left the grid at
// `kQueryHeads / 4` blocks (four blocks, 2.4 % of the SM count at decode) and was latency-bound.
constexpr int kReduceWarps        = 4;
constexpr int kReduceWarpDims     = kHeadDim / kReduceWarps;
constexpr int kReduceItemsPerLane = kReduceWarpDims / 32;
static_assert(kReduceWarpDims * kReduceWarps == kHeadDim);
static_assert(kReduceItemsPerLane * 32 == kReduceWarpDims);

// Match the split-K profiles used by the reference vLLM Triton kernel for this
// target's two KV heads. In particular, four-row MTP verification uses 32
// splits rather than the single-token decode profile's 64 splits.
template <class G>
int decode_attention_splits(int tokens) {
    const int base_programs = tokens * G::kKvHeads;
    if (base_programs <= 4) { return 64; }
    if (base_programs < 32) { return 32; }
    if (base_programs <= 256) { return 8; }
    if (base_programs <= 512) { return 4; }
    return 1;
}

// Dense decode (every visible key selected) partitions each token's own sequence, so the split
// count follows the visible-key envelope instead of the 2051-slot selection width: enough
// 128-thread blocks for about eight per SM, and no split shorter than one 16-key tile.
template <class G>
int dense_decode_attention_splits(int tokens, std::uint32_t max_visible_keys) {
    const int blocks_per_split = G::kSplitHeadGroups * tokens;
    const int by_device        = std::max(1, 8 * device_sm_count() / blocks_per_split);
    const int by_work          = static_cast<int>((max_visible_keys + 15U) / 16U);
    return std::max(1, std::min({by_device, by_work, kMaxDecodeAttentionSplits}));
}

template <class G, bool Fp8>
__device__ __forceinline__ void selected_attention_split_body(
    const __nv_bfloat16* query, const void* key_pages, const void* value_pages,
    const __half* key_scales, const __half* value_scales, const int* indices, const int* tables,
    int logical_pages, const int* cache_positions, const int* valid_columns, const int* table_rows,
    int width, int tokens, float* partial_maximum, float* partial_denominator,
    float* partial_numerator, int num_splits) {
    constexpr int kTile    = 16;
    constexpr float kLog2E = 1.4426950408889634F;
    const int kv_head      = static_cast<int>(blockIdx.x);
    const int head       = kv_head * G::kSplitHeadsPerBlock + (static_cast<int>(threadIdx.x) >> 5);
    const int token      = static_cast<int>(blockIdx.y);
    const int split      = static_cast<int>(blockIdx.z);
    const int lane_id    = static_cast<int>(threadIdx.x) & 31;
    const int batch_lane = token / width;
    const int column     = token - batch_lane * width;
    const std::int64_t stats_offset =
        head + static_cast<std::int64_t>(G::kQueryHeads) *
                   (token + static_cast<std::int64_t>(tokens) * split);
    const std::int64_t numerator_base = kHeadDim * stats_offset;
    if (column >= valid_columns[batch_lane]) {
        if (lane_id == 0) {
            partial_maximum[stats_offset]     = -INFINITY;
            partial_denominator[stats_offset] = 0.0F;
        }
#pragma unroll
        for (int item = 0; item < 8; ++item) {
            partial_numerator[numerator_base + lane_id + 32 * item] = 0.0F;
        }
        return;
    }

    float q[8];
    float numerator[8] = {};
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int d = lane_id + 32 * item;
        q[item]     = __bfloat162float(
            query[d + kHeadDim * (head + static_cast<std::int64_t>(G::kQueryHeads) * token)]);
    }
    float maximum             = -INFINITY;
    float denominator         = 0.0F;
    const int sequence_length = cache_positions[token] + 1;
    const int item_count      = indices == nullptr ? sequence_length : kOutputWidth;
    // Partition whole 16-key tiles exactly as vLLM does. Dividing the raw item
    // count starts most splits at a different key and changes the reduction tree.
    const int num_tiles  = (item_count + kTile - 1) / kTile;
    const int item_begin = (split * num_tiles / num_splits) * kTile;
    const int item_end   = min(item_count, ((split + 1) * num_tiles / num_splits) * kTile);
    const int table_row  = table_rows[batch_lane];
    __shared__ __align__(16) __nv_bfloat16 staged_key[kTile][kHeadDim];
    __shared__ __align__(16) __nv_bfloat16 staged_value[kTile][kHeadDim];
    __shared__ int staged_positions[kTile];
    for (int tile_begin = item_begin; tile_begin < item_end; tile_begin += kTile) {
        const int tile_size = min(kTile, item_end - tile_begin);
        if (threadIdx.x < tile_size) {
            staged_positions[threadIdx.x] =
                indices == nullptr ? tile_begin + static_cast<int>(threadIdx.x)
                                   : indices[tile_begin + static_cast<int>(threadIdx.x) +
                                             static_cast<std::int64_t>(kOutputWidth) * token];
        }
        __syncthreads();
        // Stage the tile's key and value rows in 16-byte pieces: one page lookup per piece instead
        // of per element, and the same per-element dequantization, so the staged BF16 values are
        // unchanged.
        constexpr int kPieceElements = Fp8 ? 16 : 8;
        constexpr int kPiecesPerRow  = kHeadDim / kPieceElements;
        for (int task = static_cast<int>(threadIdx.x); task < 2 * tile_size * kPiecesPerRow;
             task += static_cast<int>(blockDim.x)) {
            const bool is_value   = task >= tile_size * kPiecesPerRow;
            const int row_task    = is_value ? task - tile_size * kPiecesPerRow : task;
            const int item        = row_task / kPiecesPerRow;
            const int d0          = (row_task - item * kPiecesPerRow) * kPieceElements;
            __nv_bfloat16* staged = is_value ? &staged_value[item][d0] : &staged_key[item][d0];
            const int position    = staged_positions[item];
            if (position < 0) {
#pragma unroll
                for (int e = 0; e < kPieceElements; ++e) { staged[e] = __float2bfloat16_rn(0.0F); }
                continue;
            }
            const int page = physical_page(tables, logical_pages, table_row, position);
            const std::int64_t row_index =
                position % kPagedKVPageSize +
                static_cast<std::int64_t>(kPagedKVPageSize) * (kv_head + G::kKvHeads * page);
            const std::int64_t offset = d0 + static_cast<std::int64_t>(kHeadDim) * row_index;
            if constexpr (Fp8) {
                const auto* pages =
                    static_cast<const std::uint8_t*>(is_value ? value_pages : key_pages);
                const __half scale = (is_value ? value_scales : key_scales)[row_index];
                const uint4 codes  = *reinterpret_cast<const uint4*>(pages + offset);
                const auto* bytes  = reinterpret_cast<const std::uint8_t*>(&codes);
                __align__(16) __nv_bfloat16 converted[kPieceElements];
#pragma unroll
                for (int e = 0; e < kPieceElements; ++e) {
                    converted[e] =
                        __float2bfloat16_rn(kv_cache_fp8_dequant_code_to_float(bytes[e], scale));
                }
                reinterpret_cast<uint4*>(staged)[0] = reinterpret_cast<const uint4*>(converted)[0];
                reinterpret_cast<uint4*>(staged)[1] = reinterpret_cast<const uint4*>(converted)[1];
            } else {
                const auto* pages =
                    static_cast<const __nv_bfloat16*>(is_value ? value_pages : key_pages);
                *reinterpret_cast<uint4*>(staged) = *reinterpret_cast<const uint4*>(pages + offset);
            }
        }
        __syncthreads();
        float scores[kTile];
        float tile_maximum = -INFINITY;
        for (int position = 0; position < tile_size; ++position) {
            float score = 0.0F;
#pragma unroll
            for (int item = 0; item < 8; ++item) {
                score += q[item] * __bfloat162float(staged_key[position][lane_id + 32 * item]);
            }
            for (int offset = 16; offset != 0; offset >>= 1) {
                score += __shfl_down_sync(0xffffffffU, score, offset);
            }
            score            = staged_positions[position] >= 0
                                   ? __shfl_sync(0xffffffffU, score, 0) * (1.0F / 16.0F)
                                   : -INFINITY;
            scores[position] = score;
            tile_maximum     = fmaxf(tile_maximum, score);
        }
        if (tile_maximum == -INFINITY) {
            __syncthreads();
            continue;
        }
        const float next_maximum        = fmaxf(maximum, tile_maximum);
        const float scaled_next_maximum = next_maximum * kLog2E;
        const float previous_scale = exp2_approx(__fmaf_rn(maximum, kLog2E, -scaled_next_maximum));
        denominator *= previous_scale;
#pragma unroll
        for (int item = 0; item < 8; ++item) { numerator[item] *= previous_scale; }
        for (int position = 0; position < tile_size; ++position) {
            if (staged_positions[position] < 0) { continue; }
            const float current_scale =
                exp2_approx(__fmaf_rn(scores[position], kLog2E, -scaled_next_maximum));
            const float current_probability = __bfloat162float(__float2bfloat16_rn(current_scale));
#pragma unroll
            for (int item = 0; item < 8; ++item) {
                numerator[item] += current_probability *
                                   __bfloat162float(staged_value[position][lane_id + 32 * item]);
            }
            denominator += current_scale;
        }
        maximum = next_maximum;
        __syncthreads();
    }
    if (lane_id == 0) {
        partial_maximum[stats_offset]     = maximum;
        partial_denominator[stats_offset] = denominator;
    }
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        partial_numerator[numerator_base + lane_id + 32 * item] = numerator[item];
    }
}

template <class G>
__global__ void selected_attention_split_bf16_kernel(
    const __nv_bfloat16* query, const __nv_bfloat16* key_pages, const __nv_bfloat16* value_pages,
    const int* indices, const int* tables, int logical_pages, const int* cache_positions,
    const int* valid_columns, const int* table_rows, int width, int tokens, float* partial_maximum,
    float* partial_denominator, float* partial_numerator, int num_splits) {
    selected_attention_split_body<G, false>(
        query, key_pages, value_pages, nullptr, nullptr, indices, tables, logical_pages,
        cache_positions, valid_columns, table_rows, width, tokens, partial_maximum,
        partial_denominator, partial_numerator, num_splits);
}

template <class G>
__global__ void selected_attention_split_fp8_kernel(
    const __nv_bfloat16* query, const std::uint8_t* key_pages, const std::uint8_t* value_pages,
    const __half* key_scales, const __half* value_scales, const int* indices, const int* tables,
    int logical_pages, const int* cache_positions, const int* valid_columns, const int* table_rows,
    int width, int tokens, float* partial_maximum, float* partial_denominator,
    float* partial_numerator, int num_splits) {
    selected_attention_split_body<G, true>(
        query, key_pages, value_pages, key_scales, value_scales, indices, tables, logical_pages,
        cache_positions, valid_columns, table_rows, width, tokens, partial_maximum,
        partial_denominator, partial_numerator, num_splits);
}

template <class G>
__global__ void reduce_selected_attention_splits_kernel(
    const float* partial_maximum, const float* partial_denominator, const float* partial_numerator,
    const int* valid_columns, int width, int tokens, __nv_bfloat16* output, int num_splits) {
    const int head       = static_cast<int>(blockIdx.x);
    const int token      = static_cast<int>(blockIdx.y);
    const int lane_id    = static_cast<int>(threadIdx.x) & 31;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int dim_base   = warp * kReduceWarpDims + lane_id;
    const int batch_lane = token / width;
    const int column     = token - batch_lane * width;
    if (column >= valid_columns[batch_lane]) {
#pragma unroll
        for (int item = 0; item < kReduceItemsPerLane; ++item) {
            output[dim_base + 32 * item +
                   kHeadDim * (head + static_cast<std::int64_t>(G::kQueryHeads) * token)] =
                __float2bfloat16_rn(0.0F);
        }
        return;
    }
    constexpr float kLog2E = 1.4426950408889634F;
    float maximum          = -INFINITY;
#pragma unroll
    for (int split = 0; split < num_splits; ++split) {
        const std::int64_t stats_offset =
            head + static_cast<std::int64_t>(G::kQueryHeads) *
                       (token + static_cast<std::int64_t>(tokens) * split);
        maximum = fmaxf(maximum, partial_maximum[stats_offset]);
    }
    float denominator                    = 0.0F;
    float numerator[kReduceItemsPerLane] = {};
#pragma unroll
    for (int split = 0; split < num_splits; ++split) {
        const std::int64_t stats_offset =
            head + static_cast<std::int64_t>(G::kQueryHeads) *
                       (token + static_cast<std::int64_t>(tokens) * split);
        const float split_denominator = partial_denominator[stats_offset];
        // An empty split contributes exactly zero. Scaling it to zero instead of branching keeps
        // the numerator loads pipelined; the per-element serial split order is unchanged, so the
        // output is bit-identical to the branching form.
        const float scale =
            split_denominator == 0.0F
                ? 0.0F
                : exp2_approx(__fmaf_rn(partial_maximum[stats_offset], kLog2E, -maximum * kLog2E));
        denominator += split_denominator * scale;
        const std::int64_t numerator_base = kHeadDim * stats_offset;
#pragma unroll
        for (int item = 0; item < kReduceItemsPerLane; ++item) {
            numerator[item] += partial_numerator[numerator_base + dim_base + 32 * item] * scale;
        }
    }
#pragma unroll
    for (int item = 0; item < kReduceItemsPerLane; ++item) {
        output[dim_base + 32 * item +
               kHeadDim * (head + static_cast<std::int64_t>(G::kQueryHeads) * token)] =
            __float2bfloat16_rn(numerator[item] / denominator);
    }
}

} // namespace

void flash_next_expand_text_positions(const Tensor& positions, Tensor& mrope_positions,
                                      cudaStream_t stream) {
    const int width  = positions.ne[0];
    const int batch  = positions.ne[1];
    const int tokens = width * batch;
    if (tokens <= 0 || positions.dtype != DType::I32 || !positions.is_contiguous() ||
        positions.ne[2] != 1 || positions.ne[3] != 1 || mrope_positions.dtype != DType::I32 ||
        !mrope_positions.is_contiguous() || mrope_positions.ne[0] != width ||
        mrope_positions.ne[1] != batch || mrope_positions.ne[2] != 3 ||
        mrope_positions.ne[3] != 1) {
        throw std::invalid_argument("flash_next_expand_text_positions: invalid geometry");
    }
    expand_text_positions_kernel<<<(3 * tokens + 255) / 256, 256, 0, stream>>>(
        static_cast<const int*>(positions.data), static_cast<int*>(mrope_positions.data), tokens);
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
std::size_t qsa_workspace_capacity_bytes(std::int32_t tokens, std::uint32_t max_context) {
    if (tokens <= 0 || max_context == 0) {
        throw std::invalid_argument("Flash-Next QSA dimensions must be positive");
    }
    const std::uint64_t bf16   = static_cast<std::uint64_t>(tokens) *
                                 static_cast<std::uint64_t>(G::kBf16Rows) * sizeof(__nv_bfloat16);
    const std::uint64_t groups = (static_cast<std::uint64_t>(max_context) + kRatio - 1) / kRatio;
    // The capacity covers every call of up to `tokens` rows. Calls of at most 16 rows take the
    // decode route (hierarchical top-k scratch and split-attention partials), so those terms are
    // sized for min(tokens, 16) rows, including in a workspace sized for a longer prefill chunk.
    const std::uint64_t decode_rows =
        static_cast<std::uint64_t>(std::min<std::int32_t>(tokens, 16));
    const std::uint64_t hierarchy = decode_rows * 2 *
                                    ((groups + kTopkBlockItems - 1) / kTopkBlockItems) *
                                    kTopGroups * (sizeof(float) + sizeof(std::int32_t));
    const std::uint64_t select_rows =
        static_cast<std::uint64_t>(std::min<std::int32_t>(tokens, kQsaSelectWindow));
    const std::uint64_t selection =
        select_rows * (groups * sizeof(float) + kTopGroups * sizeof(std::int32_t)) + hierarchy;
    const std::uint64_t index_rows =
        static_cast<std::uint64_t>(std::min<std::int32_t>(tokens, kQsaAttnWindow));
    const std::uint64_t indices = index_rows * kOutputWidth * sizeof(std::int32_t);
    const std::uint64_t split_partials =
        decode_rows * kMaxDecodeAttentionSplits * G::kQueryHeads * (kHeadDim + 2) * sizeof(float);
    const std::uint64_t total = bf16 + indices + selection + split_partials + 16 * 256;
    if (total > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("Flash-Next QSA workspace size overflow");
    }
    return static_cast<std::size_t>(total);
}

template <class G>
std::size_t query_gate_workspace_capacity_bytes(std::int32_t tokens) {
    if (tokens <= 0) {
        throw std::invalid_argument("Flash-Next query/gate dimensions must be positive");
    }
    return static_cast<std::size_t>(tokens) * G::kPackedRows * sizeof(__nv_bfloat16) + 256;
}

template <class G>
void project_query_gate(const Tensor& input, const Weight& query_gate, Tensor& query, Tensor& gate,
                        MemoryArena& workspace, cudaStream_t stream, Bf16GemmContext* bf16_gemm) {
    const int tokens = input.ne[1];
    if (input.dtype != DType::BF16 || !input.is_contiguous() || input.ne[0] != G::kHidden ||
        tokens <= 0 || query.dtype != DType::BF16 || !query.is_contiguous() ||
        query.numel() != static_cast<std::int64_t>(G::kQuerySize) * tokens ||
        gate.dtype != DType::BF16 || !gate.is_contiguous() || gate.numel() != query.numel()) {
        throw std::invalid_argument("flash_next_project_query_gate: invalid tensor geometry");
    }
    require_weight(query_gate, G::kPackedRows, G::kHidden,
                   "flash_next_project_query_gate: invalid packed weight",
                   WeightFormats::Bf16Fp8OrMxfp8);
    if (tokens == 1 && (fp8_row_weight(query_gate) || query_gate.qtype == QType::BF16)) {
        if (fp8_row_weight(query_gate)) {
            detail::flash_next::launch_fp8_query_gate_decode<G::kPackedRows, G::kHidden,
                                                             G::kQuerySize>(input, query_gate,
                                                                            query, gate, stream);
        } else {
            detail::flash_next::launch_bf16_query_gate_decode(input, query_gate, query, gate,
                                                              stream);
        }
        return;
    }
    auto scope    = workspace.scope();
    Tensor packed = workspace.alloc(DType::BF16, {G::kPackedRows, tokens});
    linear(input, query_gate, packed, stream, bf16_gemm);
    const int blocks = static_cast<int>(std::min<std::int64_t>(4096, (query.numel() + 255) / 256));
    split_query_gate_kernel<G><<<blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(packed.data), static_cast<__nv_bfloat16*>(query.data),
        static_cast<__nv_bfloat16*>(gate.data), tokens);
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void flash_next_qsa_impl(const Tensor& input, const Tensor& cache_positions,
                         const Tensor& rope_positions, const Tensor& valid_columns,
                         const Tensor& table_rows, const FlashNextQsaWeights& weights,
                         PagedKVBatchLayerView cache, CausalAttentionExecutionEnvelope envelope,
                         Tensor& destination, MemoryArena& workspace, cudaStream_t stream,
                         Bf16GemmContext* bf16_gemm, FlashNextQsaIndexControl index_control) {
    NINFER_PERF_SCOPE(index_control.reused_indices != nullptr ? "qsa.reuse" : "qsa.select",
                      input.ne[1], cache_positions.ne[1], envelope.max_visible_keys,
                      flash_next_work::qsa(input.ne[1], index_control.reused_indices != nullptr,
                                           fp8_row_weight(weights.query_gate), G::kHidden,
                                           G::kQuerySize, G::kKvSize));

    const int width  = cache_positions.ne[0];
    const int batch  = cache_positions.ne[1];
    const int tokens = width * batch;
    if (input.dtype != DType::BF16 || !input.is_contiguous() || input.ne[0] != G::kHidden ||
        input.ne[1] != tokens || destination.dtype != DType::BF16 || !destination.is_contiguous() ||
        destination.ne[0] != G::kHidden || destination.ne[1] != tokens) {
        throw std::invalid_argument("flash_next_qsa: invalid input/output geometry");
    }
    if (cache_positions.dtype != DType::I32 || !cache_positions.is_contiguous() ||
        rope_positions.dtype != DType::I32 || !rope_positions.is_contiguous() ||
        rope_positions.ne[0] != width || rope_positions.ne[1] != batch ||
        rope_positions.ne[2] != 3 || valid_columns.dtype != DType::I32 ||
        valid_columns.ne[0] != batch || table_rows.dtype != DType::I32 ||
        table_rows.ne[0] != batch) {
        throw std::invalid_argument("flash_next_qsa: invalid position geometry");
    }
    const auto valid_indices = [tokens](const Tensor* tensor) {
        return tensor == nullptr ||
               (tensor->dtype == DType::I32 && tensor->is_contiguous() &&
                tensor->numel() == static_cast<std::int64_t>(kOutputWidth) * tokens);
    };
    if (!valid_indices(index_control.selected_indices) ||
        !valid_indices(index_control.reused_indices) ||
        (index_control.selected_indices != nullptr && index_control.reused_indices != nullptr)) {
        throw std::invalid_argument("flash_next_qsa: invalid index-sharing control");
    }
    const bool fp8_cache  = cache.storage == KvCacheStorage::Fp8E4M3Row256;
    const bool bf16_cache = cache.storage == KvCacheStorage::BFloat16KeyValue;
    const bool valid_primary =
        (bf16_cache && cache.k_pages.dtype == DType::BF16 && cache.v_pages.dtype == DType::BF16 &&
         cache.k_scale_pages.data == nullptr && cache.v_scale_pages.data == nullptr) ||
        (fp8_cache && cache.k_pages.dtype == DType::FP8_E4M3FN &&
         cache.v_pages.dtype == DType::FP8_E4M3FN && cache.k_scale_pages.dtype == DType::FP16 &&
         cache.v_scale_pages.dtype == DType::FP16 && cache.k_scale_pages.ne[0] == 1 &&
         cache.v_scale_pages.ne[0] == 1);
    if (!valid_primary || cache.k_pages.ne[0] != kHeadDim || cache.v_pages.ne[0] != kHeadDim ||
        cache.k_pages.ne[2] != G::kKvHeads || cache.v_pages.ne[2] != G::kKvHeads) {
        std::ostringstream message;
        message << "flash_next_qsa: invalid primary cache geometry: k dtype="
                << static_cast<int>(cache.k_pages.dtype) << " shape=[" << cache.k_pages.ne[0] << ','
                << cache.k_pages.ne[1] << ',' << cache.k_pages.ne[2] << ',' << cache.k_pages.ne[3]
                << "] v dtype=" << static_cast<int>(cache.v_pages.dtype) << " shape=["
                << cache.v_pages.ne[0] << ',' << cache.v_pages.ne[1] << ',' << cache.v_pages.ne[2]
                << ',' << cache.v_pages.ne[3] << ']';
        throw std::invalid_argument(message.str());
    }
    if (cache.auxiliary_pages.size() != 2 || cache.auxiliary_pages[0].dtype != DType::BF16 ||
        cache.auxiliary_pages[0].ne[0] != kIndexDim ||
        cache.auxiliary_pages[1].dtype != DType::I32 || cache.auxiliary_pages[1].ne[0] != 3) {
        std::ostringstream message;
        message << "flash_next_qsa: invalid auxiliary cache geometry: count="
                << cache.auxiliary_pages.size();
        for (const auto& page : cache.auxiliary_pages) {
            message << " [dtype=" << static_cast<int>(page.dtype) << " shape=[" << page.ne[0] << ','
                    << page.ne[1] << ',' << page.ne[2] << ',' << page.ne[3] << "]]";
        }
        throw std::invalid_argument(message.str());
    }
    require_weight(weights.query_gate, G::kPackedRows, G::kHidden,
                   "flash_next_qsa: invalid packed query/gate weight",
                   WeightFormats::Bf16Fp8OrMxfp8);
    require_weight(weights.key, G::kKvSize, G::kHidden, "flash_next_qsa: invalid key weight",
                   WeightFormats::Bf16Fp8OrMxfp8);
    require_weight(weights.value, G::kKvSize, G::kHidden, "flash_next_qsa: invalid value weight",
                   WeightFormats::Bf16Fp8OrMxfp8);
    require_weight(weights.output, G::kHidden, G::kQuerySize,
                   "flash_next_qsa: invalid output weight", WeightFormats::Bf16Fp8OrMxfp8);
    require_weight(weights.index_query, kIndexHeads * kIndexDim, G::kHidden,
                   "flash_next_qsa: invalid index query weight", WeightFormats::Bf16Fp8OrMxfp8);
    require_weight(weights.index_key, kIndexDim, G::kHidden,
                   "flash_next_qsa: invalid index key weight", WeightFormats::Bf16Fp8OrMxfp8);
    auto scope   = workspace.scope();
    Tensor query = workspace.alloc(DType::BF16, {G::kQuerySize, tokens});
    Tensor gate  = workspace.alloc(DType::BF16, {G::kQuerySize, tokens});
    Tensor key   = workspace.alloc(DType::BF16, {G::kKvSize, tokens});
    Tensor value = workspace.alloc(DType::BF16, {G::kKvSize, tokens});
    // Key, value and (when this layer selects its own indices) index-query projections share
    // one launch on the BF16 small-T route; each output is bitwise its separate projection.
    const bool select_indices = index_control.reused_indices == nullptr;
    Tensor index_query_projected;
    if (select_indices) {
        index_query_projected = workspace.alloc(DType::BF16, {kIndexHeads * kIndexDim, tokens});
    }
    Tensor index_key = workspace.alloc(DType::BF16, {kIndexDim, tokens});
    // The 35B FP8 decode set: the five projections are mutually independent, so they are chained
    // as programmatic dependents and overlap on the one stream (stage B3). The guard keeps every
    // other lane on the previous order and route: T > 1 prefill, the BF16 quality lane, the
    // 125B geometry and the reused-index path.
    const bool fp8_decode_set =
        tokens == 1 && select_indices && G::kHidden == 2048 && G::kQuerySize == 4096 &&
        G::kKvSize == 512 && kIndexHeads * kIndexDim == 512 && kIndexDim == 128 &&
        fp8_row_weight(weights.query_gate) && fp8_row_weight(weights.key) &&
        fp8_row_weight(weights.value) && fp8_row_weight(weights.index_query) &&
        fp8_row_weight(weights.index_key);
    if (fp8_decode_set) {
        detail::flash_next::launch_fp8_qsa_decode_projections(
            input, weights.key, weights.value, weights.index_query, weights.index_key,
            weights.query_gate, key, value, index_query_projected, index_key, query, gate, stream);
    } else {
        project_query_gate<G>(input, weights.query_gate, query, gate, workspace, stream, bf16_gemm);
        if (!select_indices || !detail::flash_next::launch_bf16_narrow_triple_small_t(
                                   input, weights.key, weights.value, weights.index_query, key,
                                   value, index_query_projected, stream)) {
            linear(input, weights.key, key, stream, bf16_gemm);
            linear(input, weights.value, value, stream, bf16_gemm);
            if (select_indices) {
                linear(input, weights.index_query, index_query_projected, stream, bf16_gemm);
            }
        }
        linear(input, weights.index_key, index_key, stream, bf16_gemm);
    }
    Tensor normalized_query       = workspace.alloc(DType::BF16, {G::kQuerySize, tokens});
    Tensor normalized_key         = workspace.alloc(DType::BF16, {G::kKvSize, tokens});
    Tensor query_heads            = query.view({kHeadDim, G::kQueryHeads, tokens});
    Tensor key_heads              = key.view({kHeadDim, G::kKvHeads, tokens});
    Tensor normalized_query_heads = normalized_query.view({kHeadDim, G::kQueryHeads, tokens});
    Tensor normalized_key_heads   = normalized_key.view({kHeadDim, G::kKvHeads, tokens});
    Tensor rope_view              = rope_positions.view({tokens, 3});
    // Stage C: one fused decode prepare (the reference's prepare_kernel shape) replaces the
    // norm/rope/Hadamard/index-query/append/compress launches for the 35B FP8 decode path. The
    // fused kernel calls the same device functions, so its outputs are bitwise the launches'.
    const bool fused_prepare = fp8_cache && select_indices && tokens == 1 && G::kHidden == 2048 &&
                               G::kQueryHeads == 16 && G::kKvHeads == 2;
    const int logical_pages  = cache.block_tables.ne[0];
    Tensor index_query;
    if (fused_prepare) {
        index_query = workspace.alloc(DType::BF16, {kIndexHeads * kIndexDim, tokens});
    }
    if (!fused_prepare) {
        rmsnorm(query_heads, weights.query_norm, 1.0e-6F, true, normalized_query_heads, stream);
        rmsnorm(key_heads, weights.key_norm, 1.0e-6F, true, normalized_key_heads, stream);
        rope(rope_view, 64, kTheta, normalized_query_heads, normalized_key_heads, stream);
    } else {
        constexpr int q_blocks = (G::kQueryHeads + 3) / 4;
        const int groups       = q_blocks + 1 + kIndexHeads;
        prepare_decode_kernel<G><<<dim3(groups, tokens), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(query.data),
            static_cast<const __nv_bfloat16*>(key.data),
            static_cast<const __nv_bfloat16*>(value.data),
            static_cast<const __nv_bfloat16*>(index_query_projected.data),
            static_cast<const __nv_bfloat16*>(index_key.data),
            static_cast<const __nv_bfloat16*>(weights.query_norm.data),
            static_cast<const __nv_bfloat16*>(weights.key_norm.data),
            static_cast<const __nv_bfloat16*>(weights.index_query_norm.data),
            static_cast<const __nv_bfloat16*>(weights.index_key_norm.data),
            static_cast<const int*>(rope_view.data), static_cast<const int*>(cache_positions.data),
            static_cast<const int*>(valid_columns.data), static_cast<const int*>(table_rows.data),
            width, batch, logical_pages, static_cast<const int*>(cache.block_tables.data),
            static_cast<std::uint8_t*>(cache.k_pages.data),
            static_cast<std::uint8_t*>(cache.v_pages.data),
            static_cast<__half*>(cache.k_scale_pages.data),
            static_cast<__half*>(cache.v_scale_pages.data),
            static_cast<__nv_bfloat16*>(cache.auxiliary_pages[0].data),
            static_cast<int*>(cache.auxiliary_pages[1].data),
            static_cast<__nv_bfloat16*>(normalized_query.data),
            static_cast<__nv_bfloat16*>(normalized_key.data),
            static_cast<__nv_bfloat16*>(index_query.data), tokens);
        CUDA_CHECK(cudaGetLastError());
    }
    if (const char* dd = std::getenv("NINFER_MTP_DUMP")) {
        static std::atomic<int> qsa_dump_n{0};
        if (ninfer_moe_parity_window.load(std::memory_order_relaxed) != 0 &&
            qsa_dump_n.fetch_add(1) == 0) {
            auto qdump = [&](const char* nm, const void* p, std::size_t by) {
                std::string path = std::string(dd) + "/" + nm + ".bin";
                if (FILE* f = fopen(path.c_str(), "wb"); f != nullptr) {
                    void* host = std::malloc(by);
                    CUDA_CHECK(cudaMemcpyAsync(host, p, by, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    fwrite(host, 1, by, f);
                    std::fclose(f);
                    std::free(host);
                }
            };
            qdump("q_nq", normalized_query.data, normalized_query.bytes());
            qdump("q_nk", normalized_key.data, normalized_key.bytes());
            qdump("q_gate", gate.data, gate.bytes());
            qdump("q_value", value.data, value.bytes());
            auto wdump = [&](const char* nm, const Weight& w) {
                std::fprintf(stderr, "[qsadump] %s qtype=%d bytes=%zu n=%d k=%d\n", nm,
                             static_cast<int>(w.qtype), w.payload_bytes, w.n, w.k);
                const void* wptr = w.qdata != nullptr ? w.qdata : w.payload;
                if (wptr != nullptr && w.payload_bytes > 0) {
                    qdump(("w_" + std::string(nm) + "_q").c_str(), wptr, w.payload_bytes);
                }
            };
            wdump("query_gate", weights.query_gate);
            wdump("key", weights.key);
            wdump("value", weights.value);
            wdump("output", weights.output);
            qdump("w_query_norm", weights.query_norm.data, weights.query_norm.bytes());
            qdump("w_key_norm", weights.key_norm.data, weights.key_norm.bytes());
        }
    }
    if (!fused_prepare) {
        if (fp8_cache) {
            hadamard_rows_kernel<<<tokens * G::kQueryHeads, 32, 0, stream>>>(
                static_cast<__nv_bfloat16*>(normalized_query.data), tokens * G::kQueryHeads);
            if (const char* hd = std::getenv("NINFER_MTP_DUMP")) {
                static std::atomic<int> had_dump{0};
                if (ninfer_moe_parity_window.load(std::memory_order_relaxed) != 0 &&
                    had_dump.fetch_add(1) == 0) {
                    std::string path = std::string(hd) + "/q_hq.bin";
                    if (FILE* f = fopen(path.c_str(), "wb"); f != nullptr) {
                        void* host = std::malloc(normalized_query.bytes());
                        CUDA_CHECK(cudaMemcpyAsync(host, normalized_query.data,
                                                   normalized_query.bytes(), cudaMemcpyDeviceToHost,
                                                   stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        fwrite(host, 1, normalized_query.bytes(), f);
                        std::fclose(f);
                        std::free(host);
                    }
                }
            }
        }
        if (select_indices) {
            index_query = workspace.alloc(DType::BF16, {kIndexHeads * kIndexDim, tokens});
            prepare_index_query_kernel<<<dim3(kIndexHeads, tokens), kIndexDim, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(index_query_projected.data),
                static_cast<const __nv_bfloat16*>(weights.index_query_norm.data),
                static_cast<const int*>(rope_view.data), tokens,
                static_cast<__nv_bfloat16*>(index_query.data));
        }
        if (fp8_cache) {
            append_cache_fp8_kernel<G><<<tokens, 64, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(normalized_key.data),
                static_cast<const __nv_bfloat16*>(value.data),
                static_cast<const __nv_bfloat16*>(index_key.data),
                static_cast<const int*>(cache_positions.data),
                static_cast<const int*>(rope_view.data),
                static_cast<const int*>(valid_columns.data),
                static_cast<const int*>(table_rows.data), width, batch, logical_pages,
                static_cast<const int*>(cache.block_tables.data),
                static_cast<std::uint8_t*>(cache.k_pages.data),
                static_cast<std::uint8_t*>(cache.v_pages.data),
                static_cast<__half*>(cache.k_scale_pages.data),
                static_cast<__half*>(cache.v_scale_pages.data),
                static_cast<__nv_bfloat16*>(cache.auxiliary_pages[0].data),
                static_cast<int*>(cache.auxiliary_pages[1].data));
        } else {
            append_cache_kernel<G><<<tokens, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(normalized_key.data),
                static_cast<const __nv_bfloat16*>(value.data),
                static_cast<const __nv_bfloat16*>(index_key.data),
                static_cast<const int*>(cache_positions.data),
                static_cast<const int*>(rope_view.data),
                static_cast<const int*>(valid_columns.data),
                static_cast<const int*>(table_rows.data), width, batch, logical_pages,
                static_cast<const int*>(cache.block_tables.data),
                static_cast<__nv_bfloat16*>(cache.k_pages.data),
                static_cast<__nv_bfloat16*>(cache.v_pages.data),
                static_cast<__nv_bfloat16*>(cache.auxiliary_pages[0].data),
                static_cast<int*>(cache.auxiliary_pages[1].data));
        }
        compress_index_groups_kernel<<<tokens, kIndexDim, 0, stream>>>(
            static_cast<__nv_bfloat16*>(cache.auxiliary_pages[0].data),
            static_cast<const int*>(cache.auxiliary_pages[1].data),
            static_cast<const __nv_bfloat16*>(weights.index_key_norm.data),
            static_cast<const int*>(cache_positions.data),
            static_cast<const int*>(valid_columns.data), static_cast<const int*>(table_rows.data),
            width, batch, logical_pages, static_cast<const int*>(cache.block_tables.data));
    }
    if (envelope.max_visible_keys == 0 ||
        envelope.max_visible_keys > static_cast<std::uint32_t>(logical_pages * kPagedKVPageSize)) {
        throw std::invalid_argument("flash_next_qsa: invalid visibility envelope");
    }
    Tensor attention          = workspace.alloc(DType::BF16, {G::kQuerySize, tokens});
    const auto launch_batched = [&]<bool Fp8>(
                                    std::bool_constant<Fp8>, dim3 grid, const int* indices,
                                    int num_splits, float* partial_maximum,
                                    float* partial_denominator, float* partial_numerator,
                                    __nv_bfloat16* output, const __nv_bfloat16* query_data,
                                    const int* cache_positions_data, const int* valid_columns_data,
                                    const int* table_rows_data, int launch_width,
                                    int launch_tokens) {
        if constexpr (Fp8) {
            static const cudaError_t configured = cudaFuncSetAttribute(
                selected_attention_batched_fp8_kernel<G>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kPrefillSharedBytes);
            CUDA_CHECK(configured);
            selected_attention_batched_fp8_kernel<G><<<grid, 128, kPrefillSharedBytes, stream>>>(
                query_data, static_cast<const std::uint8_t*>(cache.k_pages.data),
                static_cast<const std::uint8_t*>(cache.v_pages.data),
                static_cast<const __half*>(cache.k_scale_pages.data),
                static_cast<const __half*>(cache.v_scale_pages.data), indices,
                static_cast<const int*>(cache.block_tables.data), logical_pages,
                cache_positions_data, valid_columns_data, table_rows_data, launch_width,
                launch_tokens, num_splits, partial_maximum, partial_denominator, partial_numerator,
                output);
        } else {
            static const cudaError_t configured = cudaFuncSetAttribute(
                selected_attention_batched_bf16_kernel<G>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kPrefillSharedBytes);
            CUDA_CHECK(configured);
            selected_attention_batched_bf16_kernel<G><<<grid, 128, kPrefillSharedBytes, stream>>>(
                query_data, static_cast<const __nv_bfloat16*>(cache.k_pages.data),
                static_cast<const __nv_bfloat16*>(cache.v_pages.data), indices,
                static_cast<const int*>(cache.block_tables.data), logical_pages,
                cache_positions_data, valid_columns_data, table_rows_data, launch_width,
                launch_tokens, num_splits, partial_maximum, partial_denominator, partial_numerator,
                output);
        }
    };
    const auto dispatch_batched =
        [&](dim3 grid, const int* indices, int num_splits, float* partial_maximum,
            float* partial_denominator, float* partial_numerator, __nv_bfloat16* output,
            const __nv_bfloat16* query_data, const int* cache_positions_data,
            const int* valid_columns_data, const int* table_rows_data, int launch_width,
            int launch_tokens) {
            if (fp8_cache) {
                launch_batched(std::true_type{}, grid, indices, num_splits, partial_maximum,
                               partial_denominator, partial_numerator, output, query_data,
                               cache_positions_data, valid_columns_data, table_rows_data,
                               launch_width, launch_tokens);
            } else {
                launch_batched(std::false_type{}, grid, indices, num_splits, partial_maximum,
                               partial_denominator, partial_numerator, output, query_data,
                               cache_positions_data, valid_columns_data, table_rows_data,
                               launch_width, launch_tokens);
            }
        };
    const auto launch_split = [&]<bool Fp8>(std::bool_constant<Fp8>, const int* indices,
                                            float* partial_maximum, float* partial_denominator,
                                            float* partial_numerator, int num_splits) {
        const dim3 grid(G::kKvHeads, tokens, num_splits);
        if constexpr (Fp8) {
            selected_attention_split_fp8_kernel<G>
                <<<grid, G::kSplitHeadsPerBlock * 32, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(normalized_query.data),
                    static_cast<const std::uint8_t*>(cache.k_pages.data),
                    static_cast<const std::uint8_t*>(cache.v_pages.data),
                    static_cast<const __half*>(cache.k_scale_pages.data),
                    static_cast<const __half*>(cache.v_scale_pages.data), indices,
                    static_cast<const int*>(cache.block_tables.data), logical_pages,
                    static_cast<const int*>(cache_positions.data),
                    static_cast<const int*>(valid_columns.data),
                    static_cast<const int*>(table_rows.data), width, tokens, partial_maximum,
                    partial_denominator, partial_numerator, num_splits);
        } else {
            selected_attention_split_bf16_kernel<G>
                <<<grid, G::kSplitHeadsPerBlock * 32, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(normalized_query.data),
                    static_cast<const __nv_bfloat16*>(cache.k_pages.data),
                    static_cast<const __nv_bfloat16*>(cache.v_pages.data), indices,
                    static_cast<const int*>(cache.block_tables.data), logical_pages,
                    static_cast<const int*>(cache_positions.data),
                    static_cast<const int*>(valid_columns.data),
                    static_cast<const int*>(table_rows.data), width, tokens, partial_maximum,
                    partial_denominator, partial_numerator, num_splits);
        }
    };
    const auto dispatch_split = [&](const int* indices, float* partial_maximum,
                                    float* partial_denominator, float* partial_numerator,
                                    int num_splits) {
        if (fp8_cache) {
            launch_split(std::true_type{}, indices, partial_maximum, partial_denominator,
                         partial_numerator, num_splits);
        } else {
            launch_split(std::false_type{}, indices, partial_maximum, partial_denominator,
                         partial_numerator, num_splits);
        }
    };
    const auto split_attention = [&](const int* indices, int num_splits) {
        Tensor partial_maximum = workspace.alloc(DType::FP32, {G::kQueryHeads, tokens, num_splits});
        Tensor partial_denominator =
            workspace.alloc(DType::FP32, {G::kQueryHeads, tokens, num_splits});
        Tensor partial_numerator =
            workspace.alloc(DType::FP32, {kHeadDim, G::kQueryHeads, tokens, num_splits});
        dispatch_split(indices, static_cast<float*>(partial_maximum.data),
                       static_cast<float*>(partial_denominator.data),
                       static_cast<float*>(partial_numerator.data), num_splits);
        if (const char* dd = std::getenv("NINFER_MTP_DUMP"); dd != nullptr && indices == nullptr) {
            static std::atomic<int> split_dump{0};
            if (ninfer_moe_parity_window.load(std::memory_order_relaxed) != 0 &&
                split_dump.fetch_add(1) == 0) {
                auto sdump = [&](const char* nm, const void* p, std::size_t by) {
                    std::string path = std::string(dd) + "/" + nm + ".bin";
                    if (FILE* f = fopen(path.c_str(), "wb"); f != nullptr) {
                        void* host = std::malloc(by);
                        CUDA_CHECK(cudaMemcpyAsync(host, p, by, cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        fwrite(host, 1, by, f);
                        std::fclose(f);
                        std::free(host);
                    }
                };
                sdump("sp_max", partial_maximum.data, partial_maximum.bytes());
                sdump("sp_den", partial_denominator.data, partial_denominator.bytes());
                sdump("sp_num", partial_numerator.data, partial_numerator.bytes());
                std::fprintf(stderr, "[qsa-split] num_splits=%d tokens=%d\n", num_splits, tokens);
            }
        }
        reduce_selected_attention_splits_kernel<G>
            <<<dim3(G::kQueryHeads, tokens), kReduceWarps * 32, 0, stream>>>(
                static_cast<const float*>(partial_maximum.data),
                static_cast<const float*>(partial_denominator.data),
                static_cast<const float*>(partial_numerator.data),
                static_cast<const int*>(valid_columns.data), width, tokens,
                static_cast<__nv_bfloat16*>(attention.data), num_splits);
    };
    const bool within_budget        = envelope.max_visible_keys <= kOutputWidth;
    bool batched_attention_launched = false;
    // Within the selection budget every causally visible key is selected, so index scoring and
    // top-k selection are skipped and attention reads positions directly: one batched kernel for
    // wide calls, the split kernel over each token's own sequence otherwise. A call that reuses
    // another call's selection keeps that selection below 17 tokens. The route depends only on
    // the envelope, so a CUDA Graph executable must not mix envelopes across the budget.
    if (within_budget && (tokens > 16 || index_control.reused_indices == nullptr)) {
        if (tokens > 16) {
            batched_attention_launched = true;
            if (tokens > kQsaAttnWindow) {
                for (int lane = 0; lane < batch; ++lane) {
                    for (int col0 = 0; col0 < width; col0 += kQsaAttnWindow) {
                        const int count  = std::min(kQsaAttnWindow, width - col0);
                        const int offset = lane * width + col0;
                        dispatch_batched(
                            dim3(count, G::kKvHeads), nullptr, 1, nullptr, nullptr, nullptr,
                            static_cast<__nv_bfloat16*>(attention.data) + G::kQuerySize * offset,
                            static_cast<const __nv_bfloat16*>(normalized_query.data) +
                                G::kQuerySize * offset,
                            static_cast<const int*>(cache_positions.data) + offset,
                            static_cast<const int*>(valid_columns.data) + lane,
                            static_cast<const int*>(table_rows.data) + lane, count, count);
                        CUDA_CHECK(cudaGetLastError());
                    }
                }
            } else {
                dispatch_batched(dim3(tokens, G::kKvHeads), nullptr, 1, nullptr, nullptr, nullptr,
                                 static_cast<__nv_bfloat16*>(attention.data),
                                 static_cast<const __nv_bfloat16*>(normalized_query.data),
                                 static_cast<const int*>(cache_positions.data),
                                 static_cast<const int*>(valid_columns.data),
                                 static_cast<const int*>(table_rows.data), width, tokens);
            }
        } else {
            split_attention(nullptr,
                            dense_decode_attention_splits<G>(tokens, envelope.max_visible_keys));
        }
        if (index_control.selected_indices != nullptr) {
            dense_indices_batched_kernel<<<dim3((kOutputWidth + 255) / 256, tokens), 256, 0,
                                           stream>>>(
                static_cast<const int*>(cache_positions.data),
                static_cast<const int*>(valid_columns.data), width,
                static_cast<int*>(index_control.selected_indices->data));
        }
        CUDA_CHECK(cudaGetLastError());
    } else {
        // Decode keeps a fixed launch extent across graph profiles.  Prompt
        // work uses only the causally reachable group frontier.
        Tensor indices;
        if (index_control.reused_indices != nullptr) {
            indices = index_control.reused_indices->view({kOutputWidth, tokens});
        } else if (index_control.selected_indices != nullptr) {
            indices = index_control.selected_indices->view({kOutputWidth, tokens});
        } else {
            // The windowed prefill path consumes each window's indices immediately, so the
            // internal slab is [2051, min(tokens, window)]; external index tensors stay full.
            const int index_rows = std::min(tokens, kQsaAttnWindow);
            indices              = workspace.alloc(DType::I32, {kOutputWidth, index_rows});
        }
        const int score_stride =
            tokens == 1 ? std::max(1, logical_pages * kPagedKVPageSize / kRatio)
                        : std::max(1, static_cast<int>(envelope.max_visible_keys / kRatio));
        const int group_extent = std::max(1, static_cast<int>(envelope.max_visible_keys / kRatio));
        bool hierarchical_selection = false;
        if (index_control.reused_indices == nullptr) {
            // Selection is per query token; the scores and selected-group slabs are sized for
            // a token window and reused across windows. The full indices slab stays [2051,tokens]
            // because the batched attention launch consumes all columns together.
            const int window_rows  = std::min(tokens, kQsaSelectWindow);
            Tensor scores          = workspace.alloc(DType::FP32, {score_stride, window_rows});
            Tensor selected_groups = workspace.alloc(DType::I32, {kTopGroups, window_rows});
            // The scalar warp scorer wins for short decode frontiers. Once the compressed frontier
            // is large, its FP32 dot products dominate token latency; the padded tensor-core scorer
            // amortizes its fixed staging cost and is substantially faster even for one query.
            const bool tensor_score = tokens > 16 || group_extent >= 8192;
            hierarchical_selection  = tokens <= 16 && group_extent >= 8192;
            // Persistent-top-k collection order is part of the multi-token
            // verification reduction profile. Single-token decode has no MTP
            // acceptance dependency on it and emits final indices directly.
            const bool persistent_collection_order = tokens > 1 && tokens <= 16;
            const auto run_score                   = [&](int offset, int count, int lane_groups) {
                if (tensor_score) {
                    static const cudaError_t score_configured = cudaFuncSetAttribute(
                        score_groups_mma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                        kScoreSharedBytes);
                    CUDA_CHECK(score_configured);
                    const int score_blocks =
                        (group_extent + kScoreColumns * kScoreTilesPerBlock - 1) /
                        (kScoreColumns * kScoreTilesPerBlock);
                    const int grid_y = lane_groups > 0 ? batch * lane_groups : (count + 3) / 4;
                    score_groups_mma_kernel<<<dim3(score_blocks, grid_y), 64, kScoreSharedBytes,
                                              stream>>>(
                        static_cast<const __nv_bfloat16*>(index_query.data),
                        static_cast<const __nv_bfloat16*>(cache.auxiliary_pages[0].data),
                        static_cast<const int*>(cache.block_tables.data), logical_pages,
                        static_cast<const int*>(cache_positions.data),
                        static_cast<const int*>(valid_columns.data),
                        static_cast<const int*>(table_rows.data), width, tokens, offset, count,
                        lane_groups, group_extent, score_stride, static_cast<float*>(scores.data));
                } else {
                    // Persistent wave cap: 3 blocks per SM of the active device
                    // (510 on the 5090). The kernel strides groups by gridDim.x,
                    // so any grid is correct. The scalar scorer is only reached for
                    // short decode frontiers (tokens <= 16), so it is never windowed.
                    const int score_blocks =
                        std::min(3 * device_sm_count(), (group_extent + 7) / 8);
                    score_groups_batched_kernel<<<dim3(score_blocks, count), 256, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(index_query.data),
                        static_cast<const __nv_bfloat16*>(cache.auxiliary_pages[0].data),
                        static_cast<const int*>(cache.block_tables.data), logical_pages,
                        static_cast<const int*>(cache_positions.data),
                        static_cast<const int*>(valid_columns.data),
                        static_cast<const int*>(table_rows.data), width, tokens, group_extent,
                        score_stride, static_cast<float*>(scores.data));
                }
            };
            if (tokens > kQsaSelectWindow) {
                // Prefill windows are contiguous token ranges that never cross a batch lane.
                // Selection runs in 256-token windows; the resulting indices fill one
                // attention chunk (1024 tokens) whose attention launch runs once per chunk.
                batched_attention_launched  = true;
                const bool external_indices = index_control.selected_indices != nullptr;
                for (int lane = 0; lane < batch; ++lane) {
                    for (int col0 = 0; col0 < width; col0 += kQsaAttnWindow) {
                        const int attn_count  = std::min(kQsaAttnWindow, width - col0);
                        const int attn_offset = lane * width + col0;
                        for (int sub = 0; sub < attn_count; sub += kQsaSelectWindow) {
                            const int count  = std::min(kQsaSelectWindow, attn_count - sub);
                            const int offset = attn_offset + sub;
                            run_score(offset, count, 0);
                            select_top_groups_kernel<<<count, 256, 0, stream>>>(
                                static_cast<const float*>(scores.data),
                                static_cast<const int*>(cache_positions.data), offset, score_stride,
                                group_extent, static_cast<int*>(selected_groups.data));
                            expand_indices_batched_kernel<<<dim3((kOutputWidth + 255) / 256, count),
                                                            256, 0, stream>>>(
                                static_cast<const int*>(selected_groups.data),
                                static_cast<const int*>(cache_positions.data),
                                static_cast<const int*>(valid_columns.data), width, offset,
                                external_indices ? offset : sub, static_cast<int*>(indices.data));
                            CUDA_CHECK(cudaGetLastError());
                        }
                        const int* window_indices =
                            static_cast<const int*>(indices.data) +
                            (external_indices
                                 ? static_cast<std::int64_t>(kOutputWidth) * attn_offset
                                 : 0);
                        dispatch_batched(dim3(attn_count, G::kKvHeads), window_indices, 1, nullptr,
                                         nullptr, nullptr,
                                         static_cast<__nv_bfloat16*>(attention.data) +
                                             G::kQuerySize * attn_offset,
                                         static_cast<const __nv_bfloat16*>(normalized_query.data) +
                                             G::kQuerySize * attn_offset,
                                         static_cast<const int*>(cache_positions.data) +
                                             attn_offset,
                                         static_cast<const int*>(valid_columns.data) + lane,
                                         static_cast<const int*>(table_rows.data) + lane,
                                         attn_count, attn_count);
                        CUDA_CHECK(cudaGetLastError());
                    }
                }
            } else {
                const int lane_groups = (width + 3) / 4;
                run_score(0, tokens, lane_groups);
                CUDA_CHECK(cudaGetLastError());
                if (hierarchical_selection) {
                    const int candidate_capacity =
                        ((group_extent + kTopkBlockItems - 1) / kTopkBlockItems) * kTopGroups;
                    Tensor candidate_scores[2] = {
                        workspace.alloc(DType::FP32, {candidate_capacity, tokens}),
                        workspace.alloc(DType::FP32, {candidate_capacity, tokens}),
                    };
                    Tensor candidate_indices[2] = {
                        workspace.alloc(DType::I32, {candidate_capacity, tokens}),
                        workspace.alloc(DType::I32, {candidate_capacity, tokens}),
                    };
                    const float* current_scores = static_cast<const float*>(scores.data);
                    const int* current_indices  = nullptr;
                    int current_count           = group_extent;
                    int current_stride          = score_stride;
                    int stage                   = 0;
                    while (current_count > kTopGroups) {
                        const int blocks = (current_count + kTopkBlockItems - 1) / kTopkBlockItems;
                        const int output_count = blocks * kTopGroups;
                        const bool final       = blocks == 1;
                        float* next_scores =
                            final ? static_cast<float*>(scores.data)
                                  : static_cast<float*>(candidate_scores[stage & 1].data);
                        int* next_indices =
                            final ? static_cast<int*>(persistent_collection_order
                                                          ? selected_groups.data
                                                          : indices.data)
                                  : static_cast<int*>(candidate_indices[stage & 1].data);
                        const int output_stride = output_count;
                        hierarchical_top_groups_kernel<<<dim3(blocks, tokens), kTopkBlockThreads, 0,
                                                         stream>>>(
                            current_scores, current_indices, current_count, current_stride,
                            next_scores, next_indices, output_stride,
                            static_cast<const int*>(cache_positions.data),
                            static_cast<const int*>(valid_columns.data), width, stage,
                            final && !persistent_collection_order);
                        if (final) { break; }
                        current_scores  = next_scores;
                        current_indices = next_indices;
                        current_count   = output_count;
                        current_stride  = output_count;
                        ++stage;
                    }
                } else {
                    select_top_groups_kernel<<<tokens, 256, 0, stream>>>(
                        static_cast<const float*>(scores.data),
                        static_cast<const int*>(cache_positions.data), 0, score_stride,
                        group_extent, static_cast<int*>(selected_groups.data));
                }
                CUDA_CHECK(cudaGetLastError());
                if (!hierarchical_selection || persistent_collection_order) {
                    if (persistent_collection_order) {
                        order_groups_like_persistent_topk_kernel<<<tokens, kTopkBlockThreads, 0,
                                                                   stream>>>(
                            static_cast<int*>(selected_groups.data),
                            static_cast<const int*>(cache_positions.data), group_extent);
                    }
                    expand_indices_batched_kernel<<<dim3((kOutputWidth + 255) / 256, tokens), 256,
                                                    0, stream>>>(
                        static_cast<const int*>(selected_groups.data),
                        static_cast<const int*>(cache_positions.data),
                        static_cast<const int*>(valid_columns.data), width, 0, 0,
                        static_cast<int*>(indices.data));
                }
            }
        }
        if (tokens <= 16 && within_budget) {
            // Reused selection within the budget: its 2051 slots hold every visible key.
            split_attention(static_cast<const int*>(indices.data), kMaxDecodeAttentionSplits);
        } else if (tokens <= 16) {
            const int num_splits = decode_attention_splits<G>(tokens);
            Tensor partial_maximum =
                workspace.alloc(DType::FP32, {G::kQueryHeads, tokens, num_splits});
            Tensor partial_denominator =
                workspace.alloc(DType::FP32, {G::kQueryHeads, tokens, num_splits});
            Tensor partial_numerator =
                workspace.alloc(DType::FP32, {kHeadDim, G::kQueryHeads, tokens, num_splits});
            dispatch_batched(dim3(tokens, G::kKvHeads, num_splits),
                             static_cast<const int*>(indices.data), num_splits,
                             static_cast<float*>(partial_maximum.data),
                             static_cast<float*>(partial_denominator.data),
                             static_cast<float*>(partial_numerator.data),
                             static_cast<__nv_bfloat16*>(attention.data),
                             static_cast<const __nv_bfloat16*>(normalized_query.data),
                             static_cast<const int*>(cache_positions.data),
                             static_cast<const int*>(valid_columns.data),
                             static_cast<const int*>(table_rows.data), width, tokens);
            reduce_selected_attention_splits_kernel<G>
                <<<dim3(G::kQueryHeads, tokens), kReduceWarps * 32, 0, stream>>>(
                    static_cast<const float*>(partial_maximum.data),
                    static_cast<const float*>(partial_denominator.data),
                    static_cast<const float*>(partial_numerator.data),
                    static_cast<const int*>(valid_columns.data), width, tokens,
                    static_cast<__nv_bfloat16*>(attention.data), num_splits);
        } else if (!batched_attention_launched) {
            dispatch_batched(dim3(tokens, G::kKvHeads), static_cast<const int*>(indices.data), 1,
                             nullptr, nullptr, nullptr, static_cast<__nv_bfloat16*>(attention.data),
                             static_cast<const __nv_bfloat16*>(normalized_query.data),
                             static_cast<const int*>(cache_positions.data),
                             static_cast<const int*>(valid_columns.data),
                             static_cast<const int*>(table_rows.data), width, tokens);
        }
    }
    Tensor attention_heads = attention.view({kHeadDim, G::kQueryHeads, tokens});
    Tensor gate_heads      = gate.view({kHeadDim, G::kQueryHeads, tokens});
    if (const char* dd = std::getenv("NINFER_MTP_DUMP")) {
        if (ninfer_moe_parity_window.load(std::memory_order_relaxed) != 0) {
            static std::atomic<int> tail_dump{0};
            if (tail_dump.fetch_add(1) == 0) {
                auto tdump = [&](const char* nm, const void* p, std::size_t by) {
                    std::string path = std::string(dd) + "/" + nm + ".bin";
                    if (FILE* f = fopen(path.c_str(), "wb"); f != nullptr) {
                        void* host = std::malloc(by);
                        CUDA_CHECK(cudaMemcpyAsync(host, p, by, cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        fwrite(host, 1, by, f);
                        std::fclose(f);
                        std::free(host);
                    }
                };
                tdump("t_attention", attention.data, attention.bytes());
                tdump("t_gate", gate.data, gate.bytes());
            }
        }
    }
    sigmoid_mul(gate_heads, attention_heads, stream);
    if (const char* gd = std::getenv("NINFER_MTP_DUMP")) {
        static std::atomic<int> gated_dump{0};
        if (ninfer_moe_parity_window.load(std::memory_order_relaxed) != 0 &&
            gated_dump.fetch_add(1) == 0) {
            std::string path = std::string(gd) + "/t_gated.bin";
            if (FILE* f = fopen(path.c_str(), "wb"); f != nullptr) {
                void* host = std::malloc(attention.bytes());
                CUDA_CHECK(cudaMemcpyAsync(host, attention.data, attention.bytes(),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                fwrite(host, 1, attention.bytes(), f);
                std::fclose(f);
                std::free(host);
            }
        }
    }
    linear(attention, weights.output, destination, stream, bf16_gemm);
    if (const char* gd = std::getenv("NINFER_MTP_DUMP")) {
        static std::atomic<int> dest_dump{0};
        if (ninfer_moe_parity_window.load(std::memory_order_relaxed) != 0 &&
            dest_dump.fetch_add(1) == 0) {
            std::string path = std::string(gd) + "/t_dest.bin";
            if (FILE* f = fopen(path.c_str(), "wb"); f != nullptr) {
                void* host = std::malloc(destination.bytes());
                CUDA_CHECK(cudaMemcpyAsync(host, destination.data, destination.bytes(),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                fwrite(host, 1, destination.bytes(), f);
                std::fclose(f);
                std::free(host);
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

// --- Public entries: geometry selection on the input width, mirroring the GDN route. ---

std::size_t flash_next_qsa_workspace_capacity_bytes(FlashNextQsaGeometry geometry,
                                                    std::int32_t tokens,
                                                    std::uint32_t max_context) {
    switch (geometry) {
    case FlashNextQsaGeometry::Flash2560_24x2:
        return qsa_workspace_capacity_bytes<Qsa125B>(tokens, max_context);
    case FlashNextQsaGeometry::Flash2048_16x2:
        return qsa_workspace_capacity_bytes<Qsa35B>(tokens, max_context);
    }
    throw std::invalid_argument("flash_next_qsa_workspace_capacity_bytes: unknown geometry");
}

// The geometry-neutral form is the maximum over the registered instances, so a workspace
// sized through it serves every fused QSA call of the given envelope.
std::size_t flash_next_qsa_workspace_capacity_bytes(std::int32_t tokens,
                                                    std::uint32_t max_context) {
    return std::max(qsa_workspace_capacity_bytes<Qsa125B>(tokens, max_context),
                    qsa_workspace_capacity_bytes<Qsa35B>(tokens, max_context));
}

std::size_t flash_next_query_gate_workspace_capacity_bytes(FlashNextQsaGeometry geometry,
                                                           std::int32_t tokens) {
    switch (geometry) {
    case FlashNextQsaGeometry::Flash2560_24x2:
        return query_gate_workspace_capacity_bytes<Qsa125B>(tokens);
    case FlashNextQsaGeometry::Flash2048_16x2:
        return query_gate_workspace_capacity_bytes<Qsa35B>(tokens);
    }
    throw std::invalid_argument("flash_next_query_gate_workspace_capacity_bytes: unknown geometry");
}

std::size_t flash_next_query_gate_workspace_capacity_bytes(std::int32_t tokens) {
    return std::max(query_gate_workspace_capacity_bytes<Qsa125B>(tokens),
                    query_gate_workspace_capacity_bytes<Qsa35B>(tokens));
}

void flash_next_project_query_gate(const Tensor& input, const Weight& query_gate, Tensor& query,
                                   Tensor& gate, MemoryArena& workspace, cudaStream_t stream,
                                   Bf16GemmContext* bf16_gemm) {
    if (input.ne[0] == Qsa125B::kHidden) {
        return project_query_gate<Qsa125B>(input, query_gate, query, gate, workspace, stream,
                                           bf16_gemm);
    }
    if (input.ne[0] == Qsa35B::kHidden) {
        return project_query_gate<Qsa35B>(input, query_gate, query, gate, workspace, stream,
                                          bf16_gemm);
    }
    throw std::invalid_argument("flash_next_project_query_gate: invalid tensor geometry");
}

void flash_next_qsa(const Tensor& input, const Tensor& cache_positions,
                    const Tensor& rope_positions, const Tensor& valid_columns,
                    const Tensor& table_rows, const FlashNextQsaWeights& weights,
                    PagedKVBatchLayerView cache, CausalAttentionExecutionEnvelope envelope,
                    Tensor& destination, MemoryArena& workspace, cudaStream_t stream,
                    Bf16GemmContext* bf16_gemm, FlashNextQsaIndexControl index_control) {
    if (input.ne[0] == Qsa125B::kHidden) {
        return flash_next_qsa_impl<Qsa125B>(input, cache_positions, rope_positions, valid_columns,
                                            table_rows, weights, cache, envelope, destination,
                                            workspace, stream, bf16_gemm, index_control);
    }
    if (input.ne[0] == Qsa35B::kHidden) {
        return flash_next_qsa_impl<Qsa35B>(input, cache_positions, rope_positions, valid_columns,
                                           table_rows, weights, cache, envelope, destination,
                                           workspace, stream, bf16_gemm, index_control);
    }
    throw std::invalid_argument("flash_next_qsa: invalid input/output geometry");
}

void flash_next_qsa_select_indices(const Tensor& indices, const Tensor& selectors,
                                   Tensor& destination, cudaStream_t stream) {
    const int width = indices.ne[1];
    const int batch = indices.ne[2];
    if (width <= 0 || batch <= 0 || indices.dtype != DType::I32 || !indices.is_contiguous() ||
        indices.ne[0] != kOutputWidth || selectors.dtype != DType::I32 ||
        !selectors.is_contiguous() || selectors.ne[0] != batch || destination.dtype != DType::I32 ||
        !destination.is_contiguous() || destination.ne[0] != kOutputWidth ||
        destination.ne[1] != batch) {
        throw std::invalid_argument("flash_next_qsa_select_indices: invalid geometry");
    }
    select_shared_indices_kernel<<<dim3((kOutputWidth + 255) / 256, batch), 256, 0, stream>>>(
        static_cast<const int*>(indices.data), static_cast<const int*>(selectors.data),
        static_cast<int*>(destination.data), width, batch);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
