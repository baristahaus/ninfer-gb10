#pragma once

#include "core/device.h"
#include "core/paged_kv_geometry.h"
#include "core/pdl.cuh"
#include "ops/softmax_attention/qsa/sparse_d/epilogue.cuh"
#include "ops/softmax_attention/qsa/sparse_d/merge.cuh"
#include "ops/softmax_attention/qsa/sparse_d/split_d.cuh"

namespace ninfer::ops::detail::qsa::split_d {

// The official's decode plan for this geometry (16 query heads, 2 KV heads, FP8 codes):
// 32-key tiles, four warps (two sequence x two dimension), 64 splits at T=1, and the
// dimension-merge consumer as a programmatic dependent.
inline constexpr int kKeyRows = 32, kWarps = 4, kMinBlocks = 4;

using SplitKernel =
    decltype(&sparse_gqa_split_d_kernel<KvCacheStorage::Fp8E4M3Row256, kKeyRows, kWarps,
                                        SparseGqaLoad::Aliased, kMinBlocks, false, false>);
inline constexpr int kSplitSharedBytes =
    sizeof(SparseGqaSplitDStorage<KvCacheStorage::Fp8E4M3Row256, kKeyRows, kWarps,
                                  SparseGqaLoad::Aliased, false>);

// One call per (token, kv head, split) CTA plus the dependent merge. The arguments are our
// tensors: FP8 code planes with one FP16 multiplier per 256-code row, an int32 logical page
// table, and the indexer's expanded four-token-aligned index array.
struct SplitDArguments {
    const __nv_bfloat16* query;
    const std::uint8_t* key_codes;
    const std::uint8_t* value_codes;
    const __half* key_scales;
    const __half* value_scales;
    const int* block_tables;
    int table_stride;
    const int* cache_positions;
    const int* valid_columns;
    const int* table_rows;
    const int* indices; // nullptr on the dense route (every visible key selected)
    int width, tokens, splits;
    float* partial_maximum;
    float* partial_denominator;
    float* partial_numerator;
    __nv_bfloat16* attention;
    std::int64_t page_bytes;       // per KV head pair: 2 * 64 rows * 256 codes
    std::int64_t scale_page_bytes; // 2 * 64 rows * 2 bytes
    int indices_stride;            // selected-token width of one token's index row
    cudaStream_t stream;
};

inline SparseGqaKernelArguments<EightHeadGeometry, false> make_arguments(const SplitDArguments& x) {
    SparseGqaKernelArguments<EightHeadGeometry, false> a{};
    a.query = x.query;
    a.gate  = nullptr; // the sigmoid kernel applies the gate after attention
    a.out   = x.attention;
    a.key   = SparseGqaPage{x.key_codes, 256, std::int64_t(kPagedKVPageSize) * 256, x.page_bytes};
    a.value = SparseGqaPage{x.value_codes, 256, std::int64_t(kPagedKVPageSize) * 256, x.page_bytes};
    a.key_scale       = SparseGqaPage{reinterpret_cast<const std::uint8_t*>(x.key_scales), 2,
                                      std::int64_t(kPagedKVPageSize) * 2, x.scale_page_bytes};
    a.value_scale     = SparseGqaPage{reinterpret_cast<const std::uint8_t*>(x.value_scales), 2,
                                      std::int64_t(kPagedKVPageSize) * 2, x.scale_page_bytes};
    a.positions       = x.cache_positions;
    a.valid           = x.valid_columns;
    a.table_rows      = x.table_rows;
    a.tables          = x.block_tables;
    a.ids             = x.indices;
    a.table_stride    = x.table_stride;
    a.indices_stride  = x.indices_stride;
    a.numerator       = x.partial_numerator;
    a.maximum         = x.partial_maximum;
    a.sum             = x.partial_denominator;
    a.tokens          = x.tokens;
    a.batch           = 1;
    a.splits          = x.splits;
    a.key_rows        = kKeyRows;
    a.begin           = 0;
    a.min_split_tiles = 1;
    a.direct_single   = true;
    a.union_tiles     = nullptr;
    return a;
}

inline void launch_split_d(const SplitDArguments& x) {
    static const cudaError_t configured = cudaFuncSetAttribute(
        sparse_gqa_split_d_kernel<KvCacheStorage::Fp8E4M3Row256, kKeyRows, kWarps,
                                  SparseGqaLoad::Aliased, kMinBlocks, false, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, kSplitSharedBytes);
    CUDA_CHECK(configured);
    const auto a = make_arguments(x);
    sparse_gqa_split_d_kernel<KvCacheStorage::Fp8E4M3Row256, kKeyRows, kWarps,
                              SparseGqaLoad::Aliased, kMinBlocks, false, false>
        <<<dim3(x.tokens * EightHeadGeometry::kv_heads, x.splits), kWarps * 32, kSplitSharedBytes,
           x.stream>>>(a, true);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(x.tokens * EightHeadGeometry::query_heads * 4), dim3(128), 0, x.stream},
        sparse_gqa_dimension_merge_kernel<KvCacheStorage::Fp8E4M3Row256>, a));
}

} // namespace ninfer::ops::detail::qsa::split_d
