#pragma once

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/softmax_attention/qsa/sparse_d/arguments.h"

namespace ninfer::ops::detail::qsa::split_d {

// Our QSA applies the query gate in the separate sigmoid kernel that follows attention
// (sigmoid_mul over the gated projection), so the split-D route writes the raw attention
// value here. The official folds the gate into these stores; that is the one place the
// ported body differs from its source, and it keeps our graph node contract unchanged.
template <class Geometry, bool Ragged>
__device__ __forceinline__ void
sparse_gqa_store(const SparseGqaKernelArguments<Geometry, Ragged>& a, std::int64_t q, int h, int d,
                 float x, float y) {
    const auto offset                            = (q * a.query_heads + h) * 256 + d;
    *reinterpret_cast<unsigned*>(a.out + offset) = pack_bf16x2(x, y);
}

template <class Geometry, bool Ragged>
__device__ __forceinline__ void
sparse_gqa_store_vector(const SparseGqaKernelArguments<Geometry, Ragged>& a, std::int64_t q, int h,
                        const float (&values)[8]) {
    unsigned output[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) output[i] = pack_bf16x2(values[2 * i], values[2 * i + 1]);
    const auto offset = (q * a.query_heads + h) * 256 + threadIdx.x % 32 * 8;
    store_vec(a.out + offset, make_uint4(output[0], output[1], output[2], output[3]));
}

} // namespace ninfer::ops::detail::qsa::split_d
