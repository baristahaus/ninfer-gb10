#pragma once

#include "ops/moe/kernels/cuda/block_scaled/h2048_i512_e256_k8/launch.h"
#include "ops/moe/kernels/cuda/output.cuh"

namespace ninfer::ops::detail::moe_cuda::block_scaled::h2048_i512_e256_k8 {

// Reads the routed contribution of one (token, row) pair. The atomic path has
// already summed the coefficient-scaled rows; the strided path folds the
// coefficients here so a subset with unselected experts contributes nothing.
__device__ __forceinline__ float routed_value(int token, int row, const Storage& storage,
                                              const float* coefficients) {
    if (storage.routed_sum) { return storage.routed_sum[std::int64_t(token) * kHidden + row]; }
    float value = 0;
    // The pair rows are token-major: assignment = token*kTopK + j. The combine folds the
    // kTopK coefficients in assignment order, so the sum is independent of the grouped job
    // order and of which packed slot an expert's assignment landed in.
    const auto* pair_rows = static_cast<const __nv_bfloat16*>(storage.contributions_bf16);
    if (pair_rows != nullptr || storage.contributions != nullptr) {
#pragma unroll
        for (int j = 0; j < kTopK; ++j) {
            const int assignment = token * kTopK + j;
            // A subset leaves an unselected assignment out of the pair rows; `inverse` is
            // the grouping's membership map and is negative exactly for those.
            if (storage.groups.inverse != nullptr && storage.groups.inverse[assignment] < 0) {
                continue;
            }
            const std::int64_t index = std::int64_t(assignment) * kHidden + row;
            const float contribution = pair_rows != nullptr ? __bfloat162float(pair_rows[index])
                                                            : storage.contributions[index];
            value                    = fmaf(coefficients[assignment], contribution, value);
        }
    }
    return value;
}

} // namespace ninfer::ops::detail::moe_cuda::block_scaled::h2048_i512_e256_k8
