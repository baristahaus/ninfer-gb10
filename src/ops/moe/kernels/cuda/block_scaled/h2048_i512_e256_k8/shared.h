#pragma once

#include "ops/common/quant/integer.cuh"

#include <cstdint>

namespace ninfer::ops::detail::moe_cuda::block_scaled::h2048_i512_e256_k8 {

// Shared-expert Q8 group-32 row-split matrix: codes [N,K] int8, scales
// [N,K/32] FP16. The 35B loader builds the shared FFN in this format
// (prepare_linear_swiglu_weight), so both the standalone shared kernels and
// the NVFP4 vector kernels that fold the shared term decode it the same way.
struct Q8Matrix {
    const std::int8_t* codes;
    const __half* scales;

    __device__ __forceinline__ float scale(int row, int k, int K) const {
        return __half2float(
            scales[std::int64_t(row) *
                       (K / ninfer::ops::common::Q8RowSplitStorage::kGroupK) +
                   k / ninfer::ops::common::Q8RowSplitStorage::kGroupK]);
    }
};

// Operands for the fused decode path: shared gate/up and down weights, the
// FP32 shared activation buffer, and the per-token shared coefficient (beta).
struct SharedQ8 {
    Q8Matrix gate_up;
    Q8Matrix down;
    float* activation;
    const float* beta;
};

} // namespace ninfer::ops::detail::moe_cuda::block_scaled::h2048_i512_e256_k8
