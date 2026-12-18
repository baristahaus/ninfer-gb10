// The shared 64-byte swizzle for the staged-GEMM shared-memory tiles.
// Restored from the pre-common rowsplit copies (the Tier-0 0.10 deletion)
// — two live TUs (gdn_gating_proj/bf16, sparse_moe/prefill) depend on it
// transitively and were missed by the include repointing.
#pragma once

namespace ninfer::ops::detail {

__device__ __forceinline__ int gemm_swz64(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

} // namespace ninfer::ops::detail
