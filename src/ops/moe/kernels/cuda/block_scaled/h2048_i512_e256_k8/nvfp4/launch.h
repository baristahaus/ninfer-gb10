#pragma once

#include "ops/moe/kernels/cuda/block_scaled/launch.h"

namespace ninfer::ops::detail::moe_cuda::block_scaled::h2048_i512_e256_k8::nvfp4 {

void launch_input(const Tensor& x, const CudaSwiGLUExperts& experts, const Storage& storage,
                  CudaExecutionView execution, bool clear_counts);
void launch_experts(const Tensor& x, const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                    const Plan& plan, const Storage& storage, CudaExecutionView execution);
// shared selects the shared-expert path; fused folds its gate/down into the
// routed vector kernels (requires shared != nullptr and the FP32 Vector
// shared algorithm). Returns with the final destination written when fused.
void launch_vector(const Tensor& x, const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                   ExpertSubset subset, const ScaledSwiGLUTerm* shared, bool fused,
                   MoeEpilogue mode, Tensor& destination, const Storage& storage,
                   CudaExecutionView execution);
} // namespace ninfer::ops::detail::moe_cuda::block_scaled::h2048_i512_e256_k8::nvfp4
