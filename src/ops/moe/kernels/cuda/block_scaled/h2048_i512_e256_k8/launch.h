#pragma once

#include "ops/moe/kernels/cuda/block_scaled/launch.h"

namespace ninfer::ops::detail::moe_cuda::block_scaled::h2048_i512_e256_k8 {

// Qwen4-35B-A3B routed-expert geometry. Design authority:
// docs/designs/qwen4-on-q38fn.md ("upstream h2048_i512_e256_k8 MoE").
inline constexpr int kHidden = 2048, kIntermediate = 512, kExperts = 256, kTopK = 8;
inline constexpr int kScoreRows = (kExperts + 4) / 4 * 4;

// Plan, Groups, Storage and Preparation hold no geometry in their layout: one
// set describes every block-scaled shape. This shape reuses them, so a shape
// policy fills the same fields for 2048/512/256/8 as for 2560/640/512/10, and
// only this namespace's kernels and allocator read the constants above.
using block_scaled::Groups;
using block_scaled::Nvfp4CachePolicy;
using block_scaled::Nvfp4LoadSchedule;
using block_scaled::Nvfp4Pipeline;
using block_scaled::Nvfp4Tuning;
using block_scaled::Plan;
using block_scaled::Preparation;
using block_scaled::SharedAlgorithm;
using block_scaled::Storage;

void launch(const Tensor& x, const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
            ExpertSubset subset, const ScaledSwiGLUTerm* shared, MoeEpilogue mode,
            Tensor& destination, const Plan& plan, const Storage& storage,
            CudaExecutionView execution);

void launch_shared(const Tensor& x, const ScaledSwiGLUTerm& shared, const ExpertRoutes& routes,
                   MoeEpilogue mode, Tensor& destination, const Storage& storage, const Plan& plan,
                   CudaExecutionView execution);

// Overwrites job_experts/job_columns after gate/up has finished on the same stream.
void launch_column_jobs(Groups groups, int tokens, int columns, bool preserve_balanced,
                        CudaExecutionView execution);

} // namespace ninfer::ops::detail::moe_cuda::block_scaled::h2048_i512_e256_k8
