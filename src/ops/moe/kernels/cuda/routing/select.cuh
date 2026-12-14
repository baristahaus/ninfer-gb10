#pragma once

#include "core/pdl.cuh"
#include "ops/moe/kernels/cuda/launch.h"
#include "ops/moe/kernels/cuda/routing/topk.cuh"

namespace ninfer::ops::detail::moe_cuda::routing {

// The acquire form of a programmatic consumer. PerThread is the shipped form (one gpu-scope
// fence per thread); PerCta does one fence in thread 0 and carries it to the CTA with the
// barrier; Bare is the reference's bare griddepcontrol.wait (no explicit acquire). Stage C's
// experiment selects the form; the stress harness is what decides whether a form is safe.
enum class SelectAcquire { PerThread, PerCta, Bare };

template <class Shape, bool Partial, bool FixedIndices = false,
          SelectAcquire Acquire = SelectAcquire::PerThread>
__global__ void select_routes(const float* scores, int* ids, float* alpha, float* beta,
                              bool programmatic) {
    __shared__ float reduced[Shape::control_rows], selected[Shape::top_k];
    const int token = blockIdx.x, tid = threadIdx.x;
    if (!tid && programmatic) { pdl::trigger_dependents(); }
    // Every path that reads the router's scores acquires first; the trigger above is what lets
    // the following gate/up launch dispatch behind this kernel.
    if (programmatic) {
        if constexpr (Acquire == SelectAcquire::PerThread) {
            pdl::wait_for_dependencies();
        } else if constexpr (Acquire == SelectAcquire::PerCta) {
            if (!tid) {
                cudaGridDependencySynchronize();
                __threadfence();
            }
            __syncthreads();
        } else {
            cudaGridDependencySynchronize();
        }
    }
    if constexpr (Partial) {
        for (int row = tid; row < Shape::control_rows; row += blockDim.x) {
            float sum = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                sum += scores[(std::int64_t(token) * Shape::control_rows + row) * 4 + p];
            }
            reduced[row] = sum;
        }
        __syncthreads();
    }
    if (tid < 32) {
        select_experts<Shape, FixedIndices>(
            Partial ? reduced : scores + std::int64_t(token) * Shape::score_rows,
            ids + token * Shape::top_k, alpha + token * Shape::top_k, beta + token, selected);
    }
}

} // namespace ninfer::ops::detail::moe_cuda::routing
