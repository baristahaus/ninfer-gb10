#pragma once
#include "ops/linear/kernels/nvfp4/nvfp4_launch.h"
#include "ops/linear/kernels/nvfp4/nvfp4_a4_plan.h"

namespace ninfer::ops::detail {
struct Nvfp4LinearShape {
    std::int32_t n, k;
    Nvfp4Launch a16;
    void (*a4)(const Tensor&, const Weight&, Tensor&, Nvfp4A4Workspace, cudaStream_t);
    bool (*uses_a4)(std::int32_t min_tokens, std::int32_t max_tokens);
};

// The sharded 27B lane's MLP shapes: the fused gate_up half and one gate/up role.
// mlp/down at width 2: the Columns shard over 17408 halves K, so the rank presents 5120x8704 where
// width 1 presents 5120x17408.
} // namespace ninfer::ops::detail
