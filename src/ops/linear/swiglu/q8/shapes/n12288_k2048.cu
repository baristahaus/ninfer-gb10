#include "ops/common/cuda/memory.cuh"
#include "ops/linear/swiglu/q8/launch.cuh"
#include "ops/linear/kernels/q8/q8_instances.cuh"
#include "ops/linear/kernels/q8/q8_geometry.h"
#include <utility>

namespace ninfer::ops::detail {

// The DFlash2 draft MLP at the draft widths (5-7 columns at batch 1, 10-14 at batch 2). The
// small-token rungs shrink the token tile of the same 32x64 MMA schedule family the 64-token
// rung uses; the per-token K accumulation (BlockK chunks ascending, four k16 MMA steps per
// chunk) and the paired gate/up epilogue are unchanged, so the draft MLP outputs are bitwise
// the 64-token tile's — only the staging of dead token columns and their MMA work disappear.
LinearSwiGluLaunch select_q8_swiglu_n12288_k2048(int tokens) {
    if (tokens <= 8) return launch_q8_swiglu_mma<Q8A16MmaSchedule<32, 8, 64, 32, 8, 1, 4>>;
    if (tokens <= 16) return launch_q8_swiglu_mma<Q8A16MmaSchedule<32, 16, 64, 32, 8, 1, 3>>;
    if (tokens <= 64) return launch_q8_swiglu_mma<Q8A16MmaSchedule<32, 64, 64, 32, 16, 2, 3>>;
    if (tokens <= 80) return launch_q8_swiglu_mma<Q8A16MmaSchedule<32, 80, 64, 32, 16, 2, 3>>;
    if (tokens <= 96) return launch_q8_swiglu_mma<Q8A16MmaSchedule<32, 96, 64, 32, 16, 2, 2>>;
    if (tokens <= 128) return launch_q8_swiglu_mma<Q8A16MmaSchedule<64, 64, 64, 64, 16, 2, 2>>;
    if (tokens <= 192) return launch_q8_swiglu_mma<Q8A16MmaSchedule<32, 64, 64, 32, 16, 2, 3>>;
    if (tokens <= 240) return launch_q8_swiglu_mma<Q8A16MmaSchedule<128, 80, 64, 64, 16, 2, 2>>;
    if (tokens <= 255) return launch_q8_swiglu_mma<Q8A16MmaSchedule<32, 128, 64, 32, 16, 2, 2>>;
    if (tokens <= 256) return launch_q8_swiglu_mma<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
    if (tokens <= 264) return launch_q8_swiglu_mma<Q8A16MmaSchedule<64, 64, 64, 64, 16, 2, 2>>;
    if (tokens <= 288) return launch_q8_swiglu_mma<Q8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>;
    if (tokens <= 320) return launch_q8_swiglu_mma<Q8A16MmaSchedule<64, 64, 64, 64, 16, 2, 2>>;
    if (tokens <= 384) return launch_q8_swiglu_mma<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
    if (tokens <= 448) return launch_q8_swiglu_mma<Q8A16MmaSchedule<128, 64, 64, 64, 16, 2, 2>>;
    if (tokens <= 512) return launch_q8_swiglu_mma<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
    if (tokens <= 560) return launch_q8_swiglu_mma<Q8A16MmaSchedule<128, 80, 64, 64, 16, 2, 2>>;
    return launch_q8_swiglu_mma<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}
} // namespace ninfer::ops::detail
