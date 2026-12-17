#include "ops/common/cuda/memory.cuh"
#include "ops/linear/swiglu/q8/launch.cuh"
#include "ops/linear/kernels/q8/q8_instances.cuh"
#include "ops/linear/kernels/q8/q8_geometry.h"
#include <array>
#include <utility>

namespace ninfer::ops::detail {
namespace {

// The DFlash2 draft's gate/up projection (12288x2048 Q8): the shipped schedule spends a
// 64-token MMA tile on the 5-8 token draft rounds (8-10.7x wasted MMA and activation staging).
// The small-token ladder keeps the same kernel class, BlockK and per-token K chain, so every
// live token's result is bitwise the 64-token tile's; only the dead token columns are gone.
using Launch = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);

template <int BlockTokens>
void launch_tile(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    return launch_q8_swiglu_mma<Q8A16MmaSchedule<32, BlockTokens, 64, 16, 8, 2, 3>>(x, weight, out,
                                                                                    stream);
}

constexpr std::array<Launch, 7> kLaunchers{
    &launch_tile<8>,  &launch_tile<16>, &launch_tile<24>, &launch_tile<32>,
    &launch_tile<40>, &launch_tile<48>, &launch_tile<56>,
};

} // namespace

LinearSwiGluLaunch select_q8_swiglu_n12288_k2048(int tokens) {
    if (tokens <= 56) return kLaunchers[(tokens - 1) / 8];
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
