// S5B debug probe: compare the fused T=1 HC mix against the unfused T=2 route
// (token 0 of the same inputs). Per-token math is identical across the routes,
// so structural defects in the fused kernels show up as large pointwise errors.
#include "ninfer/ops/hyperconnection.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kStreams = 4;
constexpr int kHidden  = 2048;
constexpr int kHyper   = kStreams * kHidden;
constexpr int kRank    = 256;

std::uint32_t mix32(std::uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    return value ^ (value >> 16);
}

float pattern(std::uint32_t key, float magnitude) {
    return static_cast<float>(static_cast<std::int32_t>(mix32(key) % 2001U) - 1000) *
           (magnitude / 1000.0F);
}

Weight bf16_weight(const DeviceBuffer& storage, int rows, int columns) {
    Weight out{};
    out.payload = out.qdata = storage.data();
    out.payload_bytes       = storage.size();
    out.qtype               = QType::BF16;
    out.layout              = QuantLayout::Contiguous;
    out.n = out.shape[0] = out.padded_shape[0] = rows;
    out.k = out.shape[1] = out.padded_shape[1] = columns;
    out.ndim                                   = 2;
    return out;
}

DeviceBuffer bf16_pattern(std::size_t elements, std::uint32_t seed, float magnitude) {
    std::vector<std::uint16_t> bits(elements);
    for (std::size_t i = 0; i < elements; ++i) {
        bits[i] = f32_to_bf16(pattern(seed + static_cast<std::uint32_t>(i), magnitude));
    }
    return to_device(bits);
}

} // namespace

int main() {
    if (cuda_unavailable()) { return 77; }
    const int tokens = 2;
    // Token 0 uses seed 101..; token 1 uses seed +100000 so the slices differ.
    DeviceBuffer d_hyper = bf16_pattern(kHyper * tokens, 101U, 0.75F);
    DeviceBuffer d_norm  = bf16_pattern(kHyper, 103U, 0.125F);
    DeviceBuffer d_down  = bf16_pattern(static_cast<std::size_t>(kRank) * kHyper, 107U, 0.05F);
    DeviceBuffer d_up    = bf16_pattern(static_cast<std::size_t>(kHyper) * kRank, 109U, 0.05F);
    DeviceBuffer d_inject = bf16_pattern(static_cast<std::size_t>(kStreams) * kHyper, 113U, 0.01F);

    Tensor hyper_tensor(d_hyper.data(), cuda_environment().context.device(), DType::BF16,
                        {kHyper, tokens});
    Tensor norm_tensor(d_norm.data(), cuda_environment().context.device(), DType::BF16, {kHyper});
    GuardedDeviceBuffer d_block(kHidden * tokens * sizeof(std::uint16_t));
    GuardedDeviceBuffer d_injection(kStreams * tokens * sizeof(std::uint16_t));
    Tensor block_tensor(d_block.data(), cuda_environment().context.device(), DType::BF16,
                        {kHidden, tokens});
    Tensor injection_tensor(d_injection.data(), cuda_environment().context.device(), DType::BF16,
                            {kStreams, tokens});
    ops::HyperConnectionWeights weights{
        .norm      = norm_tensor,
        .down      = bf16_weight(d_down, kRank, kHyper),
        .up        = bf16_weight(d_up, kHyper, kRank),
        .injection = bf16_weight(d_inject, kStreams, kHyper),
    };
    // T=2 takes the unfused route.
    MemoryArena workspace(ops::hyperconnection_mix_workspace_capacity_bytes({kHidden, kRank},
                                                                           tokens, true));
    ops::hyperconnection_mix(hyper_tensor, weights, block_tensor, &injection_tensor, workspace,
                             cuda_environment().context.stream());
    cuda_synchronize();
    auto block2 = from_device<std::uint16_t>(d_block.data(), kHidden * tokens);
    auto inj2 = from_device<std::uint16_t>(d_injection.data(), kStreams * tokens);

    // Now T=1 on token 0's inputs: fresh buffers with token 0 slices.
    std::vector<std::uint16_t> hyper1(d_hyper.size() / sizeof(std::uint16_t));
    std::vector<std::uint16_t> all_hyper = from_device<std::uint16_t>(d_hyper.data(), kHyper * tokens);
    for (int i = 0; i < kHyper; ++i) { hyper1[i] = all_hyper[i]; }
    DeviceBuffer d_hyper1 = to_device(hyper1);
    Tensor hyper1_tensor(d_hyper1.data(), cuda_environment().context.device(), DType::BF16,
                         {kHyper, 1});
    GuardedDeviceBuffer d_block1(kHidden * sizeof(std::uint16_t));
    GuardedDeviceBuffer d_injection1(kStreams * sizeof(std::uint16_t));
    Tensor block1_tensor(d_block1.data(), cuda_environment().context.device(), DType::BF16,
                         {kHidden, 1});
    Tensor injection1_tensor(d_injection1.data(), cuda_environment().context.device(),
                             DType::BF16, {kStreams, 1});
    MemoryArena workspace1(
        ops::hyperconnection_mix_workspace_capacity_bytes({kHidden, kRank}, 1, true));
    ops::hyperconnection_mix(hyper1_tensor, weights, block1_tensor, &injection1_tensor,
                             workspace1, cuda_environment().context.stream());
    cuda_synchronize();
    auto block1 = from_device<std::uint16_t>(d_block1.data(), kHidden);
    auto inj1 = from_device<std::uint16_t>(d_injection1.data(), kStreams);

    int diff = 0;
    int first = -1;
    float max_abs = 0.0F;
    for (int i = 0; i < kHidden; ++i) {
        const float a = bf16_to_f32(block1[i]);
        const float b = bf16_to_f32(block2[i]);
        if (block1[i] != block2[i]) {
            ++diff;
            if (first < 0) first = i;
            const float d = std::fabs(a - b);
            if (d > max_abs) { max_abs = d; }
        }
    }
    std::printf("block diffs=%d/2048 first=%d max_abs=%g\n", diff, first, max_abs);
    for (int i = 0; i < kStreams; ++i) {
        std::printf("inj[%d] fused=%04x unfused=%04x (%g vs %g)\n", i, inj1[i], inj2[i],
                    bf16_to_f32(inj1[i]), bf16_to_f32(inj2[i]));
    }
    if (first >= 0) {
        for (int i = first; i < first + 4 && i < kHidden; ++i) {
            std::printf("  [%d] fused=%g unfused=%g\n", i, bf16_to_f32(block1[i]),
                        bf16_to_f32(block2[i]));
        }
    }
    return diff == 0 ? 0 : 1;
}
