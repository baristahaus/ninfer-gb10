// S5B L4 validation probe: flash_next_gdn_batch_update with in-place conv-state slots
// (source == destination) vs disjoint slots. The fused gdn_conv_control kernel splits the
// conv4+SiLU of a qk head's rows across the tile blocks of its value-head group and writes the
// qk snapshot from the value_head == qk_head block only, while the other blocks of the group
// read those same qk history rows. With source == destination that is a cross-block read/write
// race; the pre-fusion snapshot kernel read and wrote each channel in the same thread.
#include "ninfer/ops/flash_next_gdn.h"
#include "ops/op_tester.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <tuple>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kQkHeads = 16;
constexpr int kHeadDim = 128;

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

std::uint32_t mix(std::uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    return value ^ (value >> 16);
}

float pattern(std::uint32_t key, float magnitude) {
    return static_cast<float>(static_cast<std::int32_t>(mix(key) % 2001U) - 1000) *
           (magnitude / 1000.0F);
}

DeviceBuffer bf16_pattern(std::size_t elements, std::uint32_t seed, float magnitude,
                          float offset = 0.0F) {
    std::vector<std::uint16_t> bits(elements);
    for (std::size_t i = 0; i < elements; ++i) {
        bits[i] = f32_to_bf16(offset + pattern(seed + static_cast<std::uint32_t>(i), magnitude));
    }
    return to_device(bits);
}

struct Result {
    std::vector<double> out;
    std::vector<std::uint16_t> conv;
    std::vector<float> recurrent;
};

Result run_case(int hidden, int value_heads, int convolution, bool inplace) {
    const int value = value_heads * kHeadDim;
    const int slots = inplace ? 1 : 2;
    const int src   = 0;
    const int dst   = inplace ? 0 : 1;

    DeviceBuffer d_a = bf16_pattern(static_cast<std::size_t>(value_heads) * hidden, 11U, 0.02F);
    DeviceBuffer d_b = bf16_pattern(static_cast<std::size_t>(value_heads) * hidden, 13U, 0.02F);
    DeviceBuffer d_qkv =
        bf16_pattern(static_cast<std::size_t>(convolution) * hidden, 17U, 0.02F);
    DeviceBuffer d_z = bf16_pattern(static_cast<std::size_t>(value) * hidden, 19U, 0.02F);
    DeviceBuffer d_output =
        bf16_pattern(static_cast<std::size_t>(hidden) * value, 23U, 0.02F);
    DeviceBuffer d_conv = bf16_pattern(static_cast<std::size_t>(convolution) * 4, 29U, 0.3F);
    DeviceBuffer d_norm = bf16_pattern(128, 31U, 0.2F, 1.0F);
    std::vector<float> a_log(value_heads), dt_bias(value_heads);
    for (int head = 0; head < value_heads; ++head) {
        a_log[head]   = 0.5F + pattern(37U + head, 0.5F);
        dt_bias[head] = pattern(41U + head, 0.5F);
    }
    DeviceBuffer d_a_log   = to_device(a_log);
    DeviceBuffer d_dt_bias = to_device(dt_bias);
    DeviceBuffer d_input   = bf16_pattern(static_cast<std::size_t>(hidden), 43U, 1.0F);

    DeviceBuffer d_conv_state =
        bf16_pattern(static_cast<std::size_t>(convolution) * 3 * slots, 53U, 0.5F);
    std::vector<float> recurrent_init(static_cast<std::size_t>(kHeadDim) * kHeadDim *
                                      value_heads * slots);
    for (std::size_t i = 0; i < recurrent_init.size(); ++i) {
        recurrent_init[i] = pattern(59U + static_cast<std::uint32_t>(i), 0.01F);
    }
    DeviceBuffer d_recurrent = to_device(recurrent_init);

    const ops::FlashNextGdnWeights weights{
        .a_log        = Tensor(d_a_log.data(), cuda_environment().context.device(), DType::FP32,
                               {value_heads}),
        .dt_bias      = Tensor(d_dt_bias.data(), cuda_environment().context.device(), DType::FP32,
                               {value_heads}),
        .convolution  = Tensor(d_conv.data(), cuda_environment().context.device(), DType::BF16,
                               {convolution, 4}),
        .a_projection = bf16_weight(d_a, value_heads, hidden),
        .b_projection = bf16_weight(d_b, value_heads, hidden),
        .query_key_value = bf16_weight(d_qkv, convolution, hidden),
        .output_gate     = bf16_weight(d_z, value, hidden),
        .norm            = Tensor(d_norm.data(), cuda_environment().context.device(), DType::BF16,
                                  {128}),
        .output          = bf16_weight(d_output, hidden, value),
    };

    Tensor input_tensor(d_input.data(), cuda_environment().context.device(), DType::BF16,
                        {hidden, 1});
    Tensor convolution_states(d_conv_state.data(), cuda_environment().context.device(),
                              DType::BF16, {convolution, 3, slots});
    Tensor recurrent_states(d_recurrent.data(), cuda_environment().context.device(), DType::FP32,
                            {kHeadDim, kHeadDim, value_heads, slots});
    DeviceBuffer d_source_slots = to_device_i32({src});
    DeviceBuffer d_dest_slots   = to_device_i32({dst});
    Tensor source_slots(d_source_slots.data(), cuda_environment().context.device(), DType::I32,
                        {1});
    Tensor destination_slots(d_dest_slots.data(), cuda_environment().context.device(), DType::I32,
                             {1});
    GuardedDeviceBuffer d_destination(static_cast<std::size_t>(hidden) * sizeof(std::uint16_t));
    Tensor destination(d_destination.data(), cuda_environment().context.device(), DType::BF16,
                       {hidden, 1});
    MemoryArena workspace(ops::flash_next_gdn_workspace_capacity_bytes(1));
    ops::flash_next_gdn_batch_update(input_tensor, weights, convolution_states, recurrent_states,
                                     source_slots, destination_slots, destination, workspace,
                                     cuda_environment().context.stream());
    cuda_synchronize();

    Result result;
    result.out = from_device_bf16(d_destination.data(), hidden);
    result.conv = from_device<std::uint16_t>(
        static_cast<const std::uint8_t*>(d_conv_state.data()) +
            static_cast<std::size_t>(dst) * convolution * 3 * sizeof(std::uint16_t),
        static_cast<std::size_t>(convolution) * 3);
    result.recurrent = from_device<float>(
        static_cast<const float*>(d_recurrent.data()) +
            static_cast<std::size_t>(dst) * kHeadDim * kHeadDim * value_heads,
        static_cast<std::size_t>(kHeadDim) * kHeadDim * value_heads);
    return result;
}

int compare(const char* what, const std::vector<double>& a, const std::vector<double>& b,
            int value_heads, int hidden) {
    int diff = 0;
    int first = -1;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            if (first < 0) { first = static_cast<int>(i); }
            ++diff;
        }
    }
    std::printf("  %s: %d/%zu elements differ", what, diff, a.size());
    if (first >= 0) {
        std::printf("; first at d=%d head=%d (inplace %.8g vs disjoint %.8g)", first % hidden,
                    first / hidden, a[first], b[first]);
    }
    std::printf("\n");
    return diff;
}

template <class T>
int compare_bits(const char* what, const std::vector<T>& a, const std::vector<T>& b) {
    int diff = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) { ++diff; }
    }
    std::printf("  %s: %d/%zu words differ\n", what, diff, a.size());
    return diff;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    int total = 0;
    for (const auto [hidden, value_heads, convolution] :
         {std::tuple{2048, 32, 8192}, std::tuple{2560, 48, 10240}}) {
        std::printf("== geometry hidden=%d value_heads=%d\n", hidden, value_heads);
        for (int iteration = 0; iteration < 5; ++iteration) {
            Result inplace  = run_case(hidden, value_heads, convolution, true);
            Result disjoint = run_case(hidden, value_heads, convolution, false);
            int diff = compare("block output", inplace.out, disjoint.out, value_heads, hidden);
            diff += compare_bits("conv snapshot", inplace.conv, disjoint.conv);
            diff += compare_bits("recurrent state", inplace.recurrent, disjoint.recurrent);
            if (diff != 0) {
                std::printf("  iteration %d: in-place differs from disjoint (%d words)\n",
                            iteration, diff);
                total += diff;
                break;
            }
            std::printf("  iteration %d: identical\n", iteration);
        }
    }
    std::printf(total == 0 ? "PROBE PASS (no difference)\n" : "PROBE FAIL (race)\n");
    return total == 0 ? 0 : 1;
}
