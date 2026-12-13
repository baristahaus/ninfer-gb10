#include "ninfer/ops/hyperconnection.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

constexpr int kStreams = 4;

// One instantiated HyperConnection geometry: the model hidden width, the four-stream state width
// it implies, and the low-rank width. The same cases run for every pair the Op supports.
struct Shape {
    int hidden, hyper, rank;
};

constexpr Shape kFlashNext{2560, 4 * 2560, 320}; // Qwen3.8 Flash-Next 125B-A6B
constexpr Shape kQwen4{2048, 4 * 2048, 256};     // Qwen4-35B-A3B

enum class ProjectionFormat { Bf16, Fp8 };

std::vector<std::uint16_t> encode(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
    return bits;
}

Weight bf16_weight(const DeviceBuffer& storage, int rows, int columns) {
    Weight out{};
    out.payload       = storage.data();
    out.payload_bytes = storage.size();
    out.qtype         = QType::BF16;
    out.qdata         = storage.data();
    out.n             = rows;
    out.k             = columns;
    out.ndim          = 2;
    out.shape[0] = out.padded_shape[0] = rows;
    out.shape[1] = out.padded_shape[1] = columns;
    out.layout                         = QuantLayout::Contiguous;
    return out;
}

// The down and up projections are either sparse BF16 matrices or dense patterned row-scaled FP8
// matrices; the FP64 reference uses the exactly decoded represented weights in both cases.
int run_case(int tokens, ProjectionFormat format, Shape shape) {
    const int kHidden = shape.hidden, kHyper = shape.hyper, kRank = shape.rank;
    const std::string label =
        std::string("HyperConnection ") + (format == ProjectionFormat::Fp8 ? "FP8" : "BF16") + " " +
        std::to_string(kHidden) + "/" + std::to_string(kRank) + " T=" + std::to_string(tokens);
    std::vector<float> hyper(kHyper * tokens), norm(kHyper);
    fill_uniform(hyper, 913, -0.75F, 0.75F);
    fill_uniform(norm, 914, -0.125F, 0.125F);
    round_to_bf16(hyper);
    round_to_bf16(norm);

    std::vector<float> down(static_cast<std::size_t>(kRank) * kHyper, 0.0F);
    std::vector<float> up(static_cast<std::size_t>(kHyper) * kRank, 0.0F);
    std::vector<float> inject(static_cast<std::size_t>(kStreams) * kHyper, 0.0F);
    const auto fp8_down =
        quantized_weight::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16, kRank, kHyper, 917U);
    const auto fp8_up =
        quantized_weight::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16, kHyper, kRank, 919U);
    if (format == ProjectionFormat::Fp8) {
        const auto all_rows = [](int count) {
            std::vector<std::int32_t> rows(count);
            for (int row = 0; row < count; ++row) { rows[row] = row; }
            return rows;
        };
        down = quantized_weight::materialize_rows_fp32(fp8_down, all_rows(kRank));
        up   = quantized_weight::materialize_rows_fp32(fp8_up, all_rows(kHyper));
    } else {
        for (int row = 0; row < kRank; ++row) {
            down[static_cast<std::size_t>(row) * kHyper + (37 * row) % kHyper] = 0.25F;
        }
        for (int row = 0; row < kHyper; ++row) {
            up[static_cast<std::size_t>(row) * kRank + row % kRank] = (row & 1) ? -0.5F : 0.5F;
        }
    }
    // Dense injection rows: every source stream contributes to every destination, so the
    // per-stream injection partials and their in-order sum are exercised.
    fill_uniform(inject, 916, -0.01F, 0.01F);
    round_to_bf16(inject);

    std::vector<double> normalized(hyper.size());
    std::vector<double> block_reference(kHidden * tokens);
    std::vector<double> injection_reference(kStreams * tokens);
    for (int token = 0; token < tokens; ++token) {
        for (int stream = 0; stream < kStreams; ++stream) {
            const int base    = token * kHyper + stream * kHidden;
            double square_sum = 0.0;
            for (int d = 0; d < kHidden; ++d) {
                square_sum += double(hyper[base + d]) * hyper[base + d];
            }
            const double inverse = 1.0 / std::sqrt(square_sum / kHidden + 1.0e-6);
            for (int d = 0; d < kHidden; ++d) {
                normalized[base + d] =
                    hyper[base + d] * inverse * (1.0 + norm[stream * kHidden + d]);
            }
        }
        std::vector<double> low(kRank);
        for (int row = 0; row < kRank; ++row) {
            double value = 0.0;
            for (int column = 0; column < kHyper; ++column) {
                value += down[static_cast<std::size_t>(row) * kHyper + column] *
                         normalized[token * kHyper + column];
            }
            value /= kStreams;
            low[row] = value / (1.0 + std::exp(-value));
        }
        for (int d = 0; d < kHidden; ++d) {
            double value = 0.0;
            for (int stream = 0; stream < kStreams; ++stream) {
                const int row = stream * kHidden + d;
                double logit  = 0.0;
                for (int rank = 0; rank < kRank; ++rank) {
                    logit += up[static_cast<std::size_t>(row) * kRank + rank] * low[rank];
                }
                value += normalized[token * kHyper + row] / (1.0 + std::exp(-logit));
            }
            block_reference[token * kHidden + d] = value / kStreams;
        }
        for (int stream = 0; stream < kStreams; ++stream) {
            double value = 0.0;
            for (int column = 0; column < kHyper; ++column) {
                value += inject[static_cast<std::size_t>(stream) * kHyper + column] *
                         normalized[token * kHyper + column];
            }
            injection_reference[token * kStreams + stream] = value;
        }
    }

    const auto hyper_bits  = encode(hyper);
    const auto norm_bits   = encode(norm);
    const auto down_bits   = encode(down);
    const auto up_bits     = encode(up);
    const auto inject_bits = encode(inject);
    DeviceBuffer d_hyper   = to_device(hyper_bits);
    DeviceBuffer d_norm    = to_device(norm_bits);
    DeviceBuffer d_down =
        format == ProjectionFormat::Fp8 ? to_device(fp8_down.payload) : to_device(down_bits);
    DeviceBuffer d_up =
        format == ProjectionFormat::Fp8 ? to_device(fp8_up.payload) : to_device(up_bits);
    DeviceBuffer d_inject = to_device(inject_bits);
    GuardedDeviceBuffer d_block(block_reference.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer d_injection(injection_reference.size() * sizeof(std::uint16_t));
    Tensor hyper_tensor(d_hyper.data(), ninfer::test::cuda_environment().context.device(),
                        DType::BF16, {kHyper, tokens});
    Tensor norm_tensor(d_norm.data(), ninfer::test::cuda_environment().context.device(),
                       DType::BF16, {kHyper});
    Tensor block_tensor(d_block.data(), ninfer::test::cuda_environment().context.device(),
                        DType::BF16, {kHidden, tokens});
    Tensor injection_tensor(d_injection.data(), ninfer::test::cuda_environment().context.device(),
                            DType::BF16, {kStreams, tokens});
    ops::HyperConnectionWeights weights{
        .norm      = norm_tensor,
        .down      = format == ProjectionFormat::Fp8 ? fp8_down.device_weight(d_down.span())
                                                     : bf16_weight(d_down, kRank, kHyper),
        .up        = format == ProjectionFormat::Fp8 ? fp8_up.device_weight(d_up.span())
                                                     : bf16_weight(d_up, kHyper, kRank),
        .injection = bf16_weight(d_inject, kStreams, kHyper),
    };
    MemoryArena workspace(
        ops::hyperconnection_mix_workspace_capacity_bytes({kHidden, kRank}, tokens, true));
    ops::hyperconnection_mix(hyper_tensor, weights, block_tensor, &injection_tensor, workspace,
                             cuda_environment().context.stream());
    cuda_synchronize();

    // FP8 mix check: the fused down+SiLU/up projections carry E4M3 row-scaled weight
    // quantization noise, and the low-rank path stages both the rmsnorm output and the
    // low_rank vector in BF16 workspaces. That staging dominates the residual against the
    // FP64 oracle: rounding those two stagings in a diagnostic oracle recomputation brings
    // the T<=9 error under 7e-3, and every width route (GEMV/sliced-K/tiled-GEMM up,
    // decode/non-decode mix) is bit-identical per token on this dataset, so the residual is
    // implementation-profile noise, not a route defect. It is therefore checked with a
    // norm-wise criterion: measured relative L2 is 0.0023-0.0080 and the worst element is
    // 0.0896 (T=65, max |reference| 1.66): 3x-11x headroom on the relative L2 and 2.8x on
    // the gross cap, while a single corrupted element still fails that cap.
    const std::vector<double> got_mix = from_device_bf16(d_block.data(), block_reference.size());
    int failures;
    if (format == ProjectionFormat::Fp8) {
        failures =
            verify_reduction(label + " mix", got_mix, block_reference,
                             ReductionCriterion{/*relative_l2*/ 0.025, /*gross_absolute*/ 0.0,
                                                /*gross_relative_to_max_reference*/ 0.15});
    } else {
        // BF16 mix: exact products, BF16 staging only; pointwise calibration applies.
        failures = verify_pointwise(label + " mix", got_mix, block_reference,
                                    PointwiseCriterion{/*absolute*/ 7.0e-3, /*relative*/ 2.0e-2});
    }
    failures += verify_pointwise(label + " injection",
                                 from_device_bf16(d_injection.data(), injection_reference.size()),
                                 injection_reference, {/*absolute*/ 7.0e-3, /*relative*/ 2.0e-2});

    std::vector<float> block_output(kHidden * tokens);
    fill_uniform(block_output, 915, -0.5F, 0.5F);
    round_to_bf16(block_output);
    std::vector<double> combined(hyper.size());
    for (int token = 0; token < tokens; ++token) {
        for (int stream = 0; stream < kStreams; ++stream) {
            const double scale =
                2.0 / (1.0 + std::exp(-injection_reference[token * kStreams + stream] / kStreams));
            for (int d = 0; d < kHidden; ++d) {
                combined[token * kHyper + stream * kHidden + d] =
                    hyper[token * kHyper + stream * kHidden + d] +
                    scale * block_output[token * kHidden + d];
            }
        }
    }
    DeviceBuffer d_block_output = to_device(encode(block_output));
    Tensor block_output_tensor(d_block_output.data(),
                               ninfer::test::cuda_environment().context.device(), DType::BF16,
                               {kHidden, tokens});
    DeviceBuffer d_hyper_fused = to_device(hyper_bits);
    Tensor hyper_fused_tensor(d_hyper_fused.data(),
                              ninfer::test::cuda_environment().context.device(), DType::BF16,
                              {kHyper, tokens});
    ops::hyperconnection_combine(hyper_tensor, block_output_tensor, injection_tensor,
                                 cuda_environment().context.stream());
    GuardedDeviceBuffer d_next_block(block_reference.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer d_next_injection(injection_reference.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer d_fused_block(block_reference.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer d_fused_injection(injection_reference.size() * sizeof(std::uint16_t));
    Tensor next_block(d_next_block.data(), ninfer::test::cuda_environment().context.device(),
                      DType::BF16, {kHidden, tokens});
    Tensor next_injection(d_next_injection.data(),
                          ninfer::test::cuda_environment().context.device(), DType::BF16,
                          {kStreams, tokens});
    Tensor fused_block(d_fused_block.data(), ninfer::test::cuda_environment().context.device(),
                       DType::BF16, {kHidden, tokens});
    Tensor fused_injection(d_fused_injection.data(),
                           ninfer::test::cuda_environment().context.device(), DType::BF16,
                           {kStreams, tokens});
    ops::hyperconnection_mix(hyper_tensor, weights, next_block, &next_injection, workspace,
                             cuda_environment().context.stream());
    ops::hyperconnection_combine_mix(hyper_fused_tensor, block_output_tensor, injection_tensor,
                                     weights, fused_block, &fused_injection, workspace,
                                     cuda_environment().context.stream());
    cuda_synchronize();
    failures += verify_pointwise(label + " combine", from_device_bf16(d_hyper, hyper.size()),
                                 combined, {/*absolute*/ 1.2e-2, /*relative*/ 2.0e-2});
    failures +=
        verify_pointwise(label + " fused state", from_device_bf16(d_hyper_fused, hyper.size()),
                         combined, {/*absolute*/ 1.2e-2, /*relative*/ 2.0e-2});
    failures += verify_pointwise(label + " fused block",
                                 from_device_bf16(d_fused_block.data(), block_reference.size()),
                                 from_device_bf16(d_next_block.data(), block_reference.size()),
                                 {/*absolute*/ 0.0, /*relative*/ 0.0});
    failures +=
        verify_pointwise(label + " fused injection",
                         from_device_bf16(d_fused_injection.data(), injection_reference.size()),
                         from_device_bf16(d_next_injection.data(), injection_reference.size()),
                         {/*absolute*/ 0.0, /*relative*/ 0.0});
    failures += d_block.verify_guards(label + " block input");
    failures += d_injection.verify_guards(label + " injection");
    failures += d_next_block.verify_guards(label + " next block input");
    failures += d_next_injection.verify_guards(label + " next injection");
    failures += d_fused_block.verify_guards(label + " fused block input");
    failures += d_fused_injection.verify_guards(label + " fused injection");
    return failures;
}

// A shape the Op does not instantiate is refused, with the pair in the message, rather than
// running another geometry's kernel on it.
int run_geometry_rejection() {
    int failures = 0;
    auto check = [&](const char* what, const std::function<void()>& body, std::string_view wanted) {
        try {
            body();
            std::cerr << "FAIL " << what << ": accepted an uninstantiated geometry\n";
            ++failures;
        } catch (const std::invalid_argument& error) {
            const std::string message = error.what();
            if (message.find(wanted) == std::string::npos) {
                std::cerr << "FAIL " << what << ": message \"" << message << "\" lacks \"" << wanted
                          << "\"\n";
                ++failures;
            }
        }
    };
    check(
        "capacity", [] { ops::hyperconnection_mix_workspace_capacity_bytes({2560, 256}, 8, true); },
        "2560");
    check(
        "capacity", [] { ops::hyperconnection_mix_workspace_capacity_bytes({1024, 320}, 8, true); },
        "1024");
    MemoryArena workspace(4096);
    ninfer::test::cuda_environment();
    DeviceBuffer hyper(ninfer::test::cuda_environment().context.device(),
                       kStreams * 2048 * 2 * sizeof(std::uint16_t));
    Tensor state(hyper.data(), ninfer::test::cuda_environment().context.device(), DType::BF16,
                 {kStreams * 1024, 2});
    ops::HyperConnectionWeights weights{};
    check(
        "mix",
        [&] {
            ops::hyperconnection_mix(state, weights, state, nullptr, workspace,
                                     cuda_environment().context.stream());
        },
        "1024");
    return failures;
}

int run() {
    int failures = run_geometry_rejection();
    for (const Shape shape : {kFlashNext, kQwen4}) {
        for (const ProjectionFormat format : {ProjectionFormat::Bf16, ProjectionFormat::Fp8}) {
            // T=1 GEMV, T=2/3 (3 is the MTP verify width), 8, 9, 16 and 33 sliced-K, T=65 tiled
            // GEMM; the FP8 up projection (K=320) ends its GEMV rows in a predicated phase and its
            // sliced-K in a partial group, and runs 64-wide GEMM K tiles. FP8 at 2..64 tokens takes
            // the fused up-mix route; 8, 16 and 33 reach each of its token tiles. 20, 24 and 32 are
            // verify shapes of four to eight requests.
            for (const int tokens : {1, 2, 3, 8, 9, 16, 20, 24, 32, 33, 65}) {
                failures += run_case(tokens, format, shape);
            }
        }
    }
    return failures;
}

} // namespace

int main() {
    if (ninfer::test::cuda_unavailable()) {
        std::cerr << "SKIP: no usable CUDA device; the test did not run; supply one with "
                     "CUDA_VISIBLE_DEVICES (sm_121a on GB10, sm_120a on RTX 5090)\n";
        return 77;
    }
    try {
        const int failures = run();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " HyperConnection\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "HyperConnection: " << error.what() << '\n';
        return 1;
    }
}
