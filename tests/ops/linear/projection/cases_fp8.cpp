#include "core/weight.h"
#include "cuda_fixture.h"
#include "core/buffer.h"
#include "ops/linear/projection/runner.h"
#include <array>
#include <exception>
#include <iostream>
#include <utility>
#include <vector>

namespace {
using namespace ninfer::test::linear_weights;

using namespace ninfer;
using namespace ninfer::test::linear;
namespace linear_suite = ninfer::test::linear_suite;

std::vector<Invocation> a16_capacity_calls() {
    std::vector<Invocation> calls;
    for (int t = 1; t <= 33; ++t) calls.push_back({t});
    for (int t : {63, 64, 65, 95, 96, 97, 127, 128, 129, 512, 1024}) calls.push_back({t});
    for (int t : {3, 7, 11, 15, 19, 23, 25, 33})
        calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
    calls.push_back({1, CallForm::A16Convenience});
    for (int t : {64, 97, 129})
        calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
    return calls;
}

// THE SHAPES A TENSOR-PARALLEL WIDTH-2 RANK PRESENTS, and the reason they are listed here rather
// than derived: every one of them is its own schedule set in the FP8 shape table, chosen by hand
// for its own (n, k). At width 2 the 27B's model-total FP8 objects become one rank's half of each —
// the row-sharded fused views (7168, 8192, 124160), the per-role splits the execution profile makes
// of them (3072, 512, 5120, 8704) and the column-sharded outputs, where a Columns shard halves K
// instead of the rows (5120x3072, 5120x8704). A schedule derived by scaling a parent's token bands
// is exactly the kind of change that compiles, links, resolves, and then faults on the device, so
// each shape runs here through the token bands it can actually be called with.
struct WidthTwoShape {
    std::int32_t n;
    std::int32_t k;
    std::uint32_t seed;
};

constexpr std::array kWidthTwoFp8Shapes{
    WidthTwoShape{3072, 5120, 871U},   // attention query/gate role, gdn z role
    WidthTwoShape{512, 5120, 873U},    // attention key/value role
    WidthTwoShape{5120, 5120, 875U},   // gdn query+key+value role
    WidthTwoShape{8704, 5120, 877U},   // mlp gate/up role
    WidthTwoShape{5120, 3072, 879U},   // attention/output and gdn/output (Columns shard halves K)
    WidthTwoShape{5120, 8704, 881U},   // mlp/down (Columns shard halves K)
    WidthTwoShape{124160, 5120, 883U}, // text/output_head (Rows shard)
    WidthTwoShape{7168, 5120, 885U},   // attention qkv+gate fused half
    WidthTwoShape{8192, 5120, 887U},   // gdn qkvz fused half
};

// The shapes the WIDTH-1 reference arm presents and the width-2 lane does not. They surfaced one
// run at a time as the reference arm reached them, which is the same gap in a different direction —
// a shape the table never had, so no case could miss it. They are listed apart from the width-2 set
// because they belong to a different presentation of the same weights, and a reader looking for
// "what does width 2 present" should not have to filter them out.
//
// Every one of them was derived from the artifact's own binding parts rather than from the recipe:
// the GDN input projection is one 16384-row object whose parts are contiguous in
// query|key|value|z order, so width 1 consumes it as a 10240-row qkv parent plus a 6144-row z
// parent; the attention input projection is one 14336-row object whose four parts are also
// contiguous, but the packed form still hands the model one weight per role, so width 1 consumes it
// as 6144 / 1024 / 6144 / 1024. N6144K5120 serves both the GDN z parent and the attention query and
// gate roles, because the FP8 table is keyed by (n, k) and not by role. The MLP roles are the one
// entry whose presentation the binding parts did NOT predict: the two parts are adjacent, but a
// row-scaled payload's scale plane sits after the whole code plane, so neither role is a contiguous
// parent region and the engine takes the two-role form (`ops::projection_region_count` counts byte
// regions, not element ranges). The NVFP4 table has served the same 17408-row shape all along.
constexpr std::array kWidthOneFp8Shapes{
    WidthTwoShape{10240, 5120, 891U}, // GDN qkv parent: query 2048 + key 2048 + value 6144
    WidthTwoShape{6144, 5120, 893U},  // GDN z parent; also the attention query and gate roles
    WidthTwoShape{1024, 5120, 895U},  // attention key and value roles: 4 KV heads of width 256
    WidthTwoShape{17408, 5120, 897U}, // dense MLP gate and up roles: half of the 34816-row parent
};

// THE QWEN4-35B-A3B S1 DENSE PROJECTIONS. The 2048-wide hidden state presents five (n, k) shapes
// the 5120-wide family never does, each its own schedule set: GDN in_proj_qkv and the QSA q_proj
// (8192x2048), GDN in_proj_z (4096x2048), GDN out_proj and QSA o_proj (2048x4096), QSA k/v and the
// indexer query half (512x2048), and the indexer key half (128x2048). The last two decode at 32 and
// 8 blocks on the fixed-16 row tiling and are flagged as retune candidates in their shape files;
// they still have to run every token band here, because an under-decomposed grid that is wrong at
// T=1024 fails the same way an unregistered shape does.
constexpr std::array kQwen4_35BFp8Shapes{
    WidthTwoShape{8192, 2048, 901U}, // GDN in_proj_qkv; QSA q_proj
    WidthTwoShape{4096, 2048, 903U}, // GDN in_proj_z
    WidthTwoShape{2048, 4096, 905U}, // GDN out_proj; QSA o_proj
    WidthTwoShape{512, 2048, 907U},  // QSA k_proj/v_proj; indexer query half
    WidthTwoShape{128, 2048, 909U},  // indexer key half
};

// Shapes present in the FP8 projection table that had no case. Each declares uses_a8 false, so
// the A16 band sweep is the complete route set.
constexpr std::array kRemainingFp8Shapes{
    WidthTwoShape{10240, 2560, 911U},  WidthTwoShape{6144, 2560, 913U},
    WidthTwoShape{2560, 6144, 915U},   WidthTwoShape{320, 10240, 917U},
    WidthTwoShape{248320, 2560, 919U}, WidthTwoShape{12288, 2560, 921U},
    WidthTwoShape{10240, 320, 923U},   WidthTwoShape{2560, 640, 925U},
    WidthTwoShape{248320, 2048, 927U}, WidthTwoShape{8192, 256, 929U},
};

// The token extents that cross every band boundary of the width-2 shapes' A8 schedules: the A8
// threshold at 17, then the 64/128/192/256/384/512/768/1024 tile boundaries and one past each.
std::vector<Invocation> width_two_a8_calls() {
    std::vector<Invocation> calls;
    for (int t : {17,  33,  64,  65,  97,  128, 129, 192,  193,  256,
                  257, 384, 385, 512, 513, 768, 769, 1024, 1025, 2048})
        calls.push_back({t, CallForm::Policy, ops::LinearPolicy::AllowA8});
    // The verify round is graph-captured, so the captured form runs too.
    for (int t : {128, 1025})
        calls.push_back({t, CallForm::Policy, ops::LinearPolicy::AllowA8, true});
    return calls;
}

void run_fp8_a16(Suite& suite) {
    const auto attn_invocations = a16_capacity_calls();
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight, {14336, 5120, 811U, Comparison::Sampled, true, attn_invocations});
    const auto gdn_invocations = a16_capacity_calls();
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight, {16384, 5120, 817U, Comparison::Sampled, true, gdn_invocations});
    const auto mlp_invocations = a16_capacity_calls();
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight, {34816, 5120, 821U, Comparison::Sampled, true, mlp_invocations});
    std::vector<Invocation> vocabulary_invocations{
        Invocation{1, CallForm::A16Convenience, ops::LinearPolicy::A16Only},
        Invocation{8, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{9, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{24, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{25, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{41, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{42, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{49, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{64, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{96, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{97, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{128, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{129, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{160, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{161, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{192, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{193, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{256, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{257, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{288, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{289, CallForm::Policy, ops::LinearPolicy::A16Only},
        Invocation{1024, CallForm::Policy, ops::LinearPolicy::AllowA4},
    };
    for (int t = 1; t <= 41; ++t)
        vocabulary_invocations.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only});
    for (int t : {7, 25, 41, 65, 128})
        vocabulary_invocations.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight,
              {248320, 5120, 823U, Comparison::Sampled, true, vocabulary_invocations});
    suite.add(linear_suite::make_case("fp8", 248320, 5120, 0, ops::LinearPolicy::A16Only,
                                      linear_suite::Execution::Eager, "vocabulary-workspace"),
              [] {
                  int failures = 0;
                  const std::array vocabulary_policies{
                      ops::LinearPolicy::A16Only,
                      ops::LinearPolicy::AllowA8,
                      ops::LinearPolicy::AllowA4,
                  };
                  for (const ops::LinearPolicy policy : vocabulary_policies) {
                      try {
                          const std::size_t capacity = ops::linear_workspace_capacity_bytes(
                              QType::FP8_E4M3FN_ROW_BF16, 248320, 5120, policy, 1, 2048);
                          if (capacity != 0) {
                              std::cerr << "FP8 vocabulary A16 route reported nonzero workspace\n";
                              ++failures;
                          }
                      } catch (const std::exception& error) {
                          std::cerr << "FP8 vocabulary policy was rejected: " << error.what()
                                    << '\n';
                          ++failures;
                      }
                  }
                  return failures;
              });
    const auto residual6144_invocations = a16_capacity_calls();
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight,
              {5120, 6144, 827U, Comparison::Sampled, true, residual6144_invocations});
    const auto residual17408_invocations = a16_capacity_calls();
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight,
              {5120, 17408, 829U, Comparison::Sampled, true, residual17408_invocations});

    // The width-2 shapes, through the A16 bands the decode and sampled-prefill calls land in.
    for (const auto& shape : kWidthTwoFp8Shapes) {
        const auto invocations = a16_capacity_calls();
        add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
                  make_fp8_weight,
                  {shape.n, shape.k, shape.seed, Comparison::Sampled, true, invocations});
    }
    // The width-1 paired GDN parents, through the same A16 bands.
    for (const auto& shape : kWidthOneFp8Shapes) {
        const auto invocations = a16_capacity_calls();
        add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
                  make_fp8_weight,
                  {shape.n, shape.k, shape.seed, Comparison::Sampled, true, invocations});
    }
    // The Qwen4-35B-A3B dense projections, through the same A16 bands. These shapes declare
    // uses_a8 false, so an AllowA8 call must fall back to the A16 route rather than fault; the
    // A8-policy invocations below are that check.
    for (const auto& shape : kQwen4_35BFp8Shapes) {
        const auto invocations = a16_capacity_calls();
        add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
                  make_fp8_weight,
                  {shape.n, shape.k, shape.seed, Comparison::Sampled, true, invocations});
    }
    for (const auto& shape : kRemainingFp8Shapes) {
        const auto invocations = a16_capacity_calls();
        add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
                  make_fp8_weight,
                  {shape.n, shape.k, shape.seed, Comparison::Sampled, true, invocations});
    }

    suite.add(linear_suite::make_case("fp8", 14336, 5120, 1, ops::LinearPolicy::A16Only,
                                      linear_suite::Execution::Eager, "metadata-s831"),
              [] {
                  int failures = 0;
                  auto packed  = make_fp8_weight(14336, 5120, 831U);
                  DeviceBuffer device_weight(ninfer::test::cuda_environment().context.device(),
                                             packed.payload.size());
                  device_weight.copy_from_host(packed.payload.data(), device_weight.size());
                  const Weight weight = packed.device_weight(device_weight.span());
                  const std::vector<std::uint16_t> input_bits(5120, 0);
                  auto device_input = test::to_device(input_bits);
                  test::GuardedDeviceBuffer device_output(14336 * sizeof(std::uint16_t));
                  device_output.fill(0xff);
                  Tensor input(device_input.span(), DType::BF16, {5120, 1});
                  Tensor output(device_output.span(), DType::BF16, {14336, 1});
                  ninfer::DeviceBuffer workspace_storage(
                      ninfer::test::cuda_environment().context.device(), 256);
                  MemoryArena workspace(workspace_storage.span());
                  const auto invoke = [&](const Weight& candidate) {
                      ops::linear(input, candidate, output, ops::LinearPolicy::A16Only, workspace,
                                  ninfer::test::cuda_environment().default_execution);
                  };
                  try {
                      invoke(weight);
                      test::cuda_synchronize();
                  } catch (const std::exception& error) {
                      std::cerr << "valid FP8 metadata was rejected: " << error.what() << '\n';
                      ++failures;
                  }
                  const auto expect_invalid = [&](const char* label, Weight invalid) {
                      try {
                          invoke(invalid);
                          test::cuda_synchronize();
                          std::cerr << "invalid FP8 " << label << " was accepted\n";
                          ++failures;
                      } catch (const std::invalid_argument&) {}
                  };
                  Weight invalid = weight;
                  invalid.layout = QuantLayout::Contiguous;
                  expect_invalid("layout", invalid);
                  invalid             = weight;
                  invalid.scale_nb[1] = invalid.scale_nb[1] - 2;
                  expect_invalid("scale stride", invalid);
                  invalid               = weight;
                  invalid.payload_bytes = invalid.payload_bytes - 1;
                  expect_invalid("payload bound", invalid);
                  failures += device_output.verify_guards("FP8 metadata output");
                  failures += test::linear_common::verify_preserved(
                      device_input.data(), std::as_bytes(std::span(input_bits)),
                      "FP8 metadata input");
                  failures += test::linear_common::verify_preserved(
                      device_weight.data(), std::as_bytes(std::span(packed.payload)),
                      "FP8 metadata weight");
                  return failures;
              });
    for (auto [n, k] : {std::pair{14336, 5120}, std::pair{16384, 5120}, std::pair{34816, 5120},
                        std::pair{248320, 5120}, std::pair{5120, 6144}, std::pair{5120, 17408}}) {
        add_workspace_cases(suite, QType::FP8_E4M3FN_ROW_BF16, n, k);
    }
    // The packed indexer's row view. The Qwen4 artifacts bind one 640x2048 row-scaled object and
    // split it into the indexer's query (rows 0..511) and key (rows 512..639) halves by row
    // offset. The scale rows of a slice are a subrange of the parent's shared plane, so the slice
    // can never satisfy the canonical "scale plane follows the code plane" layout; the validation
    // accepts it only when both planes lie inside the parent payload and are disjoint. This case
    // builds the parent, slices it exactly as the model's row_view does, and checks every slice
    // against the parent's own rows through the public linear entry point.
    suite.add(
        linear_suite::make_case("fp8", 640, 2048, 0, ops::LinearPolicy::A16Only,
                                linear_suite::Execution::Eager, "row-view-indexer"),
        [] {
            int failures                 = 0;
            constexpr std::int32_t kRows = 640;
            constexpr std::int32_t kCols = 2048;
            auto packed                  = make_fp8_weight(kRows, kCols, 937U);
            std::vector<std::int32_t> all_rows(kRows);
            for (std::int32_t row = 0; row < kRows; ++row) all_rows[row] = row;
            const auto reference =
                ninfer::test::quantized_weight::materialize_rows_fp32(packed, all_rows);
            DeviceBuffer device_weight(ninfer::test::cuda_environment().context.device(),
                                       packed.payload.size());
            device_weight.copy_from_host(packed.payload.data(), device_weight.size());
            const Weight parent = packed.device_weight(device_weight.span());
            const auto slice    = [&](std::int32_t begin, std::int32_t rows) {
                Weight out      = parent;
                out.qdata       = static_cast<const std::byte*>(parent.qdata) +
                                  static_cast<std::size_t>(begin) * parent.k;
                out.scales      = static_cast<const std::byte*>(parent.scales) +
                                  static_cast<std::size_t>(begin) * 2;
                out.scale_ne[0] = rows;
                out.scale_nb[1] = out.scale_nb[2] = out.scale_nb[3] =
                    static_cast<std::int64_t>(rows) * 2;
                out.n = out.shape[0] = out.padded_shape[0] = rows;
                return out;
            };
            const std::array slices{std::pair{0, 512}, std::pair{512, 128}};
            for (const auto& [begin, rows] : slices) {
                const Weight weight = slice(begin, rows);
                for (const int tokens : {1, 3, 17}) {
                    std::vector<float> input(static_cast<std::size_t>(kCols) * tokens);
                    test::fill_uniform(input, 947U + static_cast<std::uint32_t>(tokens), -1.0F,
                                       1.0F);
                    test::round_to_bf16(input);
                    auto device_input = test::to_device_bf16(input);
                    test::GuardedDeviceBuffer device_output(static_cast<std::size_t>(rows) *
                                                            tokens * sizeof(std::uint16_t));
                    Tensor x(device_input.span(), DType::BF16, {kCols, tokens});
                    Tensor y(device_output.span(), DType::BF16, {rows, tokens});
                    ninfer::DeviceBuffer workspace_storage(
                        ninfer::test::cuda_environment().context.device(), 256);
                    MemoryArena workspace(workspace_storage.span());
                    ops::linear(x, weight, y, ops::LinearPolicy::A16Only, workspace,
                                ninfer::test::cuda_environment().default_execution);
                    test::cuda_synchronize();
                    std::vector<double> expected(static_cast<std::size_t>(rows) * tokens);
                    for (int token = 0; token < tokens; ++token) {
                        for (std::int32_t row = 0; row < rows; ++row) {
                            double value = 0.0;
                            for (std::int32_t column = 0; column < kCols; ++column) {
                                value +=
                                    double(reference[static_cast<std::size_t>(begin + row) * kCols +
                                                     column]) *
                                    input[static_cast<std::size_t>(token) * kCols + column];
                            }
                            expected[static_cast<std::size_t>(token) * rows + row] = value;
                        }
                    }
                    const std::string label = "FP8 row view begin=" + std::to_string(begin) +
                                              " rows=" + std::to_string(rows) +
                                              " T=" + std::to_string(tokens);
                    failures += test::verify_pointwise(
                        label, test::from_device_bf16(device_output.data(), expected.size()),
                        expected, {/*absolute*/ 2.0e-2, /*relative*/ 1.0e-2});
                    failures += device_output.verify_guards(label.c_str());
                }
            }
            return failures;
        });
    for (const auto& shape : kWidthTwoFp8Shapes) {
        add_workspace_cases(suite, QType::FP8_E4M3FN_ROW_BF16, shape.n, shape.k);
    }
    for (const auto& shape : kWidthOneFp8Shapes) {
        add_workspace_cases(suite, QType::FP8_E4M3FN_ROW_BF16, shape.n, shape.k);
    }
    for (const auto& shape : kQwen4_35BFp8Shapes) {
        add_workspace_cases(suite, QType::FP8_E4M3FN_ROW_BF16, shape.n, shape.k);
    }
}

} // namespace

namespace {
using namespace ninfer::test::linear_weights;

using namespace ninfer;
using namespace ninfer::test::linear;
namespace linear_suite = ninfer::test::linear_suite;

void run_fp8_a8(Suite& suite) {
    const std::array attn_decode_invocations{
        Invocation{4, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{16, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight,
              {14336, 5120, 827U, Comparison::Sampled, true, attn_decode_invocations});
    const std::array attn_invocations{
        Invocation{17, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{64, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{128, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1023, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1024, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
              {14336, 5120, 829U, Comparison::Sampled, true, attn_invocations});
    const std::array attn_bulk_invocations{
        Invocation{129, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{192, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{193, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{288, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{289, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{385, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{512, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{513, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1025, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
              {14336, 5120, 833U, Comparison::Sampled, true, attn_bulk_invocations});
    const std::array gdn_decode_invocations{
        Invocation{1, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{4, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{8, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{16, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight,
              {16384, 5120, 837U, Comparison::Sampled, true, gdn_decode_invocations});
    const std::array gdn_invocations{
        Invocation{17, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1024, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
              {16384, 5120, 839U, Comparison::Sampled, true, gdn_invocations});
    const std::array gdn_bulk_invocations{
        Invocation{128, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{129, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{192, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{193, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{256, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{257, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{384, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{385, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{512, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{513, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1025, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
              {16384, 5120, 841U, Comparison::Sampled, true, gdn_bulk_invocations});
    const std::array mlp_decode_invocations{
        Invocation{1, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{2, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{3, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{4, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight,
              {34816, 5120, 851U, Comparison::Sampled, true, mlp_decode_invocations});
    const std::array mlp_invocations{
        Invocation{5, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{128, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1024, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
              {34816, 5120, 853U, Comparison::Sampled, true, mlp_invocations});

    const std::array mlp_bulk_invocations{
        Invocation{129, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{192, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{193, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{256, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{257, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{511, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{512, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{513, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{1025, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{2048, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
              {34816, 5120, 863U, Comparison::Sampled, true, mlp_bulk_invocations});

    const std::array residual6144_decode_invocations{
        Invocation{4, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{8, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{16, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight,
              {5120, 6144, 855U, Comparison::Sampled, true, residual6144_decode_invocations});
    const std::array residual6144_invocations{
        Invocation{17, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{64, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{128, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{129, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{192, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{193, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{256, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{257, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{512, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{513, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{768, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{769, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1024, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1025, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
              {5120, 6144, 857U, Comparison::Sampled, true, residual6144_invocations});
    const std::array residual17408_decode_invocations{
        Invocation{4, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{8, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{16, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::TokenBlocks,
              make_fp8_weight,
              {5120, 17408, 867U, Comparison::Sampled, true, residual17408_decode_invocations});
    const std::array residual17408_invocations{
        Invocation{17, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{64, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{128, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{129, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{256, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{257, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{384, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{385, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{512, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{513, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{768, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{769, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1024, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1025, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
    };
    add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed, make_fp8_weight,
              {5120, 17408, 859U, Comparison::Sampled, true, residual17408_invocations});

    // The width-2 shapes through the A8 bands, which the verify and prefill rounds land in. Same
    // shapes, different activation recipe and different token extents: the A16 and A8 halves of a
    // shape's schedule set are separate selections and each has to run.
    for (const auto& shape : kWidthTwoFp8Shapes) {
        const auto invocations = width_two_a8_calls();
        add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed,
                  make_fp8_weight,
                  {shape.n, shape.k, shape.seed + 100U, Comparison::Sampled, true, invocations});
    }
    // The width-1 paired GDN parents through the same A8 bands.
    for (const auto& shape : kWidthOneFp8Shapes) {
        const auto invocations = width_two_a8_calls();
        add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed,
                  make_fp8_weight,
                  {shape.n, shape.k, shape.seed + 100U, Comparison::Sampled, true, invocations});
    }
    // The Qwen4-35B-A3B projections under AllowA8: the shapes declare uses_a8 false, so every one
    // of these calls takes the A16 route. The point is that the policy is accepted, not ignored
    // into an unsupported-shape throw, across every A8 band.
    for (const auto& shape : kQwen4_35BFp8Shapes) {
        const auto invocations = width_two_a8_calls();
        add_shape(suite, ninfer::QType::FP8_E4M3FN_ROW_BF16, ActivationRecipe::Hashed,
                  make_fp8_weight,
                  {shape.n, shape.k, shape.seed + 100U, Comparison::Sampled, true, invocations});
    }
}

} // namespace

void ninfer::test::linear::add_fp8_cases(Suite& suite) {
    run_fp8_a16(suite);
    run_fp8_a8(suite);
}
