// The DFlash2 draft-head contracts for the 35B line:
//  1. the fused FP8 linear_topk profile at 248320x2048 produces bitwise the same candidate
//     ids and scores as the separate linear + column_topk route the round ran previous, at
//     every column extent the sliced producer serves (1..24: its warp split matches the dense
//     vocabulary route's tile<8/16/24>), eager and under graph replay; the wider MMA-producer
//     extents (25..) are checked for replay-to-replay bitwise stability instead, because the
//     dense route leaves its sliced-K ladder there and no bitwise counterpart exists;
//  2. the draft MLP's small-token Q8 MMA rungs (the 12288x2048 swiglu at the draft widths)
//     are bitwise the 64-token tile the round ran before.
#include "core/weight.h"
#include "cuda_fixture.h"
#include "core/buffer.h"
#include "ninfer/ops/column_topk.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/linear_topk.h"

#include "core/device.h"
#include "core/decode_graph.h"
#include "ops/linear/kernels/q8/q8_instances.cuh"
#include "ops/linear/swiglu/q8/launch.cuh"
#include "ops/op_tester.h"

#include <cuda_bf16.h>

#include <cstring>
#include <iostream>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

constexpr std::int32_t kRows       = 248320;
constexpr std::int32_t kHidden     = 2048;
constexpr std::int32_t kTopK       = 16;
constexpr std::int32_t kMaxColumns = 56;

std::uint64_t next_random(std::uint64_t& state) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return state >> 33;
}

struct Fixture {
    DeviceBuffer payload;
    DeviceBuffer hidden;
    Weight head{};
};

Fixture make_fixture(std::uint64_t seed) {
    // One BF16 scale per row and packed E4M3 codes; the values only need to be representative
    // (non-degenerate, mixed signs) so the top-16 sets are well separated. Codes 0x7F/0xFF are
    // the E4M3FN NaN pattern and are avoided.
    const std::uint64_t code_bytes   = static_cast<std::uint64_t>(kRows) * kHidden;
    const std::uint64_t scale_offset = (code_bytes + 255) / 256 * 256;
    const std::uint64_t scale_bytes  = static_cast<std::uint64_t>(kRows) * 2;
    Fixture fixture{DeviceBuffer(ninfer::test::cuda_environment().context.device(),
                                 static_cast<std::size_t>(scale_offset + scale_bytes)),
                    DeviceBuffer(ninfer::test::cuda_environment().context.device(),
                                 static_cast<std::size_t>(kMaxColumns) * kHidden * 2),
                    {}};
    {
        std::vector<std::uint8_t> codes(static_cast<std::size_t>(code_bytes));
        std::uint64_t state = seed;
        for (std::size_t i = 0; i < codes.size(); i += 4) {
            const auto word = static_cast<std::uint32_t>(next_random(state));
            std::memcpy(&codes[i], &word, std::min<std::size_t>(4, codes.size() - i));
        }
        for (auto& code : codes) code = static_cast<std::uint8_t>(code % 0x7Fu);
        std::vector<std::uint16_t> scales(static_cast<std::size_t>(kRows));
        for (auto& scale : scales) {
            scale = __bfloat16_as_ushort(__float2bfloat16_rn(
                0.05F + 0.31F * static_cast<float>(next_random(state) % 1024) / 1024.0F));
        }
        fixture.payload.copy_from_host(codes.data(), codes.size());
        fixture.payload.copy_from_host(scales.data(), scales.size() * 2, scale_offset);
    }
    fixture.head.device           = fixture.payload.device();
    fixture.head.payload          = fixture.payload.data();
    fixture.head.payload_bytes    = fixture.payload.size();
    fixture.head.high_plane_bytes = 0;
    fixture.head.qtype            = QType::FP8_E4M3FN_ROW_BF16;
    fixture.head.group_size       = kHidden;
    fixture.head.shape[0]         = kRows;
    fixture.head.shape[1]         = kHidden;
    fixture.head.padded_shape[0]  = kRows;
    fixture.head.padded_shape[1]  = kHidden;
    fixture.head.ndim             = 2;
    fixture.head.qdata            = fixture.payload.data();
    fixture.head.qhigh            = nullptr;
    fixture.head.scales           = fixture.payload.data() + scale_offset;
    fixture.head.n                = kRows;
    fixture.head.k                = kHidden;
    fixture.head.group            = kHidden;
    fixture.head.layout           = QuantLayout::RowScale;
    fixture.head.scale_dtype      = DType::BF16;
    fixture.head.scale_ne[0]      = kRows;
    fixture.head.scale_nb[0]      = 2;
    fixture.head.scale_nb[1]      = static_cast<std::int64_t>(kRows) * 2;
    fixture.head.scale_nb[2]      = fixture.head.scale_nb[1];
    fixture.head.scale_nb[3]      = fixture.head.scale_nb[1];
    return fixture;
}

std::vector<__nv_bfloat16> make_hidden(std::uint64_t seed) {
    std::vector<__nv_bfloat16> input(static_cast<std::size_t>(kMaxColumns) * kHidden);
    std::uint64_t state = seed;
    for (auto& value : input) {
        value = __float2bfloat16_rn(
            (static_cast<float>(next_random(state) % 4096) / 4096.0F - 0.5F) * 3.0F);
    }
    return input;
}

int failures = 0;

void check_bitwise(const char* what, const std::vector<std::int32_t>& got_ids,
                   const std::vector<float>& got_scores, const std::vector<std::int32_t>& ref_ids,
                   const std::vector<float>& ref_scores) {
    std::size_t bad = 0;
    for (std::size_t i = 0; i < got_ids.size(); ++i) {
        const auto got_bits = __builtin_bit_cast(std::uint32_t, got_scores[i]);
        const auto ref_bits = __builtin_bit_cast(std::uint32_t, ref_scores[i]);
        if (got_ids[i] != ref_ids[i] || got_bits != ref_bits) {
            if (bad < 8) {
                std::cerr << what << " [" << i << "] ids " << got_ids[i] << " vs " << ref_ids[i]
                          << " scores " << got_bits << " vs " << ref_bits << '\n';
            }
            ++bad;
        }
    }
    if (bad) {
        std::cerr << what << ": " << bad << "/" << got_ids.size() << " differing\n";
        failures += 1;
    }
}

void run_fused_cases(const Fixture& fixture, const std::vector<__nv_bfloat16>& host_hidden) {
    auto hidden_storage = to_device(host_hidden);
    for (std::int32_t columns : {1, 5, 7, 8, 16, 24}) {
        DeviceBuffer logits_buffer(ninfer::test::cuda_environment().context.device(),
                                   static_cast<std::size_t>(kRows) * columns * 2);
        DeviceBuffer ref_ids(ninfer::test::cuda_environment().context.device(),
                             static_cast<std::size_t>(kTopK) * columns * 4);
        DeviceBuffer ref_scores(ninfer::test::cuda_environment().context.device(),
                                static_cast<std::size_t>(kTopK) * columns * 4);
        DeviceBuffer fused_ids(ninfer::test::cuda_environment().context.device(),
                               static_cast<std::size_t>(kTopK) * columns * 4);
        DeviceBuffer fused_scores(ninfer::test::cuda_environment().context.device(),
                                  static_cast<std::size_t>(kTopK) * columns * 4);
        Tensor hidden(hidden_storage.span(), DType::BF16, {kHidden, columns});
        Tensor logits(logits_buffer.span(), DType::BF16, {kRows, columns});
        Tensor ids_ref(ref_ids.span(), DType::I32, {kTopK, columns, 1});
        Tensor scores_ref(ref_scores.span(), DType::FP32, {kTopK, columns, 1});
        Tensor ids_fused(fused_ids.span(), DType::I32, {kTopK, columns});
        Tensor scores_fused(fused_scores.span(), DType::FP32, {kTopK, columns});
        ref_ids.fill(0xcd);
        ref_scores.fill(0xff);
        fused_ids.fill(0xcd);
        fused_scores.fill(0xff);

        const auto exact = ops::linear_topk_workspace_capacity_bytes(
            QType::FP8_E4M3FN_ROW_BF16, kRows, kHidden, columns, columns);
        DeviceBuffer scratch(ninfer::test::cuda_environment().context.device(), exact);
        MemoryArena workspace(scratch.span());

        auto& execution = ninfer::test::cuda_environment().default_execution;
        ops::linear(hidden, fixture.head, logits, execution);
        ops::column_topk(logits.view({kRows, columns, 1}), ids_ref, scores_ref, execution);
        ops::linear_topk(hidden, fixture.head, kRows, ids_fused, scores_fused, workspace,
                         execution);
        cuda_synchronize();

        const auto ref_ids_host    = from_device<std::int32_t>(ref_ids.data(), ref_ids.size() / 4);
        const auto ref_scores_host = from_device<float>(ref_scores.data(), ref_scores.size() / 4);
        const auto ids_host    = from_device<std::int32_t>(fused_ids.data(), fused_ids.size() / 4);
        const auto scores_host = from_device<float>(fused_scores.data(), fused_scores.size() / 4);
        check_bitwise("fused eager", ids_host, scores_host, ref_ids_host, ref_scores_host);
        if (workspace.used() != 0 || workspace.peak_used() > exact) {
            std::cerr << "fused workspace scope/peak failure at " << columns << '\n';
            failures += 1;
        }

        // Graph capture + two replays: the captured topology must replay bitwise.
        DeviceBuffer replay_ids(ninfer::test::cuda_environment().context.device(),
                                fused_ids.size());
        DeviceBuffer replay_scores(ninfer::test::cuda_environment().context.device(),
                                   fused_scores.size());
        DeviceBuffer replay_scratch(ninfer::test::cuda_environment().context.device(), exact);
        DeviceContext context;
        DecodeGraphDefinition definition;
        definition.capture(context.stream(), [&] {
            Tensor replay_ids_tensor(replay_ids.span(), DType::I32, {kTopK, columns});
            Tensor replay_scores_tensor(replay_scores.span(), DType::FP32, {kTopK, columns});
            MemoryArena replay_workspace(replay_scratch.span());
            ops::linear_topk(hidden, fixture.head, kRows, replay_ids_tensor, replay_scores_tensor,
                             replay_workspace, context.execution_view());
        });
        DecodeGraphExecutable graph;
        graph.instantiate(definition);
        graph.launch(context.stream());
        cuda_synchronize(context.stream());
        auto r0 = from_device<std::int32_t>(replay_ids.data(), kTopK * columns);
        auto s0 = from_device<float>(replay_scores.data(), kTopK * columns);
        graph.launch(context.stream());
        cuda_synchronize(context.stream());
        auto r1 = from_device<std::int32_t>(replay_ids.data(), kTopK * columns);
        auto s1 = from_device<float>(replay_scores.data(), kTopK * columns);
        check_bitwise("fused replay-1", r0, s0, ids_host, scores_host);
        check_bitwise("fused replay-2", r1, s1, ids_host, scores_host);
    }
}

// Beyond the sliced ladder the fused profile runs its MMA producer; the dense route has no
// bitwise counterpart there, so the contract is replay-to-replay bitwise stability.
void run_wide_replay_cases(const Fixture& fixture, const std::vector<__nv_bfloat16>& host_hidden) {
    auto hidden_storage = to_device(host_hidden);
    for (std::int32_t columns : {25, 32, 40, 56}) {
        const auto exact = ops::linear_topk_workspace_capacity_bytes(
            QType::FP8_E4M3FN_ROW_BF16, kRows, kHidden, columns, columns);
        DeviceBuffer ids_a(ninfer::test::cuda_environment().context.device(),
                           static_cast<std::size_t>(kTopK) * columns * 4);
        DeviceBuffer scores_a(ninfer::test::cuda_environment().context.device(),
                              static_cast<std::size_t>(kTopK) * columns * 4);
        DeviceBuffer ids_b(ninfer::test::cuda_environment().context.device(),
                           static_cast<std::size_t>(kTopK) * columns * 4);
        DeviceBuffer scores_b(ninfer::test::cuda_environment().context.device(),
                              static_cast<std::size_t>(kTopK) * columns * 4);
        DeviceBuffer scratch(ninfer::test::cuda_environment().context.device(), exact);
        Tensor hidden(hidden_storage.span(), DType::BF16, {kHidden, columns});
        Tensor ids_a_t(ids_a.span(), DType::I32, {kTopK, columns});
        Tensor scores_a_t(scores_a.span(), DType::FP32, {kTopK, columns});
        MemoryArena workspace(scratch.span());
        auto& execution = ninfer::test::cuda_environment().default_execution;
        ops::linear_topk(hidden, fixture.head, kRows, ids_a_t, scores_a_t, workspace, execution);
        cuda_synchronize();
        DeviceContext context;
        DecodeGraphDefinition definition;
        definition.capture(context.stream(), [&] {
            Tensor ids_b_t(ids_b.span(), DType::I32, {kTopK, columns});
            Tensor scores_b_t(scores_b.span(), DType::FP32, {kTopK, columns});
            MemoryArena replay_workspace(scratch.span());
            ops::linear_topk(hidden, fixture.head, kRows, ids_b_t, scores_b_t, replay_workspace,
                             context.execution_view());
        });
        DecodeGraphExecutable graph;
        graph.instantiate(definition);
        graph.launch(context.stream());
        cuda_synchronize(context.stream());
        auto r0 = from_device<std::int32_t>(ids_b.data(), kTopK * columns);
        auto s0 = from_device<float>(scores_b.data(), kTopK * columns);
        graph.launch(context.stream());
        cuda_synchronize(context.stream());
        auto r1 = from_device<std::int32_t>(ids_b.data(), kTopK * columns);
        auto s1 = from_device<float>(scores_b.data(), kTopK * columns);
        check_bitwise("wide replay", r0, s0, r1, s1);
        auto e0 = from_device<std::int32_t>(ids_a.data(), kTopK * columns);
        auto f0 = from_device<float>(scores_a.data(), kTopK * columns);
        check_bitwise("wide eager-vs-replay", r0, s0, e0, f0);
    }
}

// The draft MLP rungs must be bitwise the 64-token tile at the same tokens. Both schedules are
// instantiated here so the comparison does not depend on which rung the selector picks.
void run_swiglu_rungs() {
    constexpr int kIntermediate = 12288;
    constexpr int kInput        = 2048;
    using OldSchedule           = ninfer::ops::detail::Q8A16MmaSchedule<32, 64, 64, 32, 16, 2, 3>;
    using New8                  = ninfer::ops::detail::Q8A16MmaSchedule<32, 8, 64, 16, 8, 2, 3>;
    using New16                 = ninfer::ops::detail::Q8A16MmaSchedule<32, 16, 64, 16, 8, 2, 3>;

    const std::size_t code_bytes  = static_cast<std::size_t>(kIntermediate) * kInput;
    const std::size_t scale_bytes = static_cast<std::size_t>(kIntermediate) * (kInput / 32) * 2;
    DeviceBuffer weight_payload(ninfer::test::cuda_environment().context.device(),
                                code_bytes + scale_bytes);
    {
        std::vector<std::uint8_t> codes(code_bytes);
        std::vector<std::uint16_t> scales(scale_bytes / 2);
        std::uint64_t state = 99;
        for (auto& code : codes) code = static_cast<std::uint8_t>(next_random(state));
        for (auto& scale : scales) scale = static_cast<std::uint16_t>(next_random(state));
        weight_payload.copy_from_host(codes.data(), codes.size());
        weight_payload.copy_from_host(scales.data(), scales.size() * 2, code_bytes);
    }
    Weight weight{};
    weight.device           = weight_payload.device();
    weight.payload          = weight_payload.data();
    weight.payload_bytes    = weight_payload.size();
    weight.high_plane_bytes = 0;
    weight.qtype            = QType::Q8_G32_FP16;
    weight.group_size       = 32;
    weight.shape[0]         = kIntermediate;
    weight.shape[1]         = kInput;
    weight.padded_shape[0]  = kIntermediate;
    weight.padded_shape[1]  = kInput;
    weight.ndim             = 2;
    weight.qdata            = weight_payload.data();
    weight.qhigh            = nullptr;
    weight.scales           = weight_payload.data() + code_bytes;
    weight.n                = kIntermediate;
    weight.k                = kInput;
    weight.group            = 32;
    weight.layout           = QuantLayout::RowSplit;
    weight.scale_dtype      = DType::FP16;

    auto& execution = ninfer::test::cuda_environment().default_execution;
    for (int tokens : {1, 2, 5, 6, 7, 8, 9, 13, 16}) {
        DeviceBuffer input(ninfer::test::cuda_environment().context.device(),
                           static_cast<std::size_t>(kInput) * tokens * 2);
        {
            std::vector<__nv_bfloat16> host(static_cast<std::size_t>(kInput) * tokens);
            std::uint64_t state = 1000 + static_cast<std::uint64_t>(tokens);
            for (auto& value : host) {
                value = __float2bfloat16_rn(
                    static_cast<float>(next_random(state) % 8192) / 8192.0F - 1.0F);
            }
            input.copy_from_host(host.data(), host.size() * 2);
        }
        DeviceBuffer old_out(ninfer::test::cuda_environment().context.device(),
                             static_cast<std::size_t>(kIntermediate) * tokens * 2);
        DeviceBuffer new_out(ninfer::test::cuda_environment().context.device(),
                             static_cast<std::size_t>(kIntermediate) * tokens * 2);
        old_out.fill(0xcd);
        new_out.fill(0xcd);
        Tensor x(input.span(), DType::BF16, {kInput, tokens});
        Tensor out_old(old_out.span(), DType::BF16, {kIntermediate, tokens});
        Tensor out_new(new_out.span(), DType::BF16, {kIntermediate, tokens});
        ninfer::ops::detail::launch_q8_swiglu_mma<OldSchedule>(x, weight, out_old,
                                                               execution.stream());
        if (tokens <= 8) {
            ninfer::ops::detail::launch_q8_swiglu_mma<New8>(x, weight, out_new, execution.stream());
        } else {
            ninfer::ops::detail::launch_q8_swiglu_mma<New16>(x, weight, out_new,
                                                             execution.stream());
        }
        cuda_synchronize();
        const auto a    = from_device<std::uint16_t>(old_out.data(), old_out.size() / 2);
        const auto b    = from_device<std::uint16_t>(new_out.data(), new_out.size() / 2);
        std::size_t bad = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (a[i] != b[i]) {
                if (bad < 8) {
                    std::cerr << "swiglu tokens " << tokens << " word " << i << ": " << a[i]
                              << " vs " << b[i] << '\n';
                }
                ++bad;
            }
        }
        if (bad) {
            std::cerr << "swiglu small-T rung tokens " << tokens << ": " << bad << "/" << a.size()
                      << " words differ\n";
            failures += 1;
        }
    }
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: the DFlash head contract test needs a CUDA device\n";
        return 77;
    }
    const auto fixture = make_fixture(12345);
    const auto hidden  = make_hidden(67890);
    run_fused_cases(fixture, hidden);
    run_wide_replay_cases(fixture, hidden);
    run_swiglu_rungs();
    if (failures == 0) std::cout << "dflash head contracts OK\n";
    return failures == 0 ? 0 : 1;
}
