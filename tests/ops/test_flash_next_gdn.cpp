#include "ninfer/ops/flash_next_gdn.h"
#include "ninfer/ops/gdn_replay.h"

#include "core/gdn_replay_records.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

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

void store_bf16(DeviceBuffer& storage, std::size_t element, float value) {
    const std::uint16_t bits = f32_to_bf16(value);
    storage.copy_from_host(&bits, sizeof(bits), element * sizeof(bits));
}

// The canonical row-scaled FP8 object (codes at 0, the BF16 scale plane at the 256-aligned
// offset) with unit row scales and every code zero except the listed exact 1.0 (E4M3 0x38)
// entries. On the fixture's one-hot input the represented projection is exactly the BF16
// fixture's, so the closed-form expectation is unchanged.
DeviceBuffer fp8_unit_rows(int rows, int columns, const std::vector<std::pair<int, int>>& ones) {
    const std::size_t code_bytes = static_cast<std::size_t>(rows) * columns;
    const std::size_t scale_off  = (code_bytes + 255U) / 256U * 256U;
    DeviceBuffer storage(ninfer::test::cuda_environment().context.device(),
                         scale_off + static_cast<std::size_t>(rows) * 2);
    storage.fill();
    for (const auto& [row, column] : ones) {
        const std::uint8_t code = 0x38U;
        storage.copy_from_host(&code, 1, static_cast<std::size_t>(row) * columns + column);
    }
    std::vector<std::uint16_t> scales(rows, f32_to_bf16(1.0F));
    storage.copy_from_host(scales.data(), scales.size() * 2, scale_off);
    return storage;
}

Weight fp8_row_weight(const DeviceBuffer& storage, int rows, int columns) {
    const std::size_t code_bytes = static_cast<std::size_t>(rows) * columns;
    const std::size_t scale_off  = (code_bytes + 255U) / 256U * 256U;
    Weight out{};
    out.device        = storage.device();
    out.payload       = storage.data();
    out.qdata         = storage.data();
    out.scales        = static_cast<const std::uint8_t*>(storage.data()) + scale_off;
    out.payload_bytes = storage.size();
    out.qtype         = QType::FP8_E4M3FN_ROW_BF16;
    out.layout        = QuantLayout::RowScale;
    out.scale_dtype   = DType::BF16;
    out.n = out.shape[0] = out.padded_shape[0] = rows;
    out.k = out.shape[1] = out.padded_shape[1] = columns;
    out.group_size                             = static_cast<std::uint32_t>(columns);
    out.group                                  = columns;
    out.ndim                                   = 2;
    out.scale_ne[0]                            = rows;
    out.scale_nb[0]                            = 2;
    out.scale_nb[1] = out.scale_nb[2] = out.scale_nb[3] = static_cast<std::int64_t>(rows) * 2;
    return out;
}

// The two registered head geometries: the Flash-Next 125B block and its Qwen4-35B-A3B sibling.
// Both keep 16 key heads of 128; they differ in value heads (48 vs 32) and therefore in the
// convolution width (2*2048 + value_heads*128).
struct GdnGeometry {
    int hidden;
    int value_heads;
    int convolution;
    int layers;
    const char* label;
};

constexpr int kQkHeads = 16;
constexpr int kHeadDim = 128;
constexpr GdnGeometry kGeometry125B{2560, 48, 10240, 36, "Flash-Next 125B"};
constexpr GdnGeometry kGeometry35B{2048, 32, 8192, 30, "Qwen4-35B"};

int run(const GdnGeometry& geo) {
    const int hidden      = geo.hidden;
    constexpr int qk      = kQkHeads * kHeadDim;
    const int value       = geo.value_heads * kHeadDim;
    const int convolution = geo.convolution;
    const auto matrix     = [](int rows, int columns) {
        DeviceBuffer result(ninfer::test::cuda_environment().context.device(),
                            static_cast<std::size_t>(rows) * columns * sizeof(std::uint16_t));
        result.fill();
        return result;
    };

    std::vector<float> input(hidden, 0.0F);
    input[0]              = 1.0F;
    DeviceBuffer d_input  = to_device_bf16(input);
    DeviceBuffer d_a      = matrix(geo.value_heads, hidden);
    DeviceBuffer d_b      = matrix(geo.value_heads, hidden);
    DeviceBuffer d_qkv    = matrix(convolution, hidden);
    DeviceBuffer d_z      = matrix(value, hidden);
    DeviceBuffer d_output = matrix(hidden, value);
    store_bf16(d_qkv, 0, 1.0F);
    store_bf16(d_qkv, static_cast<std::size_t>(qk) * hidden, 1.0F);
    store_bf16(d_qkv, static_cast<std::size_t>(2 * qk) * hidden, 1.0F);
    store_bf16(d_z, 0, 1.0F);
    store_bf16(d_output, 0, 1.0F);

    DeviceBuffer d_a_log(ninfer::test::cuda_environment().context.device(),
                         geo.value_heads * sizeof(float));
    DeviceBuffer d_dt_bias(ninfer::test::cuda_environment().context.device(),
                           geo.value_heads * sizeof(float));
    d_a_log.fill();
    d_dt_bias.fill();
    DeviceBuffer d_conv(ninfer::test::cuda_environment().context.device(),
                        static_cast<std::size_t>(convolution) * 4 * sizeof(std::uint16_t));
    d_conv.fill();
    store_bf16(d_conv, static_cast<std::size_t>(3) * convolution, 1.0F);
    store_bf16(d_conv, static_cast<std::size_t>(3) * convolution + qk, 1.0F);
    store_bf16(d_conv, static_cast<std::size_t>(3) * convolution + 2 * qk, 1.0F);
    DeviceBuffer d_norm(ninfer::test::cuda_environment().context.device(),
                        128 * sizeof(std::uint16_t));
    d_norm.fill();
    store_bf16(d_norm, 0, 1.0F);

    DeviceBuffer d_conv_state(ninfer::test::cuda_environment().context.device(),
                              static_cast<std::size_t>(convolution) * 3 * sizeof(std::uint16_t));
    DeviceBuffer d_recurrent_state(ninfer::test::cuda_environment().context.device(),
                                   static_cast<std::size_t>(128) * 128 * geo.value_heads *
                                       sizeof(float));
    d_conv_state.fill();
    d_recurrent_state.fill();
    GuardedDeviceBuffer d_destination(hidden * sizeof(std::uint16_t));

    ops::FlashNextGdnWeights weights{
        .a_log        = Tensor(d_a_log.data(), ninfer::test::cuda_environment().context.device(),
                               DType::FP32, {geo.value_heads}),
        .dt_bias      = Tensor(d_dt_bias.data(), ninfer::test::cuda_environment().context.device(),
                               DType::FP32, {geo.value_heads}),
        .convolution  = Tensor(d_conv.data(), ninfer::test::cuda_environment().context.device(),
                               DType::BF16, {convolution, 4}),
        .a_projection = bf16_weight(d_a, geo.value_heads, hidden),
        .b_projection = bf16_weight(d_b, geo.value_heads, hidden),
        .query_key_value = bf16_weight(d_qkv, convolution, hidden),
        .output_gate     = bf16_weight(d_z, value, hidden),
        .norm            = Tensor(d_norm.data(), ninfer::test::cuda_environment().context.device(),
                                  DType::BF16, {128}),
        .output          = bf16_weight(d_output, hidden, value),
    };
    Tensor input_tensor(d_input.data(), ninfer::test::cuda_environment().context.device(),
                        DType::BF16, {hidden, 1});
    Tensor conv_state(d_conv_state.data(), ninfer::test::cuda_environment().context.device(),
                      DType::BF16, {convolution, 3});
    Tensor recurrent_state(d_recurrent_state.data(),
                           ninfer::test::cuda_environment().context.device(), DType::FP32,
                           {128, 128, geo.value_heads});
    Tensor destination(d_destination.data(), ninfer::test::cuda_environment().context.device(),
                       DType::BF16, {hidden, 1});
    MemoryArena workspace(ops::flash_next_gdn_workspace_capacity_bytes(1));
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    int multiprocessors = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
    ops::flash_next_gdn(input_tensor, weights, conv_state, conv_state, recurrent_state,
                        recurrent_state, destination, workspace,
                        cuda_environment().context.execution_view());
    cuda_synchronize();

    const auto bf16 = [](double value) {
        return static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(value))));
    };
    const double silu_one      = bf16(1.0 / (1.0 + std::exp(-1.0)));
    const double normalized_qk = silu_one / std::sqrt(silu_one * silu_one + 1.0e-6);
    const double recurrent =
        bf16((1.0 / std::sqrt(128.0)) * 0.5 * silu_one * normalized_qk * normalized_qk);
    const double normalized = recurrent / std::sqrt(recurrent * recurrent / 128.0 + 1.0e-6);
    std::vector<double> expected(hidden, 0.0);
    expected[0]  = bf16(normalized * (1.0 / (1.0 + std::exp(-1.0))));
    int failures = verify_pointwise("Flash-Next GDN complete block",
                                    from_device_bf16(d_destination.data(), hidden), expected,
                                    {/*absolute*/ 2.0e-2, /*relative*/ 3.0e-3});
    failures += d_destination.verify_guards("Flash-Next GDN destination");
    return failures;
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

DeviceBuffer bf16_pattern_buffer(std::size_t elements, std::uint32_t seed, float magnitude,
                                 float offset = 0.0F) {
    std::vector<std::uint16_t> bits(elements);
    for (std::size_t index = 0; index < elements; ++index) {
        bits[index] =
            f32_to_bf16(offset + pattern(seed + static_cast<std::uint32_t>(index), magnitude));
    }
    return to_device(bits);
}

struct PendingFoldCase {
    std::int32_t width;
    // Previous round: record row e verified slot previous_slots[e] and committed commits[e].
    std::vector<std::int32_t> previous_slots;
    std::vector<std::int32_t> commits;
    // This round: verify row b reads slot sources[b] with valid[b] columns.
    std::vector<std::int32_t> sources;
    std::vector<std::int32_t> valid;
};

// The fused pending fold must be bitwise identical to folding the previous round's records with
// gdn_replay_fold and then recording this round from the folded states.
int run_pending_fold(const PendingFoldCase& test, const GdnGeometry& geo) {
    const int hidden                    = geo.hidden;
    const int value                     = geo.value_heads * kHeadDim;
    const int convolution               = geo.convolution;
    const std::int32_t layers           = geo.layers;
    constexpr std::int32_t tested_layer = 7;
    constexpr std::int32_t slot_count   = 6;
    const std::int32_t width            = test.width;
    const auto previous_rows            = static_cast<std::int32_t>(test.previous_slots.size());
    const auto batch                    = static_cast<std::int32_t>(test.sources.size());
    const std::int32_t capacity         = std::max(previous_rows, batch);
    const std::string label = std::string(geo.label) +
                              " GDN pending fold W=" + std::to_string(width) +
                              " R=" + std::to_string(previous_rows) + " B=" + std::to_string(batch);

    DeviceBuffer d_a =
        bf16_pattern_buffer(static_cast<std::size_t>(geo.value_heads) * hidden, 11U, 0.02F);
    DeviceBuffer d_b =
        bf16_pattern_buffer(static_cast<std::size_t>(geo.value_heads) * hidden, 13U, 0.02F);
    DeviceBuffer d_qkv =
        bf16_pattern_buffer(static_cast<std::size_t>(convolution) * hidden, 17U, 0.02F);
    DeviceBuffer d_z = bf16_pattern_buffer(static_cast<std::size_t>(value) * hidden, 19U, 0.02F);
    DeviceBuffer d_output =
        bf16_pattern_buffer(static_cast<std::size_t>(hidden) * value, 23U, 0.02F);
    DeviceBuffer d_conv = bf16_pattern_buffer(static_cast<std::size_t>(convolution) * 4, 29U, 0.3F);
    DeviceBuffer d_norm = bf16_pattern_buffer(128, 31U, 0.2F, 1.0F);
    std::vector<float> a_log(geo.value_heads), dt_bias(geo.value_heads);
    for (int head = 0; head < geo.value_heads; ++head) {
        a_log[head]   = 0.5F + pattern(37U + head, 0.5F);
        dt_bias[head] = pattern(41U + head, 0.5F);
    }
    DeviceBuffer d_a_log   = to_device(a_log);
    DeviceBuffer d_dt_bias = to_device(dt_bias);
    const ops::FlashNextGdnWeights weights{
        .a_log        = Tensor(d_a_log.data(), ninfer::test::cuda_environment().context.device(),
                               DType::FP32, {geo.value_heads}),
        .dt_bias      = Tensor(d_dt_bias.data(), ninfer::test::cuda_environment().context.device(),
                               DType::FP32, {geo.value_heads}),
        .convolution  = Tensor(d_conv.data(), ninfer::test::cuda_environment().context.device(),
                               DType::BF16, {convolution, 4}),
        .a_projection = bf16_weight(d_a, geo.value_heads, hidden),
        .b_projection = bf16_weight(d_b, geo.value_heads, hidden),
        .query_key_value = bf16_weight(d_qkv, convolution, hidden),
        .output_gate     = bf16_weight(d_z, value, hidden),
        .norm            = Tensor(d_norm.data(), ninfer::test::cuda_environment().context.device(),
                                  DType::BF16, {128}),
        .output          = bf16_weight(d_output, hidden, value),
    };

    const GdnReplayRecordSpec spec{.layers          = layers,
                                   .record_capacity = capacity,
                                   .width           = width,
                                   .conv_channels   = convolution,
                                   .qk_heads        = kQkHeads,
                                   .value_heads     = geo.value_heads,
                                   .key_dim         = 128,
                                   .value_dim       = 128};
    LayoutBuilder record_builder;
    const GdnReplayRecordLayout record_layout = plan_gdn_replay_records(record_builder, spec);
    const std::size_t record_bytes            = record_builder.finish(256);
    DeviceBuffer record_storage(ninfer::test::cuda_environment().context.device(), record_bytes);
    DeviceBuffer snapshot_storage(ninfer::test::cuda_environment().context.device(), record_bytes);
    record_storage.fill(0);
    snapshot_storage.fill(0xff);
    const GdnReplayRecords records(
        MemorySpan{record_storage.data(), record_bytes, record_storage.device()}, record_layout);
    const GdnReplayRecords snapshot(
        MemorySpan{snapshot_storage.data(), record_bytes, snapshot_storage.device()},
        record_layout);

    LayoutBuilder state_builder;
    const LinearAttentionStatePoolLayout state_layout = plan_linear_attention_state_pool(
        state_builder, {.layers         = static_cast<std::uint32_t>(layers),
                        .conv_channels  = convolution,
                        .conv_width     = 3,
                        .value_heads    = geo.value_heads,
                        .value_head_dim = 128,
                        .key_head_dim   = 128,
                        .slot_count     = slot_count,
                        .conv_dtype     = DType::BF16});
    DeviceBuffer state_storage(ninfer::test::cuda_environment().context.device(),
                               state_builder.finish(256));
    state_storage.fill(0);
    LinearAttentionStatePool state_pool(
        MemorySpan{state_storage.data(), state_storage.size(), state_storage.device()},
        state_layout);
    const auto layer_state  = state_pool.layer_view(static_cast<std::uint32_t>(tested_layer));
    Tensor conv_states      = layer_state.conv;
    Tensor recurrent_states = layer_state.recurrent;
    {
        DeviceBuffer conv_init = bf16_pattern_buffer(conv_states.numel(), 43U, 0.5F);
        std::vector<float> recurrent_init(recurrent_states.numel());
        for (std::size_t index = 0; index < recurrent_init.size(); ++index) {
            recurrent_init[index] = pattern(47U + static_cast<std::uint32_t>(index), 0.01F);
        }
        CUDA_CHECK(cudaMemcpy(conv_states.data, conv_init.data(), conv_states.bytes(),
                              cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(recurrent_states.data, recurrent_init.data(),
                              recurrent_states.bytes(), cudaMemcpyHostToDevice));
    }

    MemoryArena workspace(
        ops::flash_next_gdn_workspace_capacity_bytes(width * std::max(previous_rows, batch)));
    const auto record_round = [&](std::int32_t rows, const std::vector<std::int32_t>& slots,
                                  const std::vector<std::int32_t>& valid, std::uint32_t seed,
                                  DeviceBuffer& destination,
                                  const ops::FlashNextGdnPendingFold* pending) {
        DeviceBuffer input =
            bf16_pattern_buffer(static_cast<std::size_t>(hidden) * width * rows, seed, 1.0F);
        DeviceBuffer d_valid = to_device(valid);
        DeviceBuffer d_slots = to_device(slots);
        const Tensor input_tensor(input.data(), ninfer::test::cuda_environment().context.device(),
                                  DType::BF16, {hidden, width * rows});
        const Tensor valid_tensor(d_valid.data(), ninfer::test::cuda_environment().context.device(),
                                  DType::I32, {rows});
        const Tensor slot_tensor(d_slots.data(), ninfer::test::cuda_environment().context.device(),
                                 DType::I32, {rows});
        Tensor destination_tensor(destination.data(),
                                  ninfer::test::cuda_environment().context.device(), DType::BF16,
                                  {hidden, width * rows});
        ops::flash_next_gdn_replay_record(
            input_tensor, weights, conv_states, recurrent_states, valid_tensor, slot_tensor,
            records.layer(tested_layer, rows), destination_tensor, workspace, nullptr, pending);
        cuda_synchronize();
    };

    // Previous round: every record column written from the initial states.
    DeviceBuffer previous_out(ninfer::test::cuda_environment().context.device(),
                              static_cast<std::size_t>(hidden) * width * previous_rows * 2);
    record_round(previous_rows, test.previous_slots,
                 std::vector<std::int32_t>(static_cast<std::size_t>(previous_rows), width), 53U,
                 previous_out, nullptr);
    copy_gdn_replay_record_rows(records, snapshot, previous_rows, nullptr);
    cuda_synchronize();
    const auto initial_states = from_device<std::uint8_t>(state_storage, state_storage.size());

    // Reference: fold, then record this round.
    std::vector<ops::GdnReplayFoldRow> fold_rows;
    std::vector<std::int32_t> device_rows;
    for (std::int32_t entry = 0; entry < previous_rows; ++entry) {
        const std::int32_t slot   = test.previous_slots[static_cast<std::size_t>(entry)];
        const std::int32_t commit = test.commits[static_cast<std::size_t>(entry)];
        fold_rows.push_back({slot, slot, commit});
        device_rows.insert(device_rows.end(), {slot, slot, commit, 0});
    }
    const ops::GdnReplayFoldPlan fold_plan(records, state_pool.all_layers_view());
    fold_plan.execute(fold_rows, nullptr);
    DeviceBuffer reference_out(ninfer::test::cuda_environment().context.device(),
                               static_cast<std::size_t>(hidden) * width * batch * 2);
    record_round(batch, test.sources, test.valid, 59U, reference_out, nullptr);
    const GdnReplayRecordLayer reference_layer = records.layer(tested_layer, batch);
    const auto reference_states = from_device<std::uint8_t>(state_storage, state_storage.size());
    // The verify writes record columns [0, valid) of each row only; columns past valid keep
    // whatever the buffer held and are never read (folds read [0, commit), commit <= valid).
    const auto valid_columns = [&](const Tensor& plane) {
        const std::vector<std::uint8_t> all = from_device<std::uint8_t>(plane.data, plane.bytes());
        const std::size_t column_bytes      = all.size() / static_cast<std::size_t>(width * batch);
        std::vector<std::uint8_t> written;
        for (std::int32_t row = 0; row < batch; ++row) {
            const auto begin =
                all.begin() +
                static_cast<std::ptrdiff_t>(static_cast<std::size_t>(row * width) * column_bytes);
            written.insert(written.end(), begin,
                           begin + static_cast<std::ptrdiff_t>(
                                       static_cast<std::size_t>(test.valid[row]) * column_bytes));
        }
        return written;
    };
    const auto reference_conv  = valid_columns(reference_layer.conv);
    const auto reference_key   = valid_columns(reference_layer.key);
    const auto reference_value = valid_columns(reference_layer.value);
    const auto reference_gate  = valid_columns(reference_layer.gate);

    // Fused: restore the unfolded states and scribble over the live records, which this round
    // overwrites while the fold reads the snapshot.
    CUDA_CHECK(cudaMemcpy(state_storage.data(), initial_states.data(), initial_states.size(),
                          cudaMemcpyHostToDevice));
    record_storage.fill(0x7f);
    DeviceBuffer d_pending = to_device(device_rows);
    const ops::FlashNextGdnPendingFold pending{
        Tensor(d_pending.data(), ninfer::test::cuda_environment().context.device(), DType::I32,
               {4, previous_rows}),
        snapshot.layer(tested_layer, previous_rows)};
    DeviceBuffer fused_out(ninfer::test::cuda_environment().context.device(), reference_out.size());
    record_round(batch, test.sources, test.valid, 59U, fused_out, &pending);

    int failures           = 0;
    const auto expect_same = [&](const std::vector<std::uint8_t>& expected,
                                 const std::vector<std::uint8_t>& actual, const char* field) {
        if (expected != actual) {
            std::cerr << label << ": " << field << " differs from fold-then-record\n";
            ++failures;
        }
    };
    // Only the tested layer's states are compared: the reference fold also folds the other
    // layers from their zero records, which the single-layer fused op never touches.
    const auto layer_bytes = [&](const std::vector<std::uint8_t>& all, const Tensor& tensor) {
        const auto offset =
            static_cast<std::size_t>(static_cast<const std::uint8_t*>(tensor.data) -
                                     static_cast<const std::uint8_t*>(state_storage.data()));
        return std::vector<std::uint8_t>(all.begin() + static_cast<std::ptrdiff_t>(offset),
                                         all.begin() +
                                             static_cast<std::ptrdiff_t>(offset + tensor.bytes()));
    };
    const auto fused_states = from_device<std::uint8_t>(state_storage, state_storage.size());
    expect_same(layer_bytes(reference_states, conv_states), layer_bytes(fused_states, conv_states),
                "convolution states");
    expect_same(layer_bytes(reference_states, recurrent_states),
                layer_bytes(fused_states, recurrent_states), "recurrent states");
    expect_same(from_device<std::uint8_t>(reference_out, reference_out.size()),
                from_device<std::uint8_t>(fused_out, fused_out.size()), "block output");
    const GdnReplayRecordLayer fused_layer = records.layer(tested_layer, batch);
    expect_same(reference_conv, valid_columns(fused_layer.conv), "conv records");
    expect_same(reference_key, valid_columns(fused_layer.key), "key records");
    expect_same(reference_value, valid_columns(fused_layer.value), "value records");
    expect_same(reference_gate, valid_columns(fused_layer.gate), "gate records");
    if (layer_bytes(initial_states, recurrent_states) ==
        layer_bytes(fused_states, recurrent_states)) {
        std::cerr << label << ": the pending fold left the recurrent states unchanged\n";
        ++failures;
    }
    return failures;
}

// The decode route: the packed one-token batch update must produce the same block result as the
// prefill route at T=1 (identical inputs, zero initial states), writing the transitioned states
// into the selected slots. This is the path that instantiates the packed kernel per geometry.
int run_batch_update(const GdnGeometry& geo, bool fp8) {
    // The fused one-launch input block is instantiated for the 2048-hidden geometry only, so the
    // 35B/FP8 case takes it and the 125B/FP8 case exercises the same weights through the unfused
    // route (the geometry guard).
    const bool fused      = fp8 && geo.hidden == 2048;
    const int hidden      = geo.hidden;
    constexpr int qk      = kQkHeads * kHeadDim;
    const int value       = geo.value_heads * kHeadDim;
    const int convolution = geo.convolution;
    const auto matrix     = [](int rows, int columns) {
        DeviceBuffer result(ninfer::test::cuda_environment().context.device(),
                            static_cast<std::size_t>(rows) * columns * sizeof(std::uint16_t));
        result.fill();
        return result;
    };

    std::vector<float> input(hidden, 0.0F);
    input[0]              = 1.0F;
    DeviceBuffer d_input  = to_device_bf16(input);
    DeviceBuffer d_a      = matrix(geo.value_heads, hidden);
    DeviceBuffer d_b      = matrix(geo.value_heads, hidden);
    DeviceBuffer d_qkv    = fp8 ? fp8_unit_rows(convolution, hidden, {{0, 0}, {qk, 0}, {2 * qk, 0}})
                                : matrix(convolution, hidden);
    DeviceBuffer d_z      = fp8 ? fp8_unit_rows(value, hidden, {{0, 0}}) : matrix(value, hidden);
    DeviceBuffer d_output = matrix(hidden, value);
    if (!fp8) {
        store_bf16(d_qkv, 0, 1.0F);
        store_bf16(d_qkv, static_cast<std::size_t>(qk) * hidden, 1.0F);
        store_bf16(d_qkv, static_cast<std::size_t>(2 * qk) * hidden, 1.0F);
        store_bf16(d_z, 0, 1.0F);
    }
    store_bf16(d_output, 0, 1.0F);

    DeviceBuffer d_a_log(ninfer::test::cuda_environment().context.device(),
                         geo.value_heads * sizeof(float));
    DeviceBuffer d_dt_bias(ninfer::test::cuda_environment().context.device(),
                           geo.value_heads * sizeof(float));
    d_a_log.fill();
    d_dt_bias.fill();
    DeviceBuffer d_conv(ninfer::test::cuda_environment().context.device(),
                        static_cast<std::size_t>(convolution) * 4 * sizeof(std::uint16_t));
    d_conv.fill();
    store_bf16(d_conv, static_cast<std::size_t>(3) * convolution, 1.0F);
    store_bf16(d_conv, static_cast<std::size_t>(3) * convolution + qk, 1.0F);
    store_bf16(d_conv, static_cast<std::size_t>(3) * convolution + 2 * qk, 1.0F);
    DeviceBuffer d_norm(ninfer::test::cuda_environment().context.device(),
                        128 * sizeof(std::uint16_t));
    d_norm.fill();
    store_bf16(d_norm, 0, 1.0F);

    // One state slot, selected as both the source and the destination.
    DeviceBuffer d_conv_state(ninfer::test::cuda_environment().context.device(),
                              static_cast<std::size_t>(convolution) * 3 * sizeof(std::uint16_t));
    DeviceBuffer d_recurrent_state(ninfer::test::cuda_environment().context.device(),
                                   static_cast<std::size_t>(128) * 128 * geo.value_heads *
                                       sizeof(float));
    d_conv_state.fill();
    d_recurrent_state.fill();
    DeviceBuffer d_source_slots      = to_device(std::vector<std::int32_t>{0});
    DeviceBuffer d_destination_slots = to_device(std::vector<std::int32_t>{0});
    GuardedDeviceBuffer d_destination(hidden * sizeof(std::uint16_t));

    const ops::FlashNextGdnWeights weights{
        .a_log        = Tensor(d_a_log.data(), ninfer::test::cuda_environment().context.device(),
                               DType::FP32, {geo.value_heads}),
        .dt_bias      = Tensor(d_dt_bias.data(), ninfer::test::cuda_environment().context.device(),
                               DType::FP32, {geo.value_heads}),
        .convolution  = Tensor(d_conv.data(), ninfer::test::cuda_environment().context.device(),
                               DType::BF16, {convolution, 4}),
        .a_projection = bf16_weight(d_a, geo.value_heads, hidden),
        .b_projection = bf16_weight(d_b, geo.value_heads, hidden),
        .query_key_value = fp8 ? fp8_row_weight(d_qkv, convolution, hidden)
                               : bf16_weight(d_qkv, convolution, hidden),
        .output_gate = fp8 ? fp8_row_weight(d_z, value, hidden) : bf16_weight(d_z, value, hidden),
        .norm        = Tensor(d_norm.data(), ninfer::test::cuda_environment().context.device(),
                              DType::BF16, {128}),
        .output      = bf16_weight(d_output, hidden, value),
    };
    Tensor input_tensor(d_input.data(), ninfer::test::cuda_environment().context.device(),
                        DType::BF16, {hidden, 1});
    Tensor convolution_states(d_conv_state.data(),
                              ninfer::test::cuda_environment().context.device(), DType::BF16,
                              {convolution, 3, 1});
    Tensor recurrent_states(d_recurrent_state.data(),
                            ninfer::test::cuda_environment().context.device(), DType::FP32,
                            {128, 128, geo.value_heads, 1});
    Tensor source_slots(d_source_slots.data(), ninfer::test::cuda_environment().context.device(),
                        DType::I32, {1});
    Tensor destination_slots(d_destination_slots.data(),
                             ninfer::test::cuda_environment().context.device(), DType::I32, {1});
    Tensor destination(d_destination.data(), ninfer::test::cuda_environment().context.device(),
                       DType::BF16, {hidden, 1});
    MemoryArena workspace(ops::flash_next_gdn_workspace_capacity_bytes(1));
    ops::flash_next_gdn_batch_update(input_tensor, weights, convolution_states, recurrent_states,
                                     source_slots, destination_slots, destination, workspace,
                                     cuda_environment().context.stream());
    cuda_synchronize();

    const auto bf16 = [](double value) {
        return static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(value))));
    };
    const double silu_one      = bf16(1.0 / (1.0 + std::exp(-1.0)));
    const double normalized_qk = silu_one / std::sqrt(silu_one * silu_one + 1.0e-6);
    const double recurrent =
        bf16((1.0 / std::sqrt(128.0)) * 0.5 * silu_one * normalized_qk * normalized_qk);
    const double normalized = recurrent / std::sqrt(recurrent * recurrent / 128.0 + 1.0e-6);
    std::vector<double> expected(hidden, 0.0);
    expected[0]  = bf16(normalized * (1.0 / (1.0 + std::exp(-1.0))));
    int failures = verify_pointwise(std::string(geo.label) + " GDN batch update" +
                                        (fused ? " (FP8 fused input block)"
                                         : fp8 ? " (FP8 weights, unfused route)"
                                               : ""),
                                    from_device_bf16(d_destination.data(), hidden), expected,
                                    {/*absolute*/ 2.0e-2, /*relative*/ 3.0e-3});
    failures += d_destination.verify_guards("Flash-Next GDN batch-update destination");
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
        int failures = 0;
        // Both registered geometries: the complete block, the packed decode route, and the fused
        // pending fold (which pins the 16/32 record path against fold-then-record).
        for (const GdnGeometry* geo : {&kGeometry125B, &kGeometry35B}) {
            failures += run(*geo);
            failures += run_batch_update(*geo, false);
        }
        // The row-scaled FP8 route: the 35B geometry takes the fused one-launch input block, the
        // 125B keeps its unfused route. Both must reproduce the closed-form block value.
        failures += run_batch_update(kGeometry35B, true);
        failures += run_batch_update(kGeometry125B, true);
        // Pending entries in a different order from the verify rows; extents 2, 4, 0 and 1; a
        // verify row (slot 3) whose entry folds nothing and one (slot 4) with no entry.
        const PendingFoldCase mixed{.width          = 4,
                                    .previous_slots = {5, 0, 3, 1},
                                    .commits        = {2, 4, 0, 1},
                                    .sources        = {3, 0, 4, 5, 1},
                                    .valid          = {4, 3, 4, 2, 4}};
        const PendingFoldCase single{
            .width = 2, .previous_slots = {2}, .commits = {2}, .sources = {2}, .valid = {2}};
        for (const GdnGeometry* geo : {&kGeometry125B, &kGeometry35B}) {
            failures += run_pending_fold(mixed, *geo);
            failures += run_pending_fold(single, *geo);
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Flash-Next GDN\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Flash-Next GDN: " << error.what() << '\n';
        return 1;
    }
}
