#include "ninfer/ops/flash_next_qsa.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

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

constexpr int kHeadDim    = 256;
constexpr int kCachePages = 64;

// One fused-route instance under test: the Flash-Next 125B-A6B geometry and the
// Qwen4-35B-A3B sibling (hidden 2048, QSA 16/2, ratio 8). The head width, the indexer
// (4x128 query slots, 512 top groups, 4:1 compression) and the 2051-token budget are
// shared; only hidden and the head counts differ.
struct QsaTestGeometry {
    const char* name;
    int hidden;
    int query_heads;
    int kv_heads;

    int query_rows() const { return query_heads * kHeadDim; }

    int kv_rows() const { return kv_heads * kHeadDim; }

    int packed_rows() const { return 2 * query_rows(); }
};

constexpr QsaTestGeometry kQsa125B{"24x2-h2560", 2560, 24, 2};
constexpr QsaTestGeometry kQsa35B{"16x2-h2048", 2048, 16, 2};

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

// Every byte of the workspace becomes a BF16/FP32 NaN, so an output a route leaves unwritten
// reads as non-finite.
void poison_workspace(MemoryArena& workspace) {
    workspace.reset();
    cuda_check(cudaMemset(workspace.base(), 0xff, workspace.capacity()), "cudaMemset");
}

// The inactive final column's projected output is exactly zero on every route: its attention
// output is zero, never the workspace's previous contents.
int verify_inactive_column(const std::string& label, const GuardedDeviceBuffer& destination,
                           int column, int hidden) {
    const auto values =
        from_device_bf16(destination.data(), static_cast<std::size_t>(hidden) * (column + 1));
    for (int row = 0; row < hidden; ++row) {
        const double value = values[static_cast<std::size_t>(column) * hidden + row];
        if (value != 0.0) {
            std::cerr << label << ": inactive column row " << row << " is " << value
                      << ", expected 0\n";
            return 1;
        }
    }
    return 0;
}

int run(const QsaTestGeometry& geometry, int kPrefillTokens) {
    const int kHidden                                  = geometry.hidden;
    const int kQueryRows                               = geometry.query_rows();
    const int kKvRows                                  = geometry.kv_rows();
    const std::string geo                              = std::string("[") + geometry.name + "] ";
    constexpr std::size_t kFullContextPrefillWorkspace = 552288256ULL;
    // The geometry-neutral capacity is the maximum over the registered instances (the 125B
    // value); the tagged 35B requirement is strictly smaller. The windowed selection slab
    // keeps a full-context prefill workspace for the 35B geometry below 1 GiB even at the
    // 16,384-token chunk ceiling.
    const auto tagged125 = ops::flash_next_qsa_workspace_capacity_bytes(
        ops::FlashNextQsaGeometry::Flash2560_24x2, 8192, 262144);
    const auto tagged35 = ops::flash_next_qsa_workspace_capacity_bytes(
        ops::FlashNextQsaGeometry::Flash2048_16x2, 8192, 262144);
    const auto prefill35 = ops::flash_next_qsa_workspace_capacity_bytes(
        ops::FlashNextQsaGeometry::Flash2048_16x2, 16384, 262144);
    if (tagged125 != kFullContextPrefillWorkspace ||
        ops::flash_next_qsa_workspace_capacity_bytes(8192, 262144) != tagged125 ||
        !(tagged35 < tagged125) || prefill35 > (std::size_t{1} << 30)) {
        std::cerr << geo + "Flash-Next QSA full-context prefill workspace regressed\n";
        return 1;
    }
    std::vector<float> input(kHidden, 0.0F);
    input[0] = 0.5F;
    input[1] = 0.25F;
    round_to_bf16(input);
    DeviceBuffer d_input = to_device_bf16(input);

    const auto matrix = [](int rows, int columns) {
        return DeviceBuffer(ninfer::test::cuda_environment().context.device(),
                            static_cast<std::size_t>(rows) * columns * sizeof(std::uint16_t));
    };
    DeviceBuffer d_query_gate    = matrix(geometry.packed_rows(), kHidden);
    DeviceBuffer d_key           = matrix(kKvRows, kHidden);
    DeviceBuffer d_value         = matrix(kKvRows, kHidden);
    DeviceBuffer d_output_weight = matrix(kHidden, kQueryRows);
    DeviceBuffer d_index_query   = matrix(512, kHidden);
    DeviceBuffer d_index_key     = matrix(128, kHidden);
    d_query_gate.fill();
    d_key.fill();
    d_value.fill();
    d_output_weight.fill();
    d_index_query.fill();
    d_index_key.fill();
    store_bf16(d_query_gate, static_cast<std::size_t>(kHeadDim) * kHidden, 2.0F);
    store_bf16(d_value, 1, 2.0F);
    store_bf16(d_output_weight, 0, 1.0F);
    store_bf16(d_index_query, 0, 2.0F);
    store_bf16(d_index_key, 0, 2.0F);

    DeviceBuffer d_query_norm(ninfer::test::cuda_environment().context.device(),
                              kHeadDim * sizeof(std::uint16_t));
    DeviceBuffer d_key_norm(ninfer::test::cuda_environment().context.device(),
                            kHeadDim * sizeof(std::uint16_t));
    DeviceBuffer d_index_query_norm(ninfer::test::cuda_environment().context.device(),
                                    128 * sizeof(std::uint16_t));
    DeviceBuffer d_index_key_norm(ninfer::test::cuda_environment().context.device(),
                                  128 * sizeof(std::uint16_t));
    d_query_norm.fill();
    d_key_norm.fill();
    d_index_query_norm.fill();
    d_index_key_norm.fill();

    DeviceBuffer d_k_pages(ninfer::test::cuda_environment().context.device(),
                           static_cast<std::size_t>(kHeadDim) * 64 * geometry.kv_heads *
                               kCachePages * sizeof(std::uint16_t));
    DeviceBuffer d_v_pages(ninfer::test::cuda_environment().context.device(),
                           static_cast<std::size_t>(kHeadDim) * 64 * geometry.kv_heads *
                               kCachePages * sizeof(std::uint16_t));
    DeviceBuffer d_raw_pages(ninfer::test::cuda_environment().context.device(),
                             static_cast<std::size_t>(128) * 64 * kCachePages *
                                 sizeof(std::uint16_t));
    DeviceBuffer d_position_pages(ninfer::test::cuda_environment().context.device(),
                                  static_cast<std::size_t>(3) * 64 * kCachePages *
                                      sizeof(std::int32_t));
    std::vector<int> identity_table(kCachePages);
    for (int page = 0; page < kCachePages; ++page) { identity_table[page] = page; }
    DeviceBuffer d_table = to_device_i32(identity_table);
    d_k_pages.fill();
    d_v_pages.fill();
    d_raw_pages.fill();
    d_position_pages.fill();
    PagedKVBatchLayerView cache{
        .k_pages      = Tensor(d_k_pages.data(), ninfer::test::cuda_environment().context.device(),
                               DType::BF16, {kHeadDim, 64, geometry.kv_heads, kCachePages}),
        .v_pages      = Tensor(d_v_pages.data(), ninfer::test::cuda_environment().context.device(),
                               DType::BF16, {kHeadDim, 64, geometry.kv_heads, kCachePages}),
        .block_tables = Tensor(d_table.data(), ninfer::test::cuda_environment().context.device(),
                               DType::I32, {kCachePages, 1}),
        .head_dim     = kHeadDim,
        .num_kv_heads = geometry.kv_heads,
        .storage      = KvCacheStorage::BFloat16KeyValue,
        .auxiliary_pages =
            {
                Tensor(d_raw_pages.data(), ninfer::test::cuda_environment().context.device(),
                       DType::BF16, {128, 64, kCachePages, 1}),
                Tensor(d_position_pages.data(), ninfer::test::cuda_environment().context.device(),
                       DType::I32, {3, 64, kCachePages, 1}),
            },
    };

    DeviceBuffer d_cache_positions = to_device_i32(std::vector<int>{0});
    DeviceBuffer d_rope_positions  = to_device_i32(std::vector<int>{0, 0, 0});
    DeviceBuffer d_valid           = to_device_i32(std::vector<int>{1});
    DeviceBuffer d_rows            = to_device_i32(std::vector<int>{0});
    GuardedDeviceBuffer d_destination(kHidden * sizeof(std::uint16_t));
    Tensor input_tensor(d_input.data(), ninfer::test::cuda_environment().context.device(),
                        DType::BF16, {kHidden, 1});
    Tensor destination(d_destination.data(), ninfer::test::cuda_environment().context.device(),
                       DType::BF16, {kHidden, 1});
    ops::FlashNextQsaWeights weights{
        .query_gate = bf16_weight(d_query_gate, geometry.packed_rows(), kHidden),
        .key        = bf16_weight(d_key, kKvRows, kHidden),
        .value      = bf16_weight(d_value, kKvRows, kHidden),
        .output     = bf16_weight(d_output_weight, kHidden, kQueryRows),
        .query_norm = Tensor(d_query_norm.data(), ninfer::test::cuda_environment().context.device(),
                             DType::BF16, {kHeadDim}),
        .key_norm   = Tensor(d_key_norm.data(), ninfer::test::cuda_environment().context.device(),
                             DType::BF16, {kHeadDim}),
        .index_query = bf16_weight(d_index_query, 512, kHidden),
        .index_key   = bf16_weight(d_index_key, 128, kHidden),
        .index_query_norm =
            Tensor(d_index_query_norm.data(), ninfer::test::cuda_environment().context.device(),
                   DType::BF16, {128}),
        .index_key_norm =
            Tensor(d_index_key_norm.data(), ninfer::test::cuda_environment().context.device(),
                   DType::BF16, {128}),
    };
    MemoryArena workspace(ops::flash_next_qsa_workspace_capacity_bytes(1, 64 * kCachePages));
    ops::flash_next_qsa(
        input_tensor,
        Tensor(d_cache_positions.data(), ninfer::test::cuda_environment().context.device(),
               DType::I32, {1, 1}),
        Tensor(d_rope_positions.data(), ninfer::test::cuda_environment().context.device(),
               DType::I32, {1, 1, 3}),
        Tensor(d_valid.data(), ninfer::test::cuda_environment().context.device(), DType::I32, {1}),
        Tensor(d_rows.data(), ninfer::test::cuda_environment().context.device(), DType::I32, {1}),
        weights, cache, {.min_visible_keys = 1, .max_visible_keys = 1}, destination, workspace,
        nullptr);
    cuda_synchronize();

    std::vector<double> expected(kHidden, 0.0);
    expected[0]  = 0.5 / (1.0 + std::exp(-1.0));
    int failures = verify_pointwise(geo + "Flash-Next QSA one-token attention",
                                    from_device_bf16(d_destination.data(), kHidden), expected,
                                    {/*absolute*/ 4.0e-3, /*relative*/ 2.0e-2});
    failures += d_destination.verify_guards(geo + "Flash-Next QSA destination");
    std::uint16_t cached_value = 0;
    d_v_pages.copy_to_host(&cached_value, sizeof(cached_value));
    if (cached_value != 0x3f00U) {
        std::cerr << geo + "Flash-Next QSA did not commit its projected value to the cache\n";
        ++failures;
    }

    // Exercise the public FP8 cache profile through the same complete leaf. The one-token
    // attention result is independent of the represented K value and the projected V=0.5 is
    // exactly representable by the row-scaled E4M3 codec.
    DeviceBuffer d_fp8_k_pages(ninfer::test::cuda_environment().context.device(),
                               static_cast<std::size_t>(kHeadDim) * 64 * geometry.kv_heads *
                                   kCachePages);
    DeviceBuffer d_fp8_v_pages(ninfer::test::cuda_environment().context.device(),
                               static_cast<std::size_t>(kHeadDim) * 64 * geometry.kv_heads *
                                   kCachePages);
    DeviceBuffer d_fp8_k_scales(ninfer::test::cuda_environment().context.device(),
                                static_cast<std::size_t>(64) * geometry.kv_heads * kCachePages *
                                    sizeof(std::uint16_t));
    DeviceBuffer d_fp8_v_scales(ninfer::test::cuda_environment().context.device(),
                                static_cast<std::size_t>(64) * geometry.kv_heads * kCachePages *
                                    sizeof(std::uint16_t));
    d_fp8_k_pages.fill();
    d_fp8_v_pages.fill();
    d_fp8_k_scales.fill();
    d_fp8_v_scales.fill();
    PagedKVBatchLayerView fp8_cache{
        .k_pages = Tensor(d_fp8_k_pages.data(), ninfer::test::cuda_environment().context.device(),
                          DType::FP8_E4M3FN, {kHeadDim, 64, geometry.kv_heads, kCachePages}),
        .v_pages = Tensor(d_fp8_v_pages.data(), ninfer::test::cuda_environment().context.device(),
                          DType::FP8_E4M3FN, {kHeadDim, 64, geometry.kv_heads, kCachePages}),
        .k_scale_pages =
            Tensor(d_fp8_k_scales.data(), ninfer::test::cuda_environment().context.device(),
                   DType::FP16, {1, 64, geometry.kv_heads, kCachePages}),
        .v_scale_pages =
            Tensor(d_fp8_v_scales.data(), ninfer::test::cuda_environment().context.device(),
                   DType::FP16, {1, 64, geometry.kv_heads, kCachePages}),
        .block_tables = Tensor(d_table.data(), ninfer::test::cuda_environment().context.device(),
                               DType::I32, {kCachePages, 1}),
        .head_dim     = kHeadDim,
        .num_kv_heads = geometry.kv_heads,
        .storage      = KvCacheStorage::Fp8E4M3Row256,
        .auxiliary_pages =
            {
                Tensor(d_raw_pages.data(), ninfer::test::cuda_environment().context.device(),
                       DType::BF16, {128, 64, kCachePages, 1}),
                Tensor(d_position_pages.data(), ninfer::test::cuda_environment().context.device(),
                       DType::I32, {3, 64, kCachePages, 1}),
            },
    };
    d_destination.fill();
    workspace.reset();
    ops::flash_next_qsa(
        input_tensor,
        Tensor(d_cache_positions.data(), ninfer::test::cuda_environment().context.device(),
               DType::I32, {1, 1}),
        Tensor(d_rope_positions.data(), ninfer::test::cuda_environment().context.device(),
               DType::I32, {1, 1, 3}),
        Tensor(d_valid.data(), ninfer::test::cuda_environment().context.device(), DType::I32, {1}),
        Tensor(d_rows.data(), ninfer::test::cuda_environment().context.device(), DType::I32, {1}),
        weights, fp8_cache, {.min_visible_keys = 1, .max_visible_keys = 1}, destination, workspace,
        nullptr);
    cuda_synchronize();
    failures += verify_pointwise(geo + "Flash-Next QSA FP8 one-token attention",
                                 from_device_bf16(d_destination.data(), kHidden), expected,
                                 {/*absolute*/ 4.0e-3, /*relative*/ 2.0e-2});
    failures += d_destination.verify_guards(geo + "Flash-Next QSA FP8 destination");
    std::uint8_t cached_fp8_value  = 0;
    std::uint16_t cached_fp8_scale = 0;
    d_fp8_v_pages.copy_to_host(&cached_fp8_value, sizeof(cached_fp8_value));
    d_fp8_v_scales.copy_to_host(&cached_fp8_scale, sizeof(cached_fp8_scale));
    if (cached_fp8_value == 0 || cached_fp8_scale == 0) {
        std::cerr << geo + "Flash-Next QSA did not commit its projected value to the FP8 cache\n";
        ++failures;
    }

    // Complete the first index group and verify the persistent BF16 compression boundary.  The
    // first call already stored raw key [1,0,...] at position zero.
    for (int position = 1; position < 3; ++position) {
        store_bf16(d_raw_pages, static_cast<std::size_t>(128) * position, 1.0F);
    }
    DeviceBuffer d_group_end_position = to_device_i32(std::vector<int>{3});
    d_destination.fill();
    workspace.reset();
    ops::flash_next_qsa(
        input_tensor,
        Tensor(d_group_end_position.data(), ninfer::test::cuda_environment().context.device(),
               DType::I32, {1, 1}),
        Tensor(d_rope_positions.data(), ninfer::test::cuda_environment().context.device(),
               DType::I32, {1, 1, 3}),
        Tensor(d_valid.data(), ninfer::test::cuda_environment().context.device(), DType::I32, {1}),
        Tensor(d_rows.data(), ninfer::test::cuda_environment().context.device(), DType::I32, {1}),
        weights, cache, {.min_visible_keys = 4, .max_visible_keys = 4}, destination, workspace,
        nullptr);
    cuda_synchronize();
    std::uint16_t compressed_value = 0;
    d_raw_pages.copy_to_host(&compressed_value, sizeof(compressed_value),
                             static_cast<std::size_t>(128) * 3 * sizeof(std::uint16_t));
    const std::uint16_t expected_compressed =
        f32_to_bf16(1.0F / std::sqrt(1.0F / 128.0F + 1.0e-6F));
    if (compressed_value != expected_compressed) {
        std::cerr << geo + "Flash-Next QSA compressed-key boundary mismatch\n";
        ++failures;
    }

    // Force the selected-group route over 513 complete index groups.  Group 512 is the unique
    // positive-score group, so exact top-512 selection must retain it while dropping one of the
    // zero-score groups.  The attention query is zero, making the independent oracle a uniform
    // average over 512*4 selected positions plus the one-token causal tail.
    constexpr int kLongPosition = 2052;
    for (int position = 2048; position < 2052; ++position) {
        const int page        = position / 64;
        const int page_offset = position % 64;
        const std::size_t value_offset =
            static_cast<std::size_t>(kHeadDim) * (page_offset + 64 * (geometry.kv_heads * page));
        store_bf16(d_v_pages, value_offset, 1.0F);
    }
    const int compressed_position = 2051;
    store_bf16(d_raw_pages,
               static_cast<std::size_t>(128) *
                   (compressed_position % 64 + 64 * (compressed_position / 64)),
               1.0F);
    DeviceBuffer d_long_cache_positions = to_device_i32(std::vector<int>{kLongPosition});
    DeviceBuffer d_long_rope_positions  = to_device_i32(std::vector<int>{0, 0, 0});
    d_destination.fill();
    workspace.reset();
    ops::flash_next_qsa(
        input_tensor,
        Tensor(d_long_cache_positions.data(), ninfer::test::cuda_environment().context.device(),
               DType::I32, {1, 1}),
        Tensor(d_long_rope_positions.data(), ninfer::test::cuda_environment().context.device(),
               DType::I32, {1, 1, 3}),
        Tensor(d_valid.data(), ninfer::test::cuda_environment().context.device(), DType::I32, {1}),
        Tensor(d_rows.data(), ninfer::test::cuda_environment().context.device(), DType::I32, {1}),
        weights, cache,
        {.min_visible_keys = kLongPosition + 1, .max_visible_keys = kLongPosition + 1}, destination,
        workspace, nullptr);
    cuda_synchronize();
    std::fill(expected.begin(), expected.end(), 0.0);
    expected[0] = (4.0 + 0.5) / 2049.0 / (1.0 + std::exp(-1.0));
    failures += verify_pointwise(geo + "Flash-Next QSA selected-group attention",
                                 from_device_bf16(d_destination.data(), kHidden), expected,
                                 {/*absolute*/ 4.0e-4, /*relative*/ 4.0e-2});
    failures += d_destination.verify_guards(geo + "Flash-Next QSA selected destination");

    // Exercise the tensor-core prefill scorer over the same selected-group boundary. New cache
    // values are zero, while the uniquely positive old group retains four unit values. Main Q is
    // zero, so each result is the exact uniform average over 2048 selected tokens plus its open
    // causal tail.
    d_value.fill();
    d_index_key.fill();
    std::vector<float> prefill_input(static_cast<std::size_t>(kHidden) * kPrefillTokens, 0.0F);
    for (int token = 0; token < kPrefillTokens; ++token) {
        prefill_input[static_cast<std::size_t>(token) * kHidden]     = 0.5F;
        prefill_input[static_cast<std::size_t>(token) * kHidden + 1] = 0.25F;
    }
    round_to_bf16(prefill_input);
    DeviceBuffer d_prefill_input = to_device_bf16(prefill_input);
    std::vector<int> prefill_positions(kPrefillTokens);
    for (int token = 0; token < kPrefillTokens; ++token) {
        prefill_positions[token] = kLongPosition + token;
    }
    DeviceBuffer d_prefill_positions = to_device_i32(prefill_positions);
    DeviceBuffer d_prefill_rope      = to_device_i32(std::vector<int>(3 * kPrefillTokens, 0));
    DeviceBuffer d_prefill_valid     = to_device_i32(std::vector<int>{kPrefillTokens});
    GuardedDeviceBuffer d_prefill_destination(static_cast<std::size_t>(kHidden) * kPrefillTokens *
                                              sizeof(std::uint16_t));
    Tensor prefill_destination(d_prefill_destination.data(),
                               ninfer::test::cuda_environment().context.device(), DType::BF16,
                               {kHidden, kPrefillTokens});
    MemoryArena prefill_workspace(
        ops::flash_next_qsa_workspace_capacity_bytes(kPrefillTokens, 64 * kCachePages));
    ops::flash_next_qsa(
        Tensor(d_prefill_input.data(), ninfer::test::cuda_environment().context.device(),
               DType::BF16, {kHidden, kPrefillTokens}),
        Tensor(d_prefill_positions.data(), ninfer::test::cuda_environment().context.device(),
               DType::I32, {kPrefillTokens, 1}),
        Tensor(d_prefill_rope.data(), ninfer::test::cuda_environment().context.device(), DType::I32,
               {kPrefillTokens, 1, 3}),
        Tensor(d_prefill_valid.data(), ninfer::test::cuda_environment().context.device(),
               DType::I32, {1}),
        Tensor(d_rows.data(), ninfer::test::cuda_environment().context.device(), DType::I32, {1}),
        weights, cache,
        {.min_visible_keys = kLongPosition + 1, .max_visible_keys = kLongPosition + kPrefillTokens},
        prefill_destination, prefill_workspace, nullptr);
    cuda_synchronize();
    std::vector<double> prefill_expected(static_cast<std::size_t>(kHidden) * kPrefillTokens, 0.0);
    for (int token = 0; token < kPrefillTokens; ++token) {
        const int sequence_length = kLongPosition + token + 1;
        const int tail            = sequence_length % 4;
        prefill_expected[static_cast<std::size_t>(token) * kHidden] =
            4.0 / (2048.0 + tail) / (1.0 + std::exp(-1.0));
    }
    failures +=
        verify_pointwise(geo + "Flash-Next QSA tensor-core prefill selection",
                         from_device_bf16(d_prefill_destination.data(), prefill_expected.size()),
                         prefill_expected, {/*absolute*/ 4.0e-4, /*relative*/ 4.0e-2});
    failures += d_prefill_destination.verify_guards(geo + "Flash-Next QSA prefill destination");
    // Neighboring queries reuse overlapping, partly overlapping, and disjoint rows.
    // Keep nonuniform represented K/V and an independent FP64 softmax oracle. Holes
    // occupy complete tiles and the final valid entry sits after those holes.
    d_k_pages.fill();
    d_v_pages.fill();
    store_bf16(d_query_gate, static_cast<std::size_t>(255) * kHidden, 2.0F);
    store_bf16(d_query_norm, 255, 0.0F); // QSA RMSNorm uses (1 + weight).
    for (int position = 0; position < 256; ++position) {
        const auto base = static_cast<std::size_t>(kHeadDim) *
                          (position % 64 + 64 * geometry.kv_heads * (position / 64));
        store_bf16(d_k_pages, base + 255, 0.125F * (position % 7 - 3));
        store_bf16(d_v_pages, base, 0.125F * (position % 11 - 5));
    }
    // Different signed query/gate inputs catch a query tile reading another row's data.
    const auto query_input = [](int token) {
        return (token % 2 == 0 ? 1.0F : -1.0F) * (0.375F + 0.125F * (token % 3));
    };
    for (int token = 0; token < kPrefillTokens; ++token) {
        store_bf16(d_prefill_input, static_cast<std::size_t>(token) * kHidden, query_input(token));
    }
    const int active = kPrefillTokens - 1;
    d_prefill_valid.copy_from_host(&active, sizeof(active));
    for (int pattern = 0; pattern < 3; ++pattern) {
        std::vector<int> selected(2051 * kPrefillTokens, -1);
        std::vector<double> oracle(static_cast<std::size_t>(kHidden) * kPrefillTokens, 0.0);
        for (int token = 0; token < active; ++token) {
            double numerator = 0.0, denominator = 0.0;
            const int shift = token % 2 * (pattern == 1 ? 4 : pattern == 2 ? 1 : 0);
            for (int item = 0; item < 17; ++item) {
                const int position            = 4 * item + shift;
                const int slot                = item == 16 ? 2050 : item;
                selected[2051 * token + slot] = position;
                const double key              = 0.125 * (position % 7 - 3);
                const double value            = 0.125 * (position % 11 - 5);
                const double projected_query  = 2.0 * query_input(token);
                const double q =
                    projected_query / std::sqrt(projected_query * projected_query / 256.0 + 1.0e-6);
                const double probability = std::exp(q * key / 16.0);
                numerator += probability * value;
                denominator += probability;
            }
            oracle[static_cast<std::size_t>(token) * kHidden] =
                numerator / denominator / (1.0 + std::exp(-2.0 * query_input(token)));
        }
        DeviceBuffer d_selected = to_device_i32(selected);
        Tensor selected_tensor(d_selected.data(), ninfer::test::cuda_environment().context.device(),
                               DType::I32, {2051, kPrefillTokens});
        d_prefill_destination.fill();
        poison_workspace(prefill_workspace);
        ops::flash_next_qsa(
            Tensor(d_prefill_input.data(), ninfer::test::cuda_environment().context.device(),
                   DType::BF16, {kHidden, kPrefillTokens}),
            Tensor(d_prefill_positions.data(), ninfer::test::cuda_environment().context.device(),
                   DType::I32, {kPrefillTokens, 1}),
            Tensor(d_prefill_rope.data(), ninfer::test::cuda_environment().context.device(),
                   DType::I32, {kPrefillTokens, 1, 3}),
            Tensor(d_prefill_valid.data(), ninfer::test::cuda_environment().context.device(),
                   DType::I32, {1}),
            Tensor(d_rows.data(), ninfer::test::cuda_environment().context.device(), DType::I32,
                   {1}),
            weights, cache,
            {.min_visible_keys = kLongPosition + 1,
             .max_visible_keys = kLongPosition + kPrefillTokens},
            prefill_destination, prefill_workspace, nullptr, nullptr,
            {.reused_indices = &selected_tensor});
        cuda_synchronize();
        failures += verify_inactive_column(geo + "QSA neighboring selections",
                                           d_prefill_destination, active, kHidden);
        auto actual = from_device_bf16(d_prefill_destination.data(), oracle.size());
        actual.resize(static_cast<std::size_t>(active) * kHidden);
        oracle.resize(actual.size());
        failures += verify_pointwise(geo + "QSA neighboring selections", actual, oracle,
                                     {/*absolute*/ 4.0e-3, /*relative*/ 2.0e-2});
        failures += d_prefill_destination.verify_guards(geo + "QSA neighboring output");
        if (from_device<int>(d_selected, selected.size()) != selected) {
            std::cerr << "QSA modified reused selections\n";
            ++failures;
        }
    }

    // A wide call whose keys fit the selection budget attends densely. It must still publish the
    // complete causal selection for a later reuse call: every visible position, -1 elsewhere, and
    // -1 for the inactive final column.
    constexpr int kDensePosition = 100;
    std::vector<int> dense_positions(kPrefillTokens);
    for (int token = 0; token < kPrefillTokens; ++token) {
        dense_positions[token] = kDensePosition + token;
    }
    DeviceBuffer d_dense_positions = to_device_i32(dense_positions);
    DeviceBuffer d_dense_selected = to_device_i32(std::vector<int>(2051 * kPrefillTokens, 1 << 30));
    Tensor dense_selected(d_dense_selected.data(),
                          ninfer::test::cuda_environment().context.device(), DType::I32,
                          {2051, kPrefillTokens});
    poison_workspace(prefill_workspace);
    ops::flash_next_qsa(
        Tensor(d_prefill_input.data(), ninfer::test::cuda_environment().context.device(),
               DType::BF16, {kHidden, kPrefillTokens}),
        Tensor(d_dense_positions.data(), ninfer::test::cuda_environment().context.device(),
               DType::I32, {kPrefillTokens, 1}),
        Tensor(d_prefill_rope.data(), ninfer::test::cuda_environment().context.device(), DType::I32,
               {kPrefillTokens, 1, 3}),
        Tensor(d_prefill_valid.data(), ninfer::test::cuda_environment().context.device(),
               DType::I32, {1}),
        Tensor(d_rows.data(), ninfer::test::cuda_environment().context.device(), DType::I32, {1}),
        weights, cache,
        {.min_visible_keys = kDensePosition + 1,
         .max_visible_keys = kDensePosition + kPrefillTokens},
        prefill_destination, prefill_workspace, nullptr, nullptr,
        {.selected_indices = &dense_selected});
    cuda_synchronize();
    failures += verify_inactive_column(geo + "QSA dense wide route", d_prefill_destination, active,
                                       kHidden);
    std::vector<int> dense_expected(2051 * kPrefillTokens, -1);
    for (int token = 0; token < active; ++token) {
        for (int index = 0; index <= dense_positions[token]; ++index) {
            dense_expected[2051 * token + index] = index;
        }
    }
    if (from_device<int>(d_dense_selected, dense_expected.size()) != dense_expected) {
        std::cerr << "QSA dense route published an incomplete selection\n";
        ++failures;
    }

    // Eight decode rows whose keys fit the budget take the split kernel over each row's own
    // sequence, with no index scoring. FP64 oracle over the represented cache: the patterned
    // K/V above for positions below 256, zero for positions the calls in this test overwrote
    // (their projected K/V are zero) and for every position from 256 on.
    constexpr int kSplitTokens   = 8;
    constexpr int kSplitPosition = 200;
    std::vector<int> split_positions(kSplitTokens);
    for (int token = 0; token < kSplitTokens; ++token) {
        split_positions[token] = kSplitPosition + token;
    }
    DeviceBuffer d_split_positions = to_device_i32(split_positions);
    DeviceBuffer d_split_rope      = to_device_i32(std::vector<int>(3 * kSplitTokens, 0));
    DeviceBuffer d_split_valid     = to_device_i32(std::vector<int>{kSplitTokens});
    DeviceBuffer d_split_selected  = to_device_i32(std::vector<int>(2051 * kSplitTokens, 1 << 30));
    Tensor split_selected(d_split_selected.data(),
                          ninfer::test::cuda_environment().context.device(), DType::I32,
                          {2051, kSplitTokens});
    GuardedDeviceBuffer d_split_destination(static_cast<std::size_t>(kHidden) * kSplitTokens *
                                            sizeof(std::uint16_t));
    Tensor split_destination(d_split_destination.data(),
                             ninfer::test::cuda_environment().context.device(), DType::BF16,
                             {kHidden, kSplitTokens});
    prefill_workspace.reset();
    ops::flash_next_qsa(
        Tensor(d_prefill_input.data(), ninfer::test::cuda_environment().context.device(),
               DType::BF16, {kHidden, kSplitTokens}),
        Tensor(d_split_positions.data(), ninfer::test::cuda_environment().context.device(),
               DType::I32, {kSplitTokens, 1}),
        Tensor(d_split_rope.data(), ninfer::test::cuda_environment().context.device(), DType::I32,
               {kSplitTokens, 1, 3}),
        Tensor(d_split_valid.data(), ninfer::test::cuda_environment().context.device(), DType::I32,
               {1}),
        Tensor(d_rows.data(), ninfer::test::cuda_environment().context.device(), DType::I32, {1}),
        weights, cache,
        {.min_visible_keys = kSplitPosition + 1, .max_visible_keys = kSplitPosition + kSplitTokens},
        split_destination, prefill_workspace, nullptr, nullptr,
        {.selected_indices = &split_selected});
    cuda_synchronize();
    const auto overwritten = [&](int position) {
        return (position >= kDensePosition && position < kDensePosition + kPrefillTokens) ||
               (position >= kSplitPosition && position < kSplitPosition + kSplitTokens) ||
               position >= 256;
    };
    std::vector<double> split_oracle(static_cast<std::size_t>(kHidden) * kSplitTokens, 0.0);
    std::vector<int> split_expected(2051 * kSplitTokens, -1);
    for (int token = 0; token < kSplitTokens; ++token) {
        const double projected_query = 2.0 * query_input(token);
        const double q =
            projected_query / std::sqrt(projected_query * projected_query / 256.0 + 1.0e-6);
        double numerator = 0.0, denominator = 0.0;
        for (int position = 0; position <= split_positions[token]; ++position) {
            const double key         = overwritten(position) ? 0.0 : 0.125 * (position % 7 - 3);
            const double value       = overwritten(position) ? 0.0 : 0.125 * (position % 11 - 5);
            const double probability = std::exp(q * key / 16.0);
            numerator += probability * value;
            denominator += probability;
            split_expected[2051 * token + position] = position;
        }
        split_oracle[static_cast<std::size_t>(token) * kHidden] =
            numerator / denominator / (1.0 + std::exp(-2.0 * query_input(token)));
    }
    failures += verify_pointwise(geo + "QSA dense split decode",
                                 from_device_bf16(d_split_destination.data(), split_oracle.size()),
                                 split_oracle, {/*absolute*/ 4.0e-3, /*relative*/ 2.0e-2});
    failures += d_split_destination.verify_guards(geo + "QSA dense split decode output");
    if (from_device<int>(d_split_selected, split_expected.size()) != split_expected) {
        std::cerr << "QSA dense split decode published an incomplete selection\n";
        ++failures;
    }
    return failures;
}

// Packed query/gate projection: rows alternate one 256-wide query head and its gate head. The FP64
// reference evaluates the represented weight rows; T=1 takes the fused decode routes and T=3 the
// linear projection plus split.
int run_query_gate(const QsaTestGeometry& geometry, bool fp8, int tokens) {
    const int kHidden       = geometry.hidden;
    const int kQueryRows    = geometry.query_rows();
    const int kPackedRows   = geometry.packed_rows();
    const std::string label = std::string("[") + geometry.name + "] Flash-Next query/gate " +
                              (fp8 ? "FP8" : "BF16") + " T=" + std::to_string(tokens);
    const auto fp8_weight   = quantized_weight::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16,
                                                                      kPackedRows, kHidden, 941U);
    std::vector<float> weight(static_cast<std::size_t>(kPackedRows) * kHidden);
    if (fp8) {
        std::vector<std::int32_t> rows(kPackedRows);
        for (int row = 0; row < kPackedRows; ++row) { rows[row] = row; }
        weight = quantized_weight::materialize_rows_fp32(fp8_weight, rows);
    } else {
        fill_uniform(weight, 942U, -0.25F, 0.25F);
        round_to_bf16(weight);
    }
    std::vector<float> input(static_cast<std::size_t>(kHidden) * tokens);
    fill_uniform(input, 943U, -1.0F, 1.0F);
    round_to_bf16(input);

    std::vector<double> query_reference(static_cast<std::size_t>(kQueryRows) * tokens);
    std::vector<double> gate_reference(query_reference.size());
    for (int token = 0; token < tokens; ++token) {
        for (int row = 0; row < kPackedRows; ++row) {
            double value = 0.0;
            for (int k = 0; k < kHidden; ++k) {
                value += double(weight[static_cast<std::size_t>(row) * kHidden + k]) *
                         input[static_cast<std::size_t>(token) * kHidden + k];
            }
            const int head        = row / (2 * kHeadDim);
            const int within_head = row - head * 2 * kHeadDim;
            auto& target          = within_head < kHeadDim ? query_reference : gate_reference;
            target[static_cast<std::size_t>(token) * kQueryRows + head * kHeadDim +
                   within_head % kHeadDim] = value;
        }
    }

    std::vector<std::uint16_t> weight_bits(weight.size());
    for (std::size_t i = 0; i < weight.size(); ++i) { weight_bits[i] = f32_to_bf16(weight[i]); }
    DeviceBuffer d_weight = fp8 ? to_device(fp8_weight.payload) : to_device(weight_bits);
    const Weight packed   = fp8 ? fp8_weight.device_weight(d_weight.span())
                                : bf16_weight(d_weight, kPackedRows, kHidden);
    DeviceBuffer d_input  = to_device_bf16(input);
    GuardedDeviceBuffer d_query(query_reference.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer d_gate(gate_reference.size() * sizeof(std::uint16_t));
    Tensor input_tensor(d_input.data(), ninfer::test::cuda_environment().context.device(),
                        DType::BF16, {kHidden, tokens});
    Tensor query_tensor(d_query.data(), ninfer::test::cuda_environment().context.device(),
                        DType::BF16, {kQueryRows, tokens});
    Tensor gate_tensor(d_gate.data(), ninfer::test::cuda_environment().context.device(),
                       DType::BF16, {kQueryRows, tokens});
    MemoryArena workspace(ops::flash_next_query_gate_workspace_capacity_bytes(tokens));
    ops::flash_next_project_query_gate(input_tensor, packed, query_tensor, gate_tensor, workspace,
                                       nullptr);
    cuda_synchronize();

    int failures = 0;
    failures +=
        verify_pointwise(label + " query", from_device_bf16(d_query.data(), query_reference.size()),
                         query_reference, {/*absolute*/ 2.0e-2, /*relative*/ 1.0e-2});
    failures +=
        verify_pointwise(label + " gate", from_device_bf16(d_gate.data(), gate_reference.size()),
                         gate_reference, {/*absolute*/ 2.0e-2, /*relative*/ 1.0e-2});
    failures += d_query.verify_guards((label + " query").c_str());
    failures += d_gate.verify_guards((label + " gate").c_str());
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
        int failures = run(kQsa125B, 17) + run(kQsa125B, 18) + run(kQsa35B, 17) + run(kQsa35B, 18) +
                       run(kQsa35B, 257);
        // Both geometries run the FP8 packed query/gate: the 125B instantiation
        // <12288,2560,6144> and the Qwen4-35B-A3B <8192,2048,4096>. T=1 takes the fused decode
        // launcher; T=3 takes the ops::linear fallback, which is the registered 8192x2048 shape.
        for (const bool fp8 : {false, true}) {
            for (const int tokens : {1, 3}) { failures += run_query_gate(kQsa125B, fp8, tokens); }
        }
        for (const bool fp8 : {false, true}) {
            for (const int tokens : {1, 3}) { failures += run_query_gate(kQsa35B, fp8, tokens); }
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Flash-Next QSA\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Flash-Next QSA: " << error.what() << '\n';
        return 1;
    }
}
