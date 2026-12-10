#include "models/qwen4_35b_a3b/impl/model.h"

#include "artifact/reader.h"
#include "artifact/views.h"
#include "core/device.h"
#include "models/qwen4_35b_a3b/impl/config.h"
#include "ninfer/ops/weight_input.h"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::models::qwen4_35b_a3b {
namespace {

Tensor tensor(const artifact::MaterializedArtifact& artifact,
              const artifact::ParameterReference& handle, std::initializer_list<std::int32_t> shape,
              QType format = QType::BF16) {
    return weight_tensor(artifact::bind_view(handle, artifact), shape);
}

Weight weight(const artifact::MaterializedArtifact& artifact,
              const artifact::ParameterReference& reference, QType, int, int) {
    return native_weight(artifact::bind_view(reference, artifact));
}

const std::byte* data(const artifact::MaterializedArtifact& artifact,
                      const artifact::ParameterReference& reference) {
    const auto view = artifact::bind_view(reference, artifact);
    if (!is_complete_weight(view)) {
        throw std::logic_error("expert bank requires complete storage");
    }
    return view.parts.front().parent->data;
}

Weight bf16(const artifact::MaterializedArtifact& artifact,
            const artifact::ParameterReference& handle, int rows, int columns) {
    return native_weight(artifact::bind_view(handle, artifact));
}

Weight row_view(const Weight& parent, int begin, int rows) {
    if (rows <= 0 || begin < 0 || begin + rows > parent.n) {
        throw std::logic_error("invalid Qwen4-35B row view");
    }
    if (parent.qtype == QType::BF16 && parent.layout == QuantLayout::Contiguous) {
        Weight out = parent;
        out.qdata  = static_cast<const std::byte*>(parent.qdata) +
                     static_cast<std::size_t>(begin) * parent.k * sizeof(std::uint16_t);
        out.n = out.shape[0] = out.padded_shape[0] = rows;
        return out;
    }
    if (parent.qtype == QType::MXFP8 && parent.layout == QuantLayout::DenseBlockScaleK32Mxfp8) {
        Weight out      = parent;
        out.qdata       = static_cast<const std::byte*>(parent.qdata) +
                          static_cast<std::size_t>(begin) * parent.k;
        out.scales      = static_cast<const std::uint8_t*>(parent.scales) +
                          static_cast<std::size_t>(begin) * (parent.k / 32);
        out.scale_ne[1] = rows;
        out.scale_nb[2] = out.scale_nb[1] * rows;
        out.scale_nb[3] = out.scale_nb[2];
        out.n = out.shape[0] = out.padded_shape[0] = rows;
        return out;
    }
    if (parent.qtype == QType::FP8_E4M3FN_ROW_BF16 && parent.layout == QuantLayout::RowScale) {
        // A row-scaled FP8 plane is one E4M3FN code row of k bytes plus one BF16 row
        // multiplier (weight_view.cpp RowScale geometry: scale_row_bytes 2, scale_nb[0] 2).
        // Slicing whole rows offsets both planes by the same row count; each slice stays
        // contiguous, k is unchanged, and the code offset remains a multiple of k (2048), so
        // the FP8 operand alignment validation passes for every begin the split uses.
        Weight out      = parent;
        out.qdata       = static_cast<const std::byte*>(parent.qdata) +
                          static_cast<std::size_t>(begin) * parent.k;
        out.scales      = static_cast<const std::byte*>(parent.scales) +
                          static_cast<std::size_t>(begin) * 2;
        out.scale_ne[0] = rows;
        out.scale_nb[1] = out.scale_nb[2] = out.scale_nb[3] = static_cast<std::int64_t>(rows) * 2;
        out.n = out.shape[0] = out.padded_shape[0] = rows;
        return out;
    }
    throw std::logic_error("invalid Qwen4-35B row view");
}

ops::HyperConnectionWeights hc(const HyperConnectionPlan& plan,
                               const artifact::MaterializedArtifact& artifact) {
    return {
        .norm      = tensor(artifact, plan.norm, {8192}),
        .down      = bf16(artifact, plan.down, 256, 8192),
        .up        = bf16(artifact, plan.up, 8192, 256),
        .injection = bf16(artifact, plan.block_inject, 4, 8192),
    };
}

FinalHyperConnectionWeights final_hc(const FinalHyperConnectionPlan& plan,
                                     const artifact::MaterializedArtifact& artifact) {
    return {
        .norm = tensor(artifact, plan.norm, {8192}),
        .down = bf16(artifact, plan.down, 256, 8192),
        .up   = bf16(artifact, plan.up, 8192, 256),
    };
}

ops::FlashNextQsaWeights attention(const FullAttentionPlan& plan,
                                   const artifact::MaterializedArtifact& artifact) {
    const Weight query_gate = bf16(artifact, plan.query_gate, 8192, 2048);
    const Weight index      = bf16(artifact, plan.index_query_key, 640, 2048);
    return {
        .query_gate       = query_gate,
        .key              = bf16(artifact, plan.key, 512, 2048),
        .value            = bf16(artifact, plan.value, 512, 2048),
        .output           = bf16(artifact, plan.output, 2048, 4096),
        .query_norm       = tensor(artifact, plan.query_norm, {256}),
        .key_norm         = tensor(artifact, plan.key_norm, {256}),
        .index_query      = row_view(index, 0, 512),
        .index_key        = row_view(index, 512, 128),
        .index_query_norm = tensor(artifact, plan.index_query_norm, {128}),
        .index_key_norm   = tensor(artifact, plan.index_key_norm, {128}),
    };
}

GdnWeights gdn(const GdnPlan& plan, const artifact::MaterializedArtifact& artifact) {
    return {
        .a_log           = tensor(artifact, plan.a_log, {32}, QType::FP32),
        .dt_bias         = tensor(artifact, plan.dt_bias, {32}, QType::FP32),
        .convolution     = tensor(artifact, plan.convolution, {8192, 4}),
        .a_projection    = bf16(artifact, plan.a_projection, 32, 2048),
        .b_projection    = bf16(artifact, plan.b_projection, 32, 2048),
        .query_key_value = bf16(artifact, plan.query_key_value, 8192, 2048),
        .output_gate     = bf16(artifact, plan.output_gate, 4096, 2048),
        .norm            = tensor(artifact, plan.norm, {128}),
        .output          = bf16(artifact, plan.output, 2048, 4096),
    };
}

// The load-time BF16 -> Q8_G32_FP16 row-split quantization of the artifact's BF16 shared
// expert. Group 32, one binary16 scale per group from the group's max magnitude with the
// converter's canonical binary64 -> binary32 -> binary16 rounding (underflow clamps to the
// smallest binary16 subnormal), and round-to-nearest-even codes of value * (1 / scale)
// clamped to the signed byte range. `codes`/`scales` are the two row-split planes.
struct QuantizedBank {
    std::vector<std::uint8_t> codes;
    std::vector<std::uint16_t> scales;
};

QuantizedBank quantize_q8_rows(std::span<const std::uint16_t> source, std::size_t rows,
                               std::size_t columns) {
    const std::size_t groups_per_row = columns / 32;
    QuantizedBank out;
    out.codes.assign(rows * columns, 0);
    out.scales.assign(rows * groups_per_row, 0);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t group = 0; group < groups_per_row; ++group) {
            const std::size_t begin = row * columns + group * 32;
            float max_abs = 0;
            for (std::size_t i = 0; i < 32; ++i) {
                const auto bits = std::uint32_t(source[begin + i]) << 16;
                const float value = std::bit_cast<float>(bits);
                max_abs = std::max(max_abs, std::abs(value));
            }
            const auto raw_scale = static_cast<float>(static_cast<double>(max_abs) / 127.0);
            const auto scale = static_cast<_Float16>(raw_scale);
            float reciprocal = 0;
            if (max_abs > 0) {
                const auto stored = static_cast<float>(scale);
                if (!(stored > 0) || !std::isfinite(stored)) {
                    throw std::runtime_error("shared-expert quantization scale is not positive");
                }
                reciprocal = static_cast<float>(1.0 / static_cast<double>(stored));
            }
            const auto scale_bits = std::bit_cast<std::uint16_t>(scale);
            if (scale_bits == 0 && max_abs > 0) { throw std::runtime_error("quantization underflow"); }
            out.scales[row * groups_per_row + group] = scale_bits;
            for (std::size_t i = 0; i < 32; ++i) {
                const auto bits  = std::uint32_t(source[begin + i]) << 16;
                const float value = std::bit_cast<float>(bits);
                const auto code =
                    std::lrint(static_cast<double>(value) * reciprocal);
                out.codes[begin + i] =
                    static_cast<std::uint8_t>(std::clamp<std::int32_t>(code, -128, 127));
            }
        }
    }
    return out;
}

// The device planes of one Q8 row-split bank over a load-owned buffer: the code plane first,
// then the binary16 scale plane; both 16-byte aligned as the op's address checks require.
Weight quantized_bank_weight(std::vector<DeviceBuffer>& storage, const Device& device,
                             const QuantizedBank& bank, std::size_t rows, std::size_t columns) {
    const std::size_t scale_offset = (rows * columns + 0xF) & ~std::size_t{0xF};
    auto& buffer = storage.emplace_back();
    buffer = DeviceBuffer(device, scale_offset + bank.scales.size() * 2);
    buffer.copy_from_host(bank.codes.data(), bank.codes.size(), 0);
    buffer.copy_from_host(bank.scales.data(), bank.scales.size() * 2, scale_offset);
    Weight out;
    out.device        = device;
    out.payload       = buffer.data();
    out.payload_bytes = buffer.size();
    out.qtype         = QType::Q8_G32_FP16;
    out.layout        = QuantLayout::RowSplit;
    out.ndim          = 2;
    out.n = out.shape[0] = out.padded_shape[0] = static_cast<std::int32_t>(rows);
    out.k = out.shape[1] = out.padded_shape[1] = static_cast<std::int32_t>(columns);
    out.qdata   = buffer.data();
    out.scales  = static_cast<const std::uint8_t*>(buffer.data()) + scale_offset;
    out.group_size = 32;
    out.group      = 32;
    out.scale_dtype = DType::FP16;
    const auto groups_per_row = columns / 32;
    out.scale_ne[0] = static_cast<std::int32_t>(groups_per_row);
    out.scale_ne[1] = static_cast<std::int32_t>(rows);
    out.scale_nb[0] = 2;
    out.scale_nb[1] = static_cast<std::int64_t>(groups_per_row) * 2;
    out.scale_nb[2] = out.scale_nb[3] = out.scale_nb[1] * static_cast<std::int64_t>(rows);
    return out;
}

// The host words of one bound BF16 matrix, read back through a device staging buffer.
std::vector<std::uint16_t> host_rows(const artifact::MaterializedArtifact& artifact,
                                     const artifact::ParameterReference& handle,
                                     std::size_t rows, std::size_t columns) {
    const auto view = artifact::bind_view(handle, artifact);
    const auto& parent = *view.parts.front().parent;
    const auto bytes = rows * columns * 2;
    DeviceBuffer staging(parent.device, bytes);
    const Weight weight = native_weight(view);
    CUDA_CHECK(cudaMemcpy(staging.data(), weight.qdata, bytes, cudaMemcpyDeviceToHost));
    std::vector<std::uint16_t> out(rows * columns);
    staging.copy_to_host(out.data(), bytes);
    return out;
}

// One Q8_G32_FP16 RowSplit Weight over an existing device bank: codes at the parent base,
// one binary16 scale per 32-element group in row-major [groups_per_row, rows] order.
Weight row_split_weight(const Device& device, const void* codes, std::size_t payload_bytes,
                        const void* scales, std::size_t rows, std::size_t columns) {
    Weight out;
    out.device        = device;
    out.payload       = const_cast<void*>(codes);
    out.payload_bytes = payload_bytes;
    out.qtype         = QType::Q8_G32_FP16;
    out.layout        = QuantLayout::RowSplit;
    out.ndim          = 2;
    out.n = out.shape[0] = out.padded_shape[0] = static_cast<std::int32_t>(rows);
    out.k = out.shape[1] = out.padded_shape[1] = static_cast<std::int32_t>(columns);
    out.qdata      = const_cast<void*>(codes);
    out.scales     = static_cast<const std::uint8_t*>(scales);
    out.group_size = 32;
    out.group      = 32;
    out.scale_dtype = DType::FP16;
    const auto groups_per_row = columns / 32;
    out.scale_ne[0] = static_cast<std::int32_t>(groups_per_row);
    out.scale_ne[1] = static_cast<std::int32_t>(rows);
    out.scale_nb[0] = 2;
    out.scale_nb[1] = static_cast<std::int64_t>(groups_per_row) * 2;
    out.scale_nb[2] = out.scale_nb[3] = out.scale_nb[1] * static_cast<std::int64_t>(rows);
    return out;
}

// The native sparse_moe route: the artifact's fused Q8 banks bind whole; the router and the
// shared-expert score row compose into one [257,2048] BF16 device matrix; the BF16 shared
// expert quantizes to the op's Q8 shared banks at load.
MoeWeights moe(const MoePlan& plan, const artifact::MaterializedArtifact& artifact,
               std::vector<DeviceBuffer>& storage) {
    const Device device =
        artifact::bind_view(plan.router, artifact).parts.front().parent->device;
    constexpr std::size_t kHidden = 2048;
    constexpr std::size_t kIntermediate = 512;
    constexpr std::size_t kExpertRows = 2 * kIntermediate; // gate_up rows per expert
    constexpr std::size_t kExperts = 256;
    const std::uint32_t* expert_residency = nullptr;
    std::uint32_t* expert_activations     = nullptr;
    std::uint32_t tiered_hot_experts      = 0;

    // Router rows [0, 256) then the shared-expert score row: one [257, 2048] device matrix.
    auto& router_buffer = storage.emplace_back();
    router_buffer = DeviceBuffer(device, 257 * kHidden * 2);
    const Weight router = native_weight(artifact::bind_view(plan.router, artifact));
    const Weight score = native_weight(artifact::bind_view(plan.shared_score, artifact));
    CUDA_CHECK(cudaMemcpyAsync(router_buffer.data(), router.qdata,
                               256 * kHidden * 2, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(router_buffer.data()) + 256 * kHidden * 2,
                               score.qdata, kHidden * 2, cudaMemcpyDeviceToDevice));
    Weight router_shared_gate;
    router_shared_gate.device = device;
    router_shared_gate.payload = router_buffer.data();
    router_shared_gate.payload_bytes = router_buffer.size();
    router_shared_gate.qtype = QType::BF16;
    router_shared_gate.layout = QuantLayout::Contiguous;
    router_shared_gate.ndim = 2;
    router_shared_gate.n = router_shared_gate.shape[0] =
        router_shared_gate.padded_shape[0] = 257;
    router_shared_gate.k = router_shared_gate.shape[1] =
        router_shared_gate.padded_shape[1] = static_cast<std::int32_t>(kHidden);
    router_shared_gate.qdata = router_buffer.data();

    const auto gate = host_rows(artifact, plan.shared_gate, kIntermediate, kHidden);
    const auto up = host_rows(artifact, plan.shared_up, kIntermediate, kHidden);
    std::vector<std::uint16_t> gate_up(gate);
    gate_up.insert(gate_up.end(), up.begin(), up.end());
    const auto quantized_gate_up = quantize_q8_rows(gate_up, 2 * kIntermediate, kHidden);
    const Weight shared_gate_up =
        quantized_bank_weight(storage, device, quantized_gate_up, 2 * kIntermediate, kHidden);

    const auto down = host_rows(artifact, plan.shared_down, kHidden, kIntermediate);
    const auto quantized_down = quantize_q8_rows(down, kHidden, kIntermediate);
    const Weight shared_down =
        quantized_bank_weight(storage, device, quantized_down, kHidden, kIntermediate);

    // Routed banks: an untiered artifact binds the whole object; a tiered one (SP-4) remaps
    // the binding to the compacted hot mini-bank and pins a warm twin on the host, so the
    // view no longer spans the declared shape. Compose from the materializer's tier parents.
    const auto routed = [&](const artifact::ParameterReference& handle, std::size_t rows_per_expert,
                            std::size_t columns) {
        const auto object = handle.binding.parts.front().object;
        const auto* state = artifact.tier_state(object);
        if (state == nullptr) {
            return std::pair{native_weight(artifact::bind_view(handle, artifact)), Weight{}};
        }
        const auto& hot   = artifact.device_parent(object);
        const auto& warm  = artifact.host_parent(object);
        // The warm mini-bank is the compacted warm count; the device one also carries the
        // tier cache slots, so the hot count derives from the experts minus the warm.
        const auto warm_experts =
            warm.geometry.shape.front() / static_cast<std::uint64_t>(rows_per_expert);
        const auto hot_experts = kExperts - warm_experts;
        const auto* state_base = static_cast<const std::uint32_t*>(state->data());
        expert_residency       = state_base;
        // The counters are the state buffer's second half; the kernels atomically arm them.
        expert_activations = const_cast<std::uint32_t*>(state_base) + kExperts;
        tiered_hot_experts = static_cast<std::uint32_t>(hot_experts);
        return std::pair{
            row_split_weight(hot.device, hot.data, hot.geometry.bytes,
                             static_cast<const std::byte*>(hot.data) + hot.geometry.scale_offset,
                             hot_experts * rows_per_expert, columns),
            row_split_weight(warm.device, warm.data, warm.geometry.bytes,
                             static_cast<const std::byte*>(warm.data) + warm.geometry.scale_offset,
                             warm_experts * rows_per_expert, columns)};
    };
    const auto gate_up_banks = routed(plan.routed_gate_up, kExpertRows, kHidden);
    const auto down_banks    = routed(plan.routed_down, kHidden, kIntermediate);

    return ops::SparseMoeWeights{
        .router_shared_gate = router_shared_gate,
        .routed_gate_up     = gate_up_banks.first,
        .routed_down        = down_banks.first,
        .shared_gate_up     = shared_gate_up,
        .shared_down        = shared_down,
        .warm_routed_gate_up = gate_up_banks.second,
        .warm_routed_down    = down_banks.second,
        .tiered_hot_experts  = tiered_hot_experts,
        .expert_activations  = expert_activations,
        .expert_residency    = expert_residency,
    };
}

ops::FlashNextPleWeights ple(const PlePlan& plan, const artifact::MaterializedArtifact& artifact,
                             std::optional<DeviceBuffer>& nvfp4_scale) {
    // Decode-in-gather (E2d): the host gather decodes the NVFP4 group-16 rows to FP8 with the
    // table's scale_2 folded into the staged values, so the consumer's embedding scale is one.
    Tensor embedding_scale;
    if (plan.nvfp4_table) {
        if (!nvfp4_scale) {
            const Device device =
                artifact::bind_view(plan.key_projection, artifact).parts.front().parent->device;
            nvfp4_scale.emplace(device, sizeof(std::uint16_t));
            const std::uint16_t one = 0x3f80; // BF16 1.0
            nvfp4_scale->copy_from_host(&one, sizeof one);
        }
        embedding_scale = Tensor(nvfp4_scale->data(), nvfp4_scale->device(), DType::BF16, {1});
    }
    // The NF4 disk route stages final BF16 words: the weights carry a null embedding scale
    // (the leaf's BF16 branch contract), so the unbound plan reference stays untouched.
    return {
        .key_projection   = bf16(artifact, plan.key_projection, 8192, 2048),
        .value_projection = bf16(artifact, plan.value_projection, 2048, 2048),
        .key_norm         = tensor(artifact, plan.key_norm, {8192}),
        .query_norm       = tensor(artifact, plan.query_norm, {8192}),
        .convolution_norm = tensor(artifact, plan.convolution_norm, {8192}),
        .convolution      = tensor(artifact, plan.convolution, {8192, 4}),
        .embedding_scale  = embedding_scale,
    };
}

qwen3_8_flash_next::VisionWeights vision(const VisionPlan& plan,
                                         const artifact::MaterializedArtifact& artifact) {

    qwen3_8_flash_next::VisionWeights out;
    auto& common           = out.common;
    common.patch_embedding = weight(artifact, plan.patch_embedding, QType::Q6_G64_FP16, 1152, 1536);
    common.patch_embedding_bias = tensor(artifact, plan.patch_embedding_bias, {1152});
    common.position_embedding   = tensor(artifact, plan.position_embedding, {1152, 2304});
    for (std::size_t layer = 0; layer < common.layers.size(); ++layer) {
        const auto& source  = plan.layers[layer];
        auto& target        = common.layers[layer];
        target.qkv          = weight(artifact, source.qkv, QType::Q4_G64_FP16, 3456, 1152);
        target.qkv_bias     = tensor(artifact, source.qkv_bias, {3456});
        target.output       = weight(artifact, source.output, QType::Q5_G64_FP16, 1152, 1152);
        target.output_bias  = tensor(artifact, source.output_bias, {1152});
        target.fc1          = weight(artifact, source.fc1, QType::Q4_G64_FP16, 4304, 1152);
        target.fc1_bias     = tensor(artifact, source.fc1_bias, {4304});
        target.fc2          = weight(artifact, source.fc2, QType::Q5_G64_FP16, 1152, 4304);
        target.fc2_bias     = tensor(artifact, source.fc2_bias, {1152});
        target.norm1_weight = tensor(artifact, source.norm1_weight, {1152});
        target.norm1_bias   = tensor(artifact, source.norm1_bias, {1152});
        target.norm2_weight = tensor(artifact, source.norm2_weight, {1152});
        target.norm2_bias   = tensor(artifact, source.norm2_bias, {1152});
    }
    common.merger_fc1         = weight(artifact, plan.merger_fc1, QType::Q8_G32_FP16, 4608, 4608);
    common.merger_fc1_bias    = tensor(artifact, plan.merger_fc1_bias, {4608});
    common.merger_norm_weight = tensor(artifact, plan.merger_norm_weight, {1152});
    common.merger_norm_bias   = tensor(artifact, plan.merger_norm_bias, {1152});
    out.merger_fc2            = weight(artifact, plan.merger_fc2, QType::Q8_G32_FP16, 2048, 4608);
    out.merger_fc2_bias       = tensor(artifact, plan.merger_fc2_bias, {2048});
    return out;
}

qwen3_8_flash_next::FrontendResources
take_frontend(artifact::MaterializedArtifact& artifact,
              const std::array<artifact::ObjectHandle, 6>& plan) {
    auto take = [&](std::size_t index) {
        if (plan[index].index == std::numeric_limits<std::size_t>::max()) { return std::string{}; }
        const auto bytes = artifact.host_bytes(plan[index]);
        return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    return {.tokenizer_json                 = take(0),
            .tokenizer_config_json          = take(1),
            .chat_template_jinja            = take(2),
            .generation_config_json         = take(3),
            .preprocessor_config_json       = take(4),
            .video_preprocessor_config_json = take(5)};
}

} // namespace

LoadedModelData::LoadedModelData(BindingPlan plan, artifact::MaterializedArtifact materialized)
    : backing(std::move(materialized)), ple_nf4_table(std::move(plan.ple_nf4_table)),
      frontend(take_frontend(backing, plan.frontend)) {
    runtime.weight_bytes    = backing.stats().device_capacity_bytes;
    runtime.token_embedding = bf16(backing, plan.token_embedding, 248320, 2048);
    std::size_t full_index  = 0;
    std::size_t gdn_index   = 0;
    for (std::size_t layer = 0; layer < kTextLayers; ++layer) {
        const TextLayerPlan& source = plan.text_layers[layer];
        if (source.is_full_attention) {
            FullLayerWeights& out = runtime.full_layers.at(full_index++);
            out.attention_hc      = hc(source.attention_hc, backing);
            out.projection        = attention(source.attention, backing);
            out.query_norm        = out.projection.query_norm;
            out.key_norm          = out.projection.key_norm;
            out.output            = out.projection.output;
            out.has_ple           = source.has_ple;
            if (source.has_ple) { out.ple = ple(source.ple, backing, ple_nvfp4_scale); }
            out.mlp_hc     = hc(source.mlp_hc, backing);
            out.post_mixer = moe(source.moe, backing, moe_storage);
        } else {
            GdnLayerWeights& out = runtime.gdn_layers.at(gdn_index++);
            out.attention_hc     = hc(source.attention_hc, backing);
            out.projection       = gdn(source.gdn, backing);
            out.convolution      = out.projection.convolution;
            out.norm             = out.projection.norm;
            out.output           = out.projection.output;
            out.has_ple          = source.has_ple;
            if (source.has_ple) { out.ple = ple(source.ple, backing, ple_nvfp4_scale); }
            out.mlp_hc     = hc(source.mlp_hc, backing);
            out.post_mixer = moe(source.moe, backing, moe_storage);
        }
    }
    runtime.final_hc    = final_hc(plan.final_hc, backing);
    runtime.output_head = bf16(backing, plan.output_head, 248320, 2048);
    runtime.features    = plan.features;
    // No optimized-proposal view: plan_artifact refuses the feature (the 35B recipe emits
    // no proposal head), so runtime.optimized_proposal stays unset.
    if (plan.features.mtp()) {
        const MtpPlan& source = plan.mtp;
        runtime.mtp           = MtpWeights{
            .embedding_norm       = tensor(backing, source.embedding_norm, {2048}),
            .hidden_norm          = tensor(backing, source.hidden_norm, {8192}),
            .embedding_projection = bf16(backing, source.embedding_projection, 2048, 2048),
            .hidden_projection    = bf16(backing, source.hidden_projection, 2048, 2048),
            .input_norm           = tensor(backing, source.attention_hc.norm, {8192}),
            .attention_hc         = hc(source.attention_hc, backing),
            .attention            = attention(source.attention, backing),
            .query_norm           = tensor(backing, source.attention.query_norm, {256}),
            .key_norm             = tensor(backing, source.attention.key_norm, {256}),
            .output               = bf16(backing, source.attention.output, 2048, 4096),
            .mlp_hc               = hc(source.mlp_hc, backing),
            .moe                  = moe(source.moe, backing, moe_storage),
            .post_mixer           = moe(source.moe, backing, moe_storage),
            .final_hc             = final_hc(source.final_hc, backing),
        };
    }
    if (plan.features.dflash2()) {
        // Unreachable: plan_artifact refuses the dflash2 feature (no 35B companion exists),
        // and detail::DFlash2Config stays a placeholder.
        throw std::logic_error("Qwen4-35B has no DFlash2 companion");
    }
    if (plan.features.vision) { runtime.vision = vision(plan.vision, backing); }
    if (ple_nf4_table) {
        runtime.ple_table = ple_nf4_table.get();
        runtime.ple_hash  = plan.ple_hash;
    }
}

} // namespace ninfer::models::qwen4_35b_a3b
