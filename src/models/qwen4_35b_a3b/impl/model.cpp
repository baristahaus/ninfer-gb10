#include "models/qwen4_35b_a3b/impl/model.h"

#include "artifact/reader.h"
#include "artifact/views.h"
#include "models/qwen4_35b_a3b/impl/config.h"
#include "ninfer/ops/weight_input.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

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
        .index_query      = row_view(index, 0, 256),
        .index_key        = row_view(index, 256, 128),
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

ops::FlashNextExpertBank nvfp4_bank(const artifact::MaterializedArtifact& artifact,
                                    const artifact::ParameterReference& handle,
                                    const artifact::ParameterReference& input_divisors, int rows,
                                    int columns) {
    const auto view   = artifact::bind_view(handle, artifact);
    const auto object = handle.binding.parts.front().object;
    const auto* state = artifact.tier_state(object);
    if (!is_complete_weight(view) && state == nullptr) {
        throw std::logic_error("expert bank requires complete storage");
    }
    const auto& parent =
        state != nullptr ? artifact.device_parent(object) : *view.parts.front().parent;
    const auto* base = static_cast<const std::byte*>(parent.data);
    ops::FlashNextExpertBank bank{
        .codes  = base,
        .scales = base + parent.geometry.scale_offset,
        .weight_scale_divisors =
            reinterpret_cast<const float*>(base + parent.geometry.divisor_offset),
        .input_scale_divisors = reinterpret_cast<const float*>(data(artifact, input_divisors)),
        .qtype                = QType::NVFP4,
        .experts              = 256,
        .rows                 = rows,
        .columns              = columns,
    };
    // SP-4 tiered banks: the hot parent is the compacted device mini-bank (its geometry is
    // the mini layout); the pinned warm mini-bank, the residency table, and the counters
    // come from the materializer's tier state.
    if (state != nullptr) {
        const auto& warm      = artifact.host_parent(object);
        const auto* warm_base = static_cast<const std::byte*>(warm.data);
        bank.warm_codes       = warm_base;
        bank.warm_scales      = warm_base + warm.geometry.scale_offset;
        bank.warm_weight_scale_divisors =
            reinterpret_cast<const float*>(warm_base + warm.geometry.divisor_offset);
        const auto* state_base = static_cast<const std::uint32_t*>(state->data());
        bank.expert_residency  = state_base;
        // The counters are the state buffer's second half; the kernels atomically arm them.
        bank.expert_activations = const_cast<std::uint32_t*>(state_base) + 256;
        if (const auto* staging = artifact.tier_swap_staging(object); staging != nullptr) {
            // The staging is mutable tier scratch; the accessor's const is the read-mostly
            // view, matching the residency's interface const.
            bank.tier_swap_staging = const_cast<void*>(staging->data());
        }
        const auto warm_experts = warm.geometry.shape[0] / static_cast<std::uint64_t>(rows);
        bank.tiered_hot_experts = 256 - static_cast<std::uint32_t>(warm_experts);
    }
    return bank;
}

ops::FlashNextExpertBank bf16_bank(const artifact::MaterializedArtifact& artifact,
                                   const artifact::ParameterReference& handle, int rows,
                                   int columns) {
    return {
        .codes   = data(artifact, handle),
        .qtype   = QType::BF16,
        .experts = 256,
        .rows    = rows,
        .columns = columns,
    };
}

// The FP8 recipe stores the shared gate and up projections as the two halves of one parent,
// which LinearSwiGLU consumes whole; the BF16 artifact and the MTP layer keep two matrices.
ops::FlashNextSharedGateUp shared_gate_up(const MoePlan& plan,
                                          const artifact::MaterializedArtifact& artifact) {
    const auto gate = artifact::bind_view(plan.shared_gate, artifact);
    const auto up   = artifact::bind_view(plan.shared_up, artifact);
    if (gate.parts.front().parent->geometry.format == QType::FP8_E4M3FN_ROW_BF16) {
        return ops::prepare_linear_swiglu_weight({.weight = gate}, {.weight = up}).weight;
    }
    return ops::FlashNextSharedGateUpPair{.gate = native_weight(gate), .up = native_weight(up)};
}

// Main-layer banks are NVFP4; the MTP banks are whichever representation the artifact binds.
ops::FlashNextExpertBank bank(const artifact::MaterializedArtifact& artifact,
                              const artifact::ParameterReference& handle,
                              const artifact::ParameterReference& input_divisors, int rows,
                              int columns) {
    const auto view = artifact::bind_view(handle, artifact);
    return view.parts.front().parent->geometry.format == QType::NVFP4
               ? nvfp4_bank(artifact, handle, input_divisors, rows, columns)
               : bf16_bank(artifact, handle, rows, columns);
}

// The EXL3 route's shared expert must be the Qwen4-35B row-scaled FP8 pair: shared_gate_up
// as the packed [2*intermediate, hidden] parent and shared_down as the row-scaled FP8
// [hidden, intermediate] projection. MXFP8 and BF16-pair shared experts are not admitted.
MoeWeights exl3_moe(const MoePlan& plan, const artifact::MaterializedArtifact& artifact) {
    auto shared        = shared_gate_up(plan, artifact);
    const auto* packed = std::get_if<Weight>(&shared);
    if (packed == nullptr) {
        throw artifact::ArtifactError(
            "EXL3 experts require the row-scaled FP8 shared gate/up parent; a BF16 pair or "
            "MXFP8 shared expert is not admitted on the EXL3 route");
    }
    const Weight down = native_weight(artifact::bind_view(plan.shared_down, artifact));
    if (down.qtype != QType::FP8_E4M3FN_ROW_BF16) {
        throw artifact::ArtifactError(
            "EXL3 experts require the row-scaled FP8 shared down projection");
    }
    return ops::SparseMoeWeights{
        // The grouped `gate.weight` object carries the router in rows [0, 256) and the
        // shared expert's gate row in row 256 ([257, 2048] BF16).
        .router_shared_gate = native_weight(artifact::bind_view(plan.router, artifact)),
        .routed_down        = native_weight(artifact::bind_view(plan.routed_down, artifact)),
        .shared_gate_up     = *packed,
        .shared_down        = down,
        .exl3_routed_gate   = native_weight(artifact::bind_view(plan.exl3_gate, artifact)),
        .exl3_routed_up     = native_weight(artifact::bind_view(plan.exl3_up, artifact)),
    };
}

MoeWeights moe(const MoePlan& plan, const artifact::MaterializedArtifact& artifact) {
    if (plan.exl3) { return exl3_moe(plan, artifact); }
    return ops::FlashNextMoeWeights{
        .router         = bf16(artifact, plan.router, 256, 2048),
        .shared_gate_up = shared_gate_up(plan, artifact),
        .shared_down    = bf16(artifact, plan.shared_down, 2048, 640),
        .shared_scale   = bf16(artifact, plan.shared_scale, 1, 2048),
        .routed_gate_up =
            bank(artifact, plan.routed_gate_up, plan.routed_gate_up_input_divisors, 1280, 2048),
        .routed_down = bank(artifact, plan.routed_down, plan.routed_down_input_divisors, 2048, 640),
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
    } else {
        embedding_scale = tensor(artifact, plan.embedding_scale, {1});
    }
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
    : backing(std::move(materialized)), ple_mapping(std::move(plan.ple_mapping)),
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
            out.post_mixer = moe(source.moe, backing);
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
            out.post_mixer = moe(source.moe, backing);
        }
    }
    runtime.final_hc    = final_hc(plan.final_hc, backing);
    runtime.output_head = bf16(backing, plan.output_head, 248320, 2048);
    runtime.features    = plan.features;
    if (plan.features.optimized_proposal()) {
        auto& proposal = runtime.optimized_proposal.emplace();
        proposal.head =
            weight(backing, plan.optimized_proposal_head, QType::Q4_G64_FP16, 147456, 2048);
        proposal.token_ids = tensor(backing, plan.optimized_proposal_token_ids, {147456});
    }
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
            .moe                  = moe(source.moe, backing),
            .post_mixer           = moe(source.moe, backing),
            .final_hc             = final_hc(source.final_hc, backing),
        };
    }
    if (plan.features.dflash2()) {
        // Unreachable: plan_artifact refuses the dflash2 feature (no 35B companion exists),
        // and detail::DFlash2Config stays a placeholder.
        throw std::logic_error("Qwen4-35B has no DFlash2 companion");
    }
    if (plan.features.vision) { runtime.vision = vision(plan.vision, backing); }
    runtime.ple_table = &ple_mapping;
}

} // namespace ninfer::models::qwen4_35b_a3b
