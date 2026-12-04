#include "models/qwen4_35b_a3b/impl/load_plan.h"

#include "artifact/formats.h"
#include "artifact/tier_plan.h"
#include "models/qwen4_35b_a3b/impl/config.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::models::qwen4_35b_a3b {
namespace {

enum class Placement { Device, Disabled };
using Reference = artifact::ParameterReference;

Reference device(artifact::Binder& binder, std::string_view name, QType format,
                 std::initializer_list<std::uint64_t> shape,
                 Placement placement = Placement::Device) {
    if (placement == Placement::Disabled) { return {}; }
    if (shape.size() >= 2 && format != QType::NVFP4) {
        const auto& use = binder.use(name, std::string(name) + "/input");
        if (!use.activation_policy || !use.auxiliaries.empty()) {
            throw artifact::ArtifactError(std::string(name) + ": invalid A16 weight use");
        }
        // All Qwen4-35B non-expert projections consume A16. Broader permissions also allow A16.
    }
    return binder.parameter(name, {shape.begin(), shape.end()}, artifact::Residency::Device,
                            format);
}

// Dense projections whose consuming Ops accept either representation: GDN qkv/z/out, QSA
// query-gate/output, the HyperConnection down and up projections, the shared expert (an FP8
// gate/up pair must be the two halves of one parent) and the output head. The artifact's recorded
// format selects the route; every other leaf keeps its single declared format.
Reference projection(artifact::Binder& binder, std::string_view name,
                     std::initializer_list<std::uint64_t> shape,
                     Placement placement = Placement::Device) {
    if (placement == Placement::Disabled) { return {}; }
    const auto found = binder.reader().directory().bindings.find(name);
    if (found == binder.reader().directory().bindings.end() || found->second.parts.empty()) {
        throw artifact::ArtifactError("missing logical parameter " + std::string(name));
    }
    const QType format = binder.reader().geometry(found->second.parts.front().object).format;
    if (format != QType::BF16 && format != QType::FP8_E4M3FN_ROW_BF16 && format != QType::MXFP8) {
        throw artifact::ArtifactError(
            std::string(name) +
            ": projection must be BF16, row-scaled FP8, or dense block-scale MXFP8");
    }
    return device(binder, name, format, shape, placement);
}

Reference expert_bank(artifact::Binder& binder, std::string_view name,
                      std::initializer_list<std::uint64_t> shape,
                      Placement placement = Placement::Device) {
    if (placement == Placement::Disabled) { return {}; }
    const auto& use = binder.use(name, std::string(name) + "/input");
    const bool w4a4 = use.activation_policy == artifact::ActivationPolicy::AllowA4 &&
                      use.auxiliaries.size() == 1 && use.auxiliaries.contains("activation_divisor");
    const bool w4a16 = use.activation_policy == artifact::ActivationPolicy::AllowA16 &&
                       use.auxiliaries.size() == 1 && use.auxiliaries.contains("weight_divisor");
    if (!w4a4 && !w4a16) {
        throw artifact::ArtifactError(
            std::string(name) +
            ": NVFP4 experts require AllowA4 with activation divisors or AllowA16 "
            "with weight divisors");
    }
    auto reference = device(binder, name, QType::NVFP4, shape, placement);
    if (!reference.binding.whole_object || reference.binding.parts.size() != 1 ||
        binder.reader().directory().tensor(reference.binding.parts.front().object).layout !=
            "expert_block_scale_k16_m128x4_v1") {
        throw artifact::ArtifactError(std::string(name) +
                                      ": unsupported expert-bank representation");
    }
    return reference;
}

Reference exl3_bank(artifact::Binder& binder, std::string_view name,
                    std::initializer_list<std::uint64_t> shape) {
    auto reference = device(binder, name, QType::EXL3, shape);
    if (!reference.binding.whole_object || reference.binding.parts.size() != 1 ||
        binder.reader().directory().tensor(reference.binding.parts.front().object).layout !=
            "exl3_expert_bank") {
        throw artifact::ArtifactError(std::string(name) +
                                      ": unsupported EXL3 expert-bank representation");
    }
    return reference;
}

Reference expert_input_divisors(artifact::Binder& binder, const std::string& parameter) {
    const auto& use = binder.use(parameter, parameter + "/input");
    const std::string auxiliary =
        use.auxiliaries.contains("activation_divisor") ? "activation_divisor" : "weight_divisor";
    return binder.binding(parameter + "/" + auxiliary, use.auxiliaries.at(auxiliary), {256},
                          artifact::Residency::Device, QType::FP32);
}

HyperConnectionPlan bind_hc(artifact::Binder& binder, const std::string& prefix,
                            Placement placement = Placement::Device) {
    // HC 4 streams over the residual width 8192 with lowrank 256 (125B: 10240/320).
    return {
        .block_inject = device(binder, prefix + "block_inject_weight.weight", QType::BF16,
                               {4, 8192}, placement),
        .norm         = device(binder, prefix + "hc_norm.weight", QType::BF16, {8192}, placement),
        .down =
            projection(binder, prefix + "input_mix_weight_down.weight", {256, 8192}, placement),
        .up = projection(binder, prefix + "input_mix_weight_up.weight", {8192, 256}, placement),
    };
}

FinalHyperConnectionPlan bind_final_hc(artifact::Binder& binder, const std::string& prefix,
                                       Placement placement = Placement::Device) {
    return {
        .norm = device(binder, prefix + "hc_norm.weight", QType::BF16, {8192}, placement),
        .down =
            projection(binder, prefix + "input_mix_weight_down.weight", {256, 8192}, placement),
        .up = projection(binder, prefix + "input_mix_weight_up.weight", {8192, 256}, placement),
    };
}

MoePlan bind_main_moe(artifact::Binder& binder, const std::string& prefix) {
    // The EXL3 recipe binds three separate trellis banks (`experts.gate`/`experts.up`/
    // `experts.down`, logical shape [E*n, k]) and emits the router and the shared expert's
    // gate row as one grouped BF16 object: `gate.weight` is [experts+1, hidden] with the
    // router in rows [0, experts) and the shared-gate row in row `experts`.
    if (binder.reader().directory().bindings.contains(prefix + "experts.gate")) {
        if (binder.reader().directory().bindings.contains(prefix + "experts.gate_up")) {
            throw artifact::ArtifactError(
                prefix + "experts: the NVFP4 and EXL3 bank routes are mutually exclusive");
        }
        // The 35B MoE: 256 experts, intermediate 512, hidden 2048. The EXL3 trellis route is
        // the 125B recipe's; the 35B routes are NVFP4 A16/A4 — kept for the shared plan
        // structure and refused only by the artifact's recorded representation.
        return {
            .router = device(binder, prefix + "gate.weight", QType::BF16, {257, 2048}),
            .shared_gate =
                projection(binder, prefix + "shared_expert.gate_proj.weight", {512, 2048}),
            .shared_up = projection(binder, prefix + "shared_expert.up_proj.weight", {512, 2048}),
            .shared_down =
                projection(binder, prefix + "shared_expert.down_proj.weight", {2048, 512}),
            .routed_down = exl3_bank(binder, prefix + "experts.down", {256 * 2048, 512}),
            .exl3_gate   = exl3_bank(binder, prefix + "experts.gate", {256 * 512, 2048}),
            .exl3_up     = exl3_bank(binder, prefix + "experts.up", {256 * 512, 2048}),
            .exl3        = true,
        };
    }
    return {
        .router      = device(binder, prefix + "gate.weight", QType::BF16, {256, 2048}),
        .shared_gate = projection(binder, prefix + "shared_expert.gate_proj.weight", {512, 2048}),
        .shared_up   = projection(binder, prefix + "shared_expert.up_proj.weight", {512, 2048}),
        .shared_down = projection(binder, prefix + "shared_expert.down_proj.weight", {2048, 512}),
        .shared_scale =
            device(binder, prefix + "shared_expert_gate.weight", QType::BF16, {1, 2048}),
        .routed_gate_up = expert_bank(binder, prefix + "experts.gate_up", {256, 1024, 2048}),
        .routed_gate_up_input_divisors = expert_input_divisors(binder, prefix + "experts.gate_up"),
        .routed_down = expert_bank(binder, prefix + "experts.down", {256, 2048, 512}),
        .routed_down_input_divisors = expert_input_divisors(binder, prefix + "experts.down"),
    };
}

// The MTP layer's routed experts are the checkpoint's BF16 banks (`experts.gate_up_proj`/
// `.down_proj`), NVFP4 banks in the main layers' representation (`experts.gate_up`/`.down`
// with activation divisors), or EXL3 trellis banks (`experts.gate`/`experts.up`/`experts.down`).
// The DFlash2 draft's non-projection tables (the two-tap conv base kernels and the
// candidate selector's codebooks) carry no mathematical use: bind them directly.
Reference dflash2_table(artifact::Binder& binder, std::string_view name,
                        std::initializer_list<std::uint64_t> shape, Placement placement) {
    if (placement == Placement::Disabled) { return {}; }
    return binder.parameter(name, {shape.begin(), shape.end()}, artifact::Residency::Device,
                            QType::BF16);
}

DFlash2Plan bind_dflash2(artifact::Binder& binder, Placement placement) {
    using detail::DFlash2Config;
    constexpr DFlash2Config dflash2{};
    DFlash2Plan out;
    out.feature_projection = device(binder, "dflash2/feature_projection", QType::BF16,
                                    {dflash2.hidden, dflash2.feature_projection_cols}, placement);
    out.context_norm =
        device(binder, "dflash2/context_norm", QType::BF16, {dflash2.hidden}, placement);
    out.final_norm = device(binder, "dflash2/final_norm", QType::BF16, {dflash2.hidden}, placement);
    for (int i = 0; i < dflash2.layers; ++i) {
        const std::string p  = "dflash2/layers/" + std::to_string(i) + "/";
        const std::string sp = "layers." + std::to_string(i) + ".";
        auto& layer          = out.layers[i];
        layer.input_norm =
            device(binder, p + "input_norm", QType::BF16, {dflash2.hidden}, placement);
        layer.post_attention_norm =
            device(binder, p + "post_attention_norm", QType::BF16, {dflash2.hidden}, placement);
        layer.query_key_value =
            device(binder, p + "attention/query_key_value", QType::BF16,
                   {dflash2.query_size + 2 * dflash2.kv_size, dflash2.hidden}, placement);
        layer.context_key   = device(binder, p + "attention/context_key", QType::BF16,
                                     {dflash2.kv_size, dflash2.hidden}, placement);
        layer.context_value = device(binder, p + "attention/context_value", QType::BF16,
                                     {dflash2.kv_size, dflash2.hidden}, placement);
        layer.query_norm =
            device(binder, p + "attention/query_norm", QType::BF16, {dflash2.head_dim}, placement);
        layer.key_norm =
            device(binder, p + "attention/key_norm", QType::BF16, {dflash2.head_dim}, placement);
        layer.output = device(binder, p + "attention/output", QType::Q8_G32_FP16,
                              {dflash2.hidden, dflash2.query_size}, placement);
        layer.attention_conv_base_kernel =
            dflash2_table(binder, p + "attention_conv/base_kernel",
                          {2, dflash2.conv_kernel_size, dflash2.hidden}, placement);
        layer.attention_conv_kernel_projection =
            device(binder, p + "attention_conv/kernel_projection", QType::BF16,
                   {dflash2.conv_projection_rows, dflash2.hidden}, placement);
        layer.mlp_conv_base_kernel =
            dflash2_table(binder, p + "mlp_conv/base_kernel",
                          {2, dflash2.conv_kernel_size, dflash2.hidden}, placement);
        layer.mlp_conv_kernel_projection =
            device(binder, p + "mlp_conv/kernel_projection", QType::BF16,
                   {dflash2.conv_projection_rows, dflash2.hidden}, placement);
        layer.mlp_gate_up = device(binder, p + "mlp/gate_up", QType::BF16,
                                   {2 * dflash2.intermediate, dflash2.hidden}, placement);
        layer.mlp_down    = device(binder, p + "mlp/down", QType::Q8_G32_FP16,
                                   {dflash2.hidden, dflash2.intermediate}, placement);
    }
    out.selector_hidden_projection =
        device(binder, "dflash2/candidate_selector/hidden_projection", QType::BF16,
               {dflash2.selector_rank, dflash2.hidden}, placement);
    out.selector_predecessor_codebook =
        dflash2_table(binder, "dflash2/candidate_selector/predecessor_codebook",
                      {248320, dflash2.selector_rank}, placement);
    out.selector_successor_codebook =
        dflash2_table(binder, "dflash2/candidate_selector/successor_codebook",
                      {248320, dflash2.selector_rank}, placement);
    return out;
}

// The artifact's recorded parameter selects the route; the plan's `exl3` flag and the bank's
// format select the consuming Op route.
MoePlan bind_mtp_moe(artifact::Binder& binder, const std::string& prefix, Placement placement) {
    const auto& bindings = binder.reader().directory().bindings;
    const bool exl3      = bindings.contains(prefix + "experts.gate");
    const bool nvfp4     = bindings.contains(prefix + "experts.gate_up");
    const bool bf16      = bindings.contains(prefix + "experts.gate_up_proj");
    MoePlan out{
        .router = device(binder, prefix + "gate.weight", QType::BF16, {256, 2048}, placement),
        .shared_gate =
            projection(binder, prefix + "shared_expert.gate_proj.weight", {512, 2048}, placement),
        .shared_up =
            projection(binder, prefix + "shared_expert.up_proj.weight", {512, 2048}, placement),
        .shared_down =
            projection(binder, prefix + "shared_expert.down_proj.weight", {2048, 512}, placement),
        .shared_scale =
            device(binder, prefix + "shared_expert_gate.weight", QType::BF16, {1, 2048}, placement),
    };
    if (placement == Placement::Disabled) { return out; }
    const int routes = (exl3 ? 1 : 0) + (nvfp4 ? 1 : 0) + (bf16 ? 1 : 0);
    if (routes != 1) {
        throw artifact::ArtifactError(
            "MTP experts must be exactly one BF16, NVFP4, or EXL3 gate/up and down bank pair");
    }
    if (exl3) {
        // The EXL3 recipe's grouped `gate.weight` carries the router and the shared-gate
        // row as one BF16 [257, 2048] object (see bind_main_moe).
        out.router    = device(binder, prefix + "gate.weight", QType::BF16, {257, 2048}, placement);
        out.exl3_gate = exl3_bank(binder, prefix + "experts.gate", {256 * 512, 2048});
        out.exl3_up   = exl3_bank(binder, prefix + "experts.up", {256 * 512, 2048});
        out.routed_down = exl3_bank(binder, prefix + "experts.down", {256 * 2048, 512});
        out.exl3        = true;
    } else if (nvfp4) {
        if (!bindings.contains(prefix + "experts.down") ||
            bindings.contains(prefix + "experts.down_proj")) {
            throw artifact::ArtifactError(
                "MTP experts must be one BF16, NVFP4, or EXL3 gate/up and down bank pair");
        }
        out.routed_gate_up = expert_bank(binder, prefix + "experts.gate_up", {256, 1024, 2048});
        out.routed_gate_up_input_divisors =
            expert_input_divisors(binder, prefix + "experts.gate_up");
        out.routed_down = expert_bank(binder, prefix + "experts.down", {256, 2048, 512});
        out.routed_down_input_divisors = expert_input_divisors(binder, prefix + "experts.down");
    } else {
        out.routed_gate_up =
            device(binder, prefix + "experts.gate_up_proj", QType::BF16, {256, 1024, 2048});
        out.routed_down =
            device(binder, prefix + "experts.down_proj", QType::BF16, {256, 2048, 512});
    }
    return out;
}

FullAttentionPlan bind_attention(artifact::Binder& binder, const std::string& prefix,
                                 Placement placement = Placement::Device) {
    // QSA 16/2 heads of 256: the q_proj packs per-head interleaved [q g] rows, 8192 =
    // 2 * 16 * 256. TODO(binding): the indexer slot geometry (384 = 2 query + 1 KV slots
    // of 128) is the ratio-8 placeholder noted in detail::TextConfig; confirm against the
    // 35B artifact's indexer head counts.
    return {
        .query_gate = projection(binder, prefix + "q_proj.weight", {8192, 2048}, placement),
        .key        = projection(binder, prefix + "k_proj.weight", {512, 2048}, placement),
        .value      = projection(binder, prefix + "v_proj.weight", {512, 2048}, placement),
        .output     = projection(binder, prefix + "o_proj.weight", {2048, 4096}, placement),
        .query_norm = device(binder, prefix + "q_norm.weight", QType::BF16, {256}, placement),
        .key_norm   = device(binder, prefix + "k_norm.weight", QType::BF16, {256}, placement),
        .index_query_key =
            projection(binder, prefix + "indexer.index_qk_proj.weight", {384, 2048}, placement),
        .index_query_norm =
            device(binder, prefix + "indexer.q_layernorm.weight", QType::BF16, {128}, placement),
        .index_key_norm =
            device(binder, prefix + "indexer.k_layernorm.weight", QType::BF16, {128}, placement),
    };
}

GdnPlan bind_gdn(artifact::Binder& binder, const std::string& prefix) {
    // GDN 16 key / 32 value heads of 128: the Q|K|V convolution channels are 2048 | 2048 |
    // 4096 = 8192, segmented exactly like the in_proj_qkv rows below.
    return {
        .a_log           = device(binder, prefix + "A_log", QType::FP32, {32}),
        .dt_bias         = device(binder, prefix + "dt_bias", QType::FP32, {32}),
        .convolution     = device(binder, prefix + "conv1d.weight", QType::BF16, {4, 8192}),
        .a_projection    = projection(binder, prefix + "in_proj_a.weight", {32, 2048}),
        .b_projection    = projection(binder, prefix + "in_proj_b.weight", {32, 2048}),
        .query_key_value = projection(binder, prefix + "in_proj_qkv.weight", {8192, 2048}),
        .output_gate     = projection(binder, prefix + "in_proj_z.weight", {4096, 2048}),
        .norm            = device(binder, prefix + "norm.weight", QType::BF16, {128}),
        .output          = projection(binder, prefix + "out_proj.weight", {2048, 4096}),
    };
}

Reference bind_ple_table(artifact::Binder& binder, const std::string& name) {
    const auto& binding = binder.reader().directory().bindings.at(name);
    const artifact::Shape shape{160003584, 128};
    if (!binding.whole_object || binding.parts.size() != 1) {
        throw artifact::ArtifactError("PLE requires a complete raw table object");
    }
    const auto& object = binder.reader().directory().tensor(binding.parts.front().object);
    binder.reader().validate_object(binding.parts.front().object);
    const bool fp8_table   = object.format == "fp8_e4m3fn" && object.layout == "contiguous_le_v1";
    const bool nvfp4_table = object.format == "nvfp4" && object.layout == "block_scale_k16_v1";
    // TODO(binding): the 35B PLE recipe is NF4 128-wide; admit its representation here once
    // the leaf worker names the QType/layout the disk path emits.
    if (object.shape != shape || (!fp8_table && !nvfp4_table)) {
        throw artifact::ArtifactError("PLE table representation is invalid");
    }
    // The row count and hash constants are family constants; the stored row format
    // is recipe-dependent (FP8 128 B/row vs NVFP4 72 B/row + scale_2 at width 128).
    return {name, shape, binding, artifact::Residency::Host};
}

PlePlan bind_ple(artifact::Binder& binder, const std::string& prefix) {
    const auto& bindings         = binder.reader().directory().bindings;
    const std::string table_name = prefix + "ple_embedding.ngram_embedding.weight";
    const bool nvfp4_table =
        binder.reader().directory().tensor(bindings.at(table_name).parts.front().object).format ==
        "nvfp4";
    PlePlan out{};
    if (!nvfp4_table) {
        // Vendor FP8 recipes carry the table scale as its own object; the NVFP4
        // recipe's scale_2 word lives in the table payload.
        out.embedding_scale =
            device(binder, prefix + "ple_embedding.ngram_embedding.weight_scale", QType::BF16, {1});
    }
    out.nvfp4_table      = nvfp4_table;
    out.convolution      = device(binder, prefix + "conv1d.weight", QType::BF16, {4, 8192});
    out.key_projection   = device(binder, prefix + "key_proj.weight", QType::BF16, {8192, 2048});
    out.convolution_norm = device(binder, prefix + "norm_conv.weight", QType::BF16, {8192});
    out.key_norm         = device(binder, prefix + "norm_key.weight", QType::BF16, {8192});
    out.query_norm       = device(binder, prefix + "norm_query.weight", QType::BF16, {8192});
    out.value_projection = device(binder, prefix + "value_proj.weight", QType::BF16, {2048, 2048});
    out.embedding_table  = bind_ple_table(binder, prefix + "ple_embedding.ngram_embedding.weight");
    return out;
}

VisionPlan bind_vision(artifact::Binder& binder, Placement placement) {
    VisionPlan out;
    out.patch_embedding =
        device(binder, "vision/patch_embedding", QType::Q6_G64_FP16, {1152, 1536}, placement);
    out.patch_embedding_bias =
        device(binder, "vision/patch_embedding_bias", QType::BF16, {1152}, placement);
    out.position_embedding =
        device(binder, "vision/position_embedding", QType::BF16, {2304, 1152}, placement);
    for (std::size_t layer = 0; layer < out.layers.size(); ++layer) {
        const std::string p = "vision/layers/" + std::to_string(layer) + "/";
        auto& target        = out.layers[layer];
        target.qkv =
            device(binder, p + "attention/qkv", QType::Q4_G64_FP16, {3456, 1152}, placement);
        target.qkv_bias = device(binder, p + "attention/qkv_bias", QType::BF16, {3456}, placement);
        target.output =
            device(binder, p + "attention/output", QType::Q5_G64_FP16, {1152, 1152}, placement);
        target.output_bias =
            device(binder, p + "attention/output_bias", QType::BF16, {1152}, placement);
        target.fc1 = device(binder, p + "mlp/fc1", QType::Q4_G64_FP16, {4304, 1152}, placement);
        target.fc1_bias = device(binder, p + "mlp/fc1_bias", QType::BF16, {4304}, placement);
        target.fc2 = device(binder, p + "mlp/fc2", QType::Q5_G64_FP16, {1152, 4304}, placement);
        target.fc2_bias     = device(binder, p + "mlp/fc2_bias", QType::BF16, {1152}, placement);
        target.norm1_weight = device(binder, p + "norm1/weight", QType::BF16, {1152}, placement);
        target.norm1_bias   = device(binder, p + "norm1/bias", QType::BF16, {1152}, placement);
        target.norm2_weight = device(binder, p + "norm2/weight", QType::BF16, {1152}, placement);
        target.norm2_bias   = device(binder, p + "norm2/bias", QType::BF16, {1152}, placement);
    }
    out.merger_fc1 =
        device(binder, "vision/merger/fc1", QType::Q8_G32_FP16, {4608, 4608}, placement);
    out.merger_fc1_bias = device(binder, "vision/merger/fc1_bias", QType::BF16, {4608}, placement);
    out.merger_fc2 =
        device(binder, "vision/merger/fc2", QType::Q8_G32_FP16, {2048, 4608}, placement);
    out.merger_fc2_bias = device(binder, "vision/merger/fc2_bias", QType::BF16, {2048}, placement);
    out.merger_norm_weight =
        device(binder, "vision/merger/norm/weight", QType::BF16, {1152}, placement);
    out.merger_norm_bias =
        device(binder, "vision/merger/norm/bias", QType::BF16, {1152}, placement);
    return out;
}

} // namespace

ArtifactLoadPlan plan_artifact(artifact::Binder& binder,
                               qwen3_8_flash_next::StartupFeatures features) {
    static constexpr std::array<std::string_view, 6> resources = {
        "frontend/tokenizer.json",           "frontend/tokenizer_config.json",
        "frontend/chat_template.jinja",      "frontend/generation_config.json",
        "frontend/preprocessor_config.json", "frontend/video_preprocessor_config.json",
    };
    const auto& directory = binder.reader().directory();
    if (features.mtp()) {
        const auto& mtp = directory.component("mtp");
        if (mtp.target != "text" || mtp.config.value("architectures", artifact::Json{}) !=
                                        artifact::Json::array({"Qwen3_8FlashNextMTP"})) {
            throw artifact::ArtifactError("Qwen4-35B requires its matching MTP component");
        }
    }
    if (features.dflash2()) {
        // TODO(binding): no 35B DFlash2 companion exists; refuse here instead of binding a
        // placeholder geometry. detail::DFlash2Config stays placeholder for the shared
        // runtime source to instantiate.
        throw artifact::ArtifactError("Qwen4-35B has no DFlash2 companion");
    }
    if (features.vision) {
        const auto& vision = directory.component("vision");
        if (vision.target != "text" ||
            vision.config.value("model_type", "") != "qwen3_8_flash_next_vision") {
            throw artifact::ArtifactError("Qwen4-35B requires its matching Vision component");
        }
    }
    if (features.optimized_proposal()) {
        // TODO(binding): the 125B proposal head covers 147456 rows; the 35B artifact's
        // proposal row count comes from its converter recipe — confirm before merging.
        const auto& proposal = directory.component("text").proposal;
        if (!proposal || !proposal->indexed || proposal->rows != 147456) {
            throw artifact::ArtifactError(
                "Qwen4-35B optimized proposal requires 147456 indexed rows");
        }
    }
    ArtifactLoadPlan out;
    out.bindings.features = features;
    // SP-4 tiered banks: an artifact-carried tier plan marks the routed expert banks for
    // hot/warm split placement. Applied before the layer bindings so the bank bindings remap
    // to their experts' compacted mini-bank positions (see Binder::binding's tier block).
    const auto tier_plan = artifact::parse_tier_plan(directory.metadata);
    if (tier_plan) {
        for (const auto& bank : tier_plan->banks) {
            const auto handle = directory.object_index.find(bank.object);
            if (handle == directory.object_index.end()) {
                throw artifact::ArtifactError("tier_plan bank object is absent: " + bank.object);
            }
            const auto& shape   = directory.tensor(handle->second).shape;
            const auto expected = static_cast<std::uint64_t>(bank.experts) *
                                  static_cast<std::uint64_t>(bank.rows_per_expert);
            const bool row_count_ok =
                (shape.size() == 2 && static_cast<std::uint64_t>(shape[0]) == expected) ||
                (shape.size() == 3 && static_cast<std::uint64_t>(shape[0]) == bank.experts &&
                 static_cast<std::uint64_t>(shape[1]) == bank.rows_per_expert);
            if (shape.empty() || !row_count_ok) {
                throw artifact::ArtifactError("tier_plan bank " + bank.object +
                                              " shape does not match experts * rows_per_expert");
            }
            auto warm = bank.warm;
            warm.insert(warm.end(), bank.cold.begin(), bank.cold.end());
            std::sort(warm.begin(), warm.end());
            if (bank.hot.size() == bank.experts) { continue; }
            binder.set_tier(handle->second, bank.hot, warm);
        }
    }
    for (std::size_t i = 0; i < resources.size(); ++i) {
        if (i < 4 || features.vision) {
            out.bindings.frontend[i] =
                binder.resource(i < 4 ? "text" : "vision", resources[i].substr(9));
        }
    }
    out.bindings.token_embedding =
        device(binder, "model.language_model.embed_tokens.weight", QType::BF16, {248320, 2048});
    for (std::size_t layer = 0; layer < kTextLayers; ++layer) {
        auto& target             = out.bindings.text_layers[layer];
        const std::string prefix = "model.language_model.layers." + std::to_string(layer) + ".";
        target.attention_hc      = bind_hc(binder, prefix + "attn_hyper_connection.");
        target.is_full_attention = layer >= 3 && (layer - 3) % 4 == 0;
        if (target.is_full_attention) {
            target.attention = bind_attention(binder, prefix + "self_attn.");
        } else {
            target.gdn = bind_gdn(binder, prefix + "linear_attn.");
        }
        target.has_ple = layer == 1;
        if (target.has_ple) {
            target.ple          = bind_ple(binder, prefix + "ple.");
            const auto& binding = target.ple.embedding_table.binding;
            const auto& object  = binder.reader().directory().tensor(binding.parts.front().object);
            out.bindings.ple_mapping = binder.reader().map_range(object.offset, object.bytes);
            // PLE rows are hashed n-gram lookups scattered over the ~19 GB table (160M rows
            // at the recipe's bytes/row): readahead
            // around a faulting row only evicts other rows. The gather prefetches what it reads.
            out.bindings.ple_mapping.advise_random();
        }
        target.mlp_hc = bind_hc(binder, prefix + "mlp_hyper_connection.");
        target.moe    = bind_main_moe(binder, prefix + "mlp.");
    }
    out.bindings.final_hc = bind_final_hc(binder, "model.language_model.hyper_connection_mixer.");
    out.bindings.output_head = projection(binder, "lm_head.weight", {248320, 2048});
    const Placement proposal_placement =
        features.optimized_proposal() ? Placement::Device : Placement::Disabled;
    // TODO(binding): the 147456-row proposal head is the 125B geometry; see the row check
    // above — the 35B converter's proposal row count is unconfirmed.
    out.bindings.optimized_proposal_head =
        device(binder, "ninfer.optimized_proposal_head.weight", QType::Q4_G64_FP16, {147456, 2048},
               proposal_placement);
    out.bindings.optimized_proposal_token_ids =
        device(binder, "ninfer.optimized_proposal_head.token_ids", QType::INT32, {147456},
               proposal_placement);

    const Placement mtp_placement = features.mtp() ? Placement::Device : Placement::Disabled;
    auto& mtp                     = out.bindings.mtp;
    mtp.embedding_norm =
        device(binder, "mtp.pre_fc_norm_embedding.weight", QType::BF16, {2048}, mtp_placement);
    mtp.hidden_norm =
        device(binder, "mtp.pre_fc_norm_hidden.weight", QType::BF16, {8192}, mtp_placement);
    mtp.embedding_projection =
        device(binder, "mtp.fc_embedding.weight", QType::BF16, {2048, 2048}, mtp_placement);
    mtp.hidden_projection =
        device(binder, "mtp.fc_hidden.weight", QType::BF16, {2048, 2048}, mtp_placement);
    mtp.attention_hc = bind_hc(binder, "mtp.layers.0.attn_hyper_connection.", mtp_placement);
    mtp.attention    = bind_attention(binder, "mtp.layers.0.self_attn.", mtp_placement);
    mtp.mlp_hc       = bind_hc(binder, "mtp.layers.0.mlp_hyper_connection.", mtp_placement);
    mtp.moe          = bind_mtp_moe(binder, "mtp.layers.0.mlp.", mtp_placement);
    mtp.final_hc     = bind_final_hc(binder, "mtp.hyper_connection_mixer.", mtp_placement);
    const Placement dflash2_placement =
        features.dflash2() ? Placement::Device : Placement::Disabled;
    out.bindings.dflash2             = bind_dflash2(binder, dflash2_placement);
    const Placement vision_placement = features.vision ? Placement::Device : Placement::Disabled;
    out.bindings.vision              = bind_vision(binder, vision_placement);

    out.device_objects = binder.device_objects();
    // The tier state is final once every binding has remapped; capture before the binder's
    // finish() move.
    out.tier_inputs     = binder.tier_inputs();
    out.materialization = std::move(binder).finish();
    return out;
}

} // namespace ninfer::models::qwen4_35b_a3b
