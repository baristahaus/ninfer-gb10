#include "models/qwen4_35b_a3b/impl/load_plan.h"

#include "artifact/formats.h"
#include "artifact/tier_plan.h"
#include "models/qwen4_35b_a3b/impl/config.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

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

HyperConnectionPlan bind_hc(artifact::Binder& binder, const std::string& prefix,
                            Placement placement = Placement::Device) {
    // HC 4 streams over the residual width 8192 with lowrank 256 (125B: 10240/320).
    return {
        .block_inject = device(binder, prefix + "block_inject_weight.weight", QType::BF16,
                               {4, 8192}, placement),
        .norm         = device(binder, prefix + "hc_norm.weight", QType::BF16, {8192}, placement),
        .down = projection(binder, prefix + "input_mix_weight_down.weight", {256, 8192}, placement),
        .up   = projection(binder, prefix + "input_mix_weight_up.weight", {8192, 256}, placement),
    };
}

FinalHyperConnectionPlan bind_final_hc(artifact::Binder& binder, const std::string& prefix,
                                       Placement placement = Placement::Device) {
    return {
        .norm = device(binder, prefix + "hc_norm.weight", QType::BF16, {8192}, placement),
        .down = projection(binder, prefix + "input_mix_weight_down.weight", {256, 8192}, placement),
        .up   = projection(binder, prefix + "input_mix_weight_up.weight", {8192, 256}, placement),
    };
}

// The routed expert bank formats the general ops::moe h2048_i512_e256_k8 route registers:
// the fused row-split pair (q8+q8, or q4 gate/up with q5 or q6 down) or one rank-3 NVFP4 bank
// per role. Anything else — including a mixed pair — is refused here, at plan time, rather
// than at the first forward pass.
void require_registered_route(const std::string& name, QType gate_up, QType down,
                              bool blockscaled) {
    if (blockscaled) {
        if (gate_up != QType::NVFP4 || down != QType::NVFP4) {
            throw artifact::ArtifactError(name + ": the block-scaled route needs NVFP4 banks");
        }
        return;
    }
    const bool q8 = gate_up == QType::Q8_G32_FP16 && down == QType::Q8_G32_FP16;
    const bool q4 =
        gate_up == QType::Q4_G64_FP16 && (down == QType::Q5_G64_FP16 || down == QType::Q6_G64_FP16);
    if (!q8 && !q4) {
        throw artifact::ArtifactError(
            name + ": the routed bank pair must be q8_g32_fp16/q8_g32_fp16 or q4_g64_fp16/"
                   "q5_g64_fp16 (q6 down is also registered)");
    }
}

QType bank_format(artifact::Binder& binder, const std::string& name) {
    const auto& bindings = binder.reader().directory().bindings;
    const auto found     = bindings.find(name);
    if (found == bindings.end() || found->second.parts.empty()) {
        throw artifact::ArtifactError("missing logical parameter " + name);
    }
    return binder.reader().geometry(found->second.parts.front().object).format;
}

std::string bank_layout(artifact::Binder& binder, const std::string& name) {
    const auto& bindings = binder.reader().directory().bindings;
    const auto found     = bindings.find(name);
    if (found == bindings.end() || found->second.parts.empty()) {
        throw artifact::ArtifactError("missing logical parameter " + name);
    }
    return binder.reader().directory().tensor(found->second.parts.front().object).layout;
}

// The FP32 per-expert activation divisors an A4 expert Use names through its
// `activation_divisor` auxiliary. The Use must grant A4 and name exactly one auxiliary object
// of one FP32 value per expert; the values are read host-side (1 KiB per role per layer).
std::vector<float> activation_divisors(artifact::Binder& binder, const std::string& name,
                                       std::size_t experts) {
    const auto& use = binder.use(name, name + "/input");
    if (!use.activation_policy || *use.activation_policy != artifact::ActivationPolicy::AllowA4) {
        throw artifact::ArtifactError(name + ": the block-scaled expert Use must allow A4");
    }
    const auto auxiliary = use.auxiliaries.find("activation_divisor");
    if (auxiliary == use.auxiliaries.end()) {
        throw artifact::ArtifactError(name + ": the A4 expert Use has no activation_divisor");
    }
    auto values = binder.values(auxiliary->second, QType::FP32);
    if (values.elements != experts || values.data.size() != experts * sizeof(float)) {
        throw artifact::ArtifactError(name + ": activation_divisor must hold one FP32 per expert");
    }
    std::vector<float> out(experts);
    std::memcpy(out.data(), values.data.data(), values.data.size());
    return out;
}

MoePlan bind_main_moe(artifact::Binder& binder, const std::string& prefix) {
    // The general ops::moe route. The routed banks bind whole and carry their own per-matrix
    // divisors (NVFP4) or none (the row-split pair); the router and the shared-expert score row
    // compose into the op's [257,2048] control matrix at view construction, and the BF16
    // shared expert quantizes to the op's Q8 shared banks there. The route discriminator is
    // the routed bank's recorded format; both roles must resolve to the same route.
    constexpr std::size_t kExperts = 256;
    const std::string gate_up_name = prefix + "experts.gate_up";
    const std::string down_name    = prefix + "experts.down";
    const auto gate_up             = bank_format(binder, gate_up_name);
    const auto down                = bank_format(binder, down_name);
    const bool blockscaled         = gate_up == QType::NVFP4 || down == QType::NVFP4;
    require_registered_route(gate_up_name, gate_up, down, blockscaled);

    const auto layout = [&](const std::string& name, std::string_view expected) {
        const auto actual = bank_layout(binder, name);
        if (actual != expected) {
            throw artifact::ArtifactError(name + ": the routed bank layout must be " +
                                          std::string(expected) + ", found " + actual);
        }
    };
    if (blockscaled) {
        // The rank-3 bank spelling the 35B converter emits, and the older batched spelling the
        // binder maps to the same QuantLayout.
        const auto bank = [&](const std::string& name) {
            const auto actual = bank_layout(binder, name);
            if (actual != "expert_block_scale_k16_m128x4_v1" &&
                actual != "batched_block_scale_k16_m128x4_v1") {
                throw artifact::ArtifactError(name +
                                              ": the NVFP4 routed bank must be a rank-3 "
                                              "block-scale bank, found " +
                                              actual);
            }
        };
        bank(gate_up_name);
        bank(down_name);
    } else {
        layout(gate_up_name, "row_split_k128_v1");
        layout(down_name, "row_split_k128_v1");
    }

    MoePlan out;
    out.route        = blockscaled ? MoeRoute::BlockScaled : MoeRoute::RowSplit;
    out.router       = device(binder, prefix + "gate.weight", QType::BF16, {256, 2048});
    out.shared_score = device(binder, prefix + "shared_expert_gate.weight", QType::BF16, {1, 2048});
    out.shared_gate  = projection(binder, prefix + "shared_expert.gate_proj.weight", {512, 2048});
    out.shared_up    = projection(binder, prefix + "shared_expert.up_proj.weight", {512, 2048});
    out.shared_down  = projection(binder, prefix + "shared_expert.down_proj.weight", {2048, 512});
    if (blockscaled) {
        out.routed_gate_up          = binder.parameter(gate_up_name, {kExperts, 1024, 2048},
                                                       artifact::Residency::Device, QType::NVFP4);
        out.routed_down             = binder.parameter(down_name, {kExperts, 2048, 512},
                                                       artifact::Residency::Device, QType::NVFP4);
        out.routed_gate_up_divisors = activation_divisors(binder, gate_up_name, kExperts);
        out.routed_down_divisors    = activation_divisors(binder, down_name, kExperts);
        return out;
    }
    out.routed_gate_up = binder.parameter(gate_up_name, {kExperts * 1024, 2048},
                                          artifact::Residency::Device, gate_up);
    out.routed_down =
        binder.parameter(down_name, {kExperts * 2048, 512}, artifact::Residency::Device, down);
    return out;
}

// The MTP layer's routed experts are the checkpoint's BF16 banks (`experts.gate_up_proj`/
// `.down_proj`), NVFP4 banks in the main layers' representation (`experts.gate_up`/`.down`
// with activation divisors), or EXL3 trellis banks (`experts.gate`/`experts.up`/`experts.down`).
// The DFlash2 draft's non-projection tables (the two-tap conv base kernels and the
// candidate selector's codebooks) carry no mathematical use: bind them directly. The
// codebooks are Q8 in the published recipe; the model view decodes them to the selector
// op's BF16 form at load.
Reference dflash2_table(artifact::Binder& binder, std::string_view name,
                        std::initializer_list<std::uint64_t> shape, Placement placement,
                        QType format = QType::BF16) {
    if (placement == Placement::Disabled) { return {}; }
    return binder.parameter(name, {shape.begin(), shape.end()}, artifact::Residency::Device,
                            format);
}

DFlash2Plan bind_dflash2(artifact::Binder& binder, Placement placement) {
    using detail::DFlash2Config;
    constexpr DFlash2Config dflash2{};
    DFlash2Plan out;
    out.feature_projection = device(binder, "dflash2/feature_projection", QType::Q8_G32_FP16,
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
            device(binder, p + "attention/query_key_value", QType::Q8_G32_FP16,
                   {dflash2.query_size + 2 * dflash2.kv_size, dflash2.hidden}, placement);
        layer.context_key   = device(binder, p + "attention/context_key", QType::Q8_G32_FP16,
                                     {dflash2.kv_size, dflash2.hidden}, placement);
        layer.context_value = device(binder, p + "attention/context_value", QType::Q8_G32_FP16,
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
        layer.mlp_gate_up = device(binder, p + "mlp/gate_up", QType::Q8_G32_FP16,
                                   {2 * dflash2.intermediate, dflash2.hidden}, placement);
        layer.mlp_down    = device(binder, p + "mlp/down", QType::Q8_G32_FP16,
                                   {dflash2.hidden, dflash2.intermediate}, placement);
    }
    out.selector_hidden_projection =
        device(binder, "dflash2/candidate_selector/hidden_projection", QType::Q8_G32_FP16,
               {dflash2.selector_rank, dflash2.hidden}, placement);
    out.selector_predecessor_codebook =
        dflash2_table(binder, "dflash2/candidate_selector/predecessor_codebook",
                      {248320, dflash2.selector_rank}, placement, QType::Q8_G32_FP16);
    out.selector_successor_codebook =
        dflash2_table(binder, "dflash2/candidate_selector/successor_codebook",
                      {248320, dflash2.selector_rank}, placement, QType::Q8_G32_FP16);
    return out;
}

// The MTP layer's post-mixer binds the same native route as the main layers. The plan
// refuses the mtp feature before this runs with a Device placement (the 35B recipe emits
// no MTP component); the Disabled form keeps the shared plan structure.
MoePlan bind_mtp_moe(artifact::Binder& binder, const std::string& prefix, Placement placement) {
    // Unreachable with a Device placement: plan_artifact refuses the mtp feature (the 35B
    // recipe emits no MTP component). The Disabled form keeps the shared plan structure.
    const auto routed = [&](const std::string& name, std::initializer_list<std::uint64_t> shape) {
        return binder.parameter(name, shape, artifact::Residency::Device, QType::Q8_G32_FP16);
    };
    return {
        .route  = MoeRoute::RowSplit,
        .router = device(binder, prefix + "gate.weight", QType::BF16, {256, 2048}, placement),
        .shared_score =
            device(binder, prefix + "shared_expert_gate.weight", QType::BF16, {1, 2048}, placement),
        .shared_gate =
            projection(binder, prefix + "shared_expert.gate_proj.weight", {512, 2048}, placement),
        .shared_up =
            projection(binder, prefix + "shared_expert.up_proj.weight", {512, 2048}, placement),
        .shared_down =
            projection(binder, prefix + "shared_expert.down_proj.weight", {2048, 512}, placement),
        .routed_gate_up = routed(prefix + "experts.gate_up", {256 * 1024, 2048}),
        .routed_down    = routed(prefix + "experts.down", {256 * 2048, 512}),
    };
}

FullAttentionPlan bind_attention(artifact::Binder& binder, const std::string& prefix,
                                 Placement placement = Placement::Device) {
    // QSA 16/2 heads of 256: the q_proj packs per-head interleaved [q g] rows, 8192 =
    // 2 * 16 * 256. The indexer is 640 = 5 slots of 128 (4 query + 1 KV), the artifact's
    // indexer_n_heads/indexer_kv_heads geometry (same packing as the 125B).
    return {
        .query_gate = projection(binder, prefix + "q_proj.weight", {8192, 2048}, placement),
        .key        = projection(binder, prefix + "k_proj.weight", {512, 2048}, placement),
        .value      = projection(binder, prefix + "v_proj.weight", {512, 2048}, placement),
        .output     = projection(binder, prefix + "o_proj.weight", {2048, 4096}, placement),
        .query_norm = device(binder, prefix + "q_norm.weight", QType::BF16, {256}, placement),
        .key_norm   = device(binder, prefix + "k_norm.weight", QType::BF16, {256}, placement),
        .index_query_key =
            projection(binder, prefix + "indexer.index_qk_proj.weight", {640, 2048}, placement),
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
    // The 35B recipe stores the table as the NF4 disk format (RowPagedG16_4K shards, each
    // with its own trailing FP32 divisor); the representation itself is validated by the
    // PleNf4Table constructor over the same binding.
    if (object.shape != shape || object.format != "nf4_g16_e4m3fn" ||
        object.layout != "row_paged_g16_4k_v1") {
        throw artifact::ArtifactError("PLE table representation is invalid");
    }
    // The row count and hash constants are family constants; the stored row format
    // is recipe-dependent (final BF16 words at width 128 for this recipe).
    return {name, shape, binding, artifact::Residency::Host};
}

PlePlan bind_ple(artifact::Binder& binder, const std::string& prefix, BindingPlan& bindings) {
    PlePlan out{};
    // The NF4 disk table stages final BF16 words whose divisors the host gather folds in
    // through the exact decode LUT: the leaf's BF16 route applies no embedding scale, so the
    // weights carry a null scale (unlike the FP8/NVFP4 tables' device one-scale).
    out.nvfp4_table     = false;
    out.embedding_table = bind_ple_table(binder, prefix + "ple_embedding.ngram_embedding.weight");
    bindings.ple_nf4_table = std::make_unique<qwen3_8_flash_next::PleNf4Table>(
        binder.reader(), out.embedding_table.binding);
    bindings.ple_hash = qwen3_8_flash_next::parse_ple_hash_controls(
        binder.resource_bytes(binder.resource("text", "ple_hash_controls")),
        detail::TextConfig::ple_rows);
    out.convolution      = device(binder, prefix + "conv1d.weight", QType::BF16, {4, 8192});
    out.key_projection   = device(binder, prefix + "key_proj.weight", QType::BF16, {8192, 2048});
    out.convolution_norm = device(binder, prefix + "norm_conv.weight", QType::BF16, {8192});
    out.key_norm         = device(binder, prefix + "norm_key.weight", QType::BF16, {8192});
    out.query_norm       = device(binder, prefix + "norm_query.weight", QType::BF16, {8192});
    out.value_projection = device(binder, prefix + "value_proj.weight", QType::BF16, {2048, 2048});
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
        // The DFlash2 path is gated on the artifact carrying the companion: the published
        // RadixArk checkpoint's five-layer geometry and tap ids must match this package's
        // compile-time DFlash2Config exactly, or the bound tensors would not be the model the
        // draft schedule was written for.
        if (!directory.components.contains("dflash2")) {
            throw artifact::ArtifactError("Qwen4-35B requires its matching DFlash2 component");
        }
        const auto& dflash2 = directory.component("dflash2");
        const auto& config  = dflash2.config;
        const auto& rope    = config.value("rope_parameters", artifact::Json::object());
        const auto& draft   = config.value("dflash_config", artifact::Json::object());
        const bool geometry =
            dflash2.target == "text" &&
            config.value("architectures", artifact::Json{}) ==
                artifact::Json::array({"DFlash2DraftModel"}) &&
            config.value("model_type", "") == "qwen3" &&
            config.value("num_hidden_layers", 0) == detail::DFlash2Config::layers &&
            config.value("intermediate_size", 0) == detail::DFlash2Config::intermediate &&
            config.value("num_attention_heads", 0) == detail::DFlash2Config::query_heads &&
            config.value("num_key_value_heads", 0) == detail::DFlash2Config::kv_heads &&
            config.value("head_dim", 0) == detail::DFlash2Config::head_dim &&
            config.value("sliding_window", 0) == detail::DFlashConfig::local_capacity &&
            rope.value("rope_theta", 0.0) ==
                static_cast<double>(detail::DFlash2Config::rope_theta) &&
            draft.value("mask_token_id", 0) == detail::DFlash2Config::mask_token_id &&
            draft.value("conv_kernel_size", 0) == detail::DFlash2Config::conv_kernel_size &&
            draft.value("conv_group_size", 0) == detail::DFlash2Config::conv_group_size &&
            draft.value("selector_rank", 0) == detail::DFlash2Config::selector_rank &&
            draft.value("selector_top_k", 0) == detail::DFlash2Config::selector_top_k;
        if (!geometry) {
            throw artifact::ArtifactError("Qwen4-35B requires its matching DFlash2 component");
        }
        const auto& taps = draft["target_layer_ids"];
        if (!taps.is_array() || taps.size() != detail::DFlash2Config::target_layers) {
            throw artifact::ArtifactError("Qwen4-35B DFlash2 tap geometry mismatch");
        }
        for (std::size_t i = 0; i < detail::DFlash2Config::target_layers; ++i) {
            if (!taps[i].is_number_integer() ||
                taps[i].get<int>() != detail::DFlash2Config::target_layer_ids[i]) {
                throw artifact::ArtifactError("Qwen4-35B DFlash2 tap geometry mismatch");
            }
        }
    }
    if (features.vision) {
        const auto& vision = directory.component("vision");
        if (vision.target != "text" ||
            vision.config.value("model_type", "") != "qwen3_8_flash_next_vision") {
            throw artifact::ArtifactError("Qwen4-35B requires its matching Vision component");
        }
    }
    if (features.optimized_proposal()) {
        // The 35B recipe does not emit an optimized proposal head (no proposal record in the
        // artifact's text component, no ninfer.optimized_proposal_head objects), and no row
        // count is defined for a 35B shortlist. Refuse instead of binding a placeholder.
        throw artifact::ArtifactError(
            "Qwen4-35B artifacts carry no optimized proposal head; the 35B recipe does not "
            "emit one");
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
        if (target.has_ple) { target.ple = bind_ple(binder, prefix + "ple.", out.bindings); }
        target.mlp_hc = bind_hc(binder, prefix + "mlp_hyper_connection.");
        target.moe    = bind_main_moe(binder, prefix + "mlp.");
    }
    out.bindings.final_hc = bind_final_hc(binder, "model.language_model.hyper_connection_mixer.");
    out.bindings.output_head = projection(binder, "lm_head.weight", {248320, 2048});

    // The 35B recipe emits no MTP component (features.mtp() is refused above); the bindings
    // stay unbound rather than resolve names the artifact does not carry. The Disabled
    // placements below only matter for recipes that do ship the component.
    if (features.mtp()) {
        auto& mtp = out.bindings.mtp;
        mtp.embedding_norm =
            device(binder, "mtp.pre_fc_norm_embedding.weight", QType::BF16, {2048});
        mtp.hidden_norm = device(binder, "mtp.pre_fc_norm_hidden.weight", QType::BF16, {8192});
        mtp.embedding_projection =
            device(binder, "mtp.fc_embedding.weight", QType::BF16, {2048, 2048});
        mtp.hidden_projection = device(binder, "mtp.fc_hidden.weight", QType::BF16, {2048, 2048});
        mtp.attention_hc      = bind_hc(binder, "mtp.layers.0.attn_hyper_connection.");
        mtp.attention         = bind_attention(binder, "mtp.layers.0.self_attn.");
        mtp.mlp_hc            = bind_hc(binder, "mtp.layers.0.mlp_hyper_connection.");
        mtp.moe               = bind_mtp_moe(binder, "mtp.layers.0.mlp.", Placement::Device);
        mtp.final_hc          = bind_final_hc(binder, "mtp.hyper_connection_mixer.");
    }
    // Same as MTP: the 35B recipe carries no DFlash2 objects, so the bindings stay unbound
    // (the Disabled placements only matter for recipes that ship the component).
    if (features.dflash2()) { out.bindings.dflash2 = bind_dflash2(binder, Placement::Device); }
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
