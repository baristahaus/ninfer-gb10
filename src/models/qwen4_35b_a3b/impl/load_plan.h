#pragma once

#include "artifact/binder.h"
#include "artifact/placement.h"
#include <ninfer/models/qwen3_8_flash_next/startup_features.h>

#include <array>
#include <cstddef>

namespace ninfer::models::qwen4_35b_a3b {

inline constexpr char kModelId[]   = "qwen4-35b-a3b";
inline constexpr char kWeightsId[] = "nvfp4";
// TODO(binding): the 35B converter's PLE layer id — the 125B artifact carries its single
// PLE stage on layer 1; confirm the 35B recipe matches.
inline constexpr char kPleTableName[] =
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight";
inline constexpr std::size_t kTextLayers          = 40;
inline constexpr std::size_t kFullAttentionLayers = 10;
inline constexpr std::size_t kGdnLayers           = 30;

struct HyperConnectionPlan {
    artifact::ParameterReference block_inject;
    artifact::ParameterReference norm;
    artifact::ParameterReference down;
    artifact::ParameterReference up;
};

struct MoePlan {
    artifact::ParameterReference router;
    artifact::ParameterReference shared_gate;
    artifact::ParameterReference shared_up;
    artifact::ParameterReference shared_down;
    artifact::ParameterReference shared_scale;
    artifact::ParameterReference routed_gate_up;
    artifact::ParameterReference routed_gate_up_input_divisors;
    artifact::ParameterReference routed_down;
    artifact::ParameterReference routed_down_input_divisors;
    // EXL3 route: separate trellis banks for the routed gate and up projections; a set `exl3`
    // marks the route and `routed_down` carries the EXL3 down bank.
    artifact::ParameterReference exl3_gate;
    artifact::ParameterReference exl3_up;
    bool exl3 = false;
};

struct FullAttentionPlan {
    artifact::ParameterReference query_gate;
    artifact::ParameterReference key;
    artifact::ParameterReference value;
    artifact::ParameterReference output;
    artifact::ParameterReference query_norm;
    artifact::ParameterReference key_norm;
    artifact::ParameterReference index_query_key;
    artifact::ParameterReference index_query_norm;
    artifact::ParameterReference index_key_norm;
};

struct GdnPlan {
    artifact::ParameterReference a_log;
    artifact::ParameterReference dt_bias;
    artifact::ParameterReference convolution;
    artifact::ParameterReference a_projection;
    artifact::ParameterReference b_projection;
    artifact::ParameterReference query_key_value;
    artifact::ParameterReference output_gate;
    artifact::ParameterReference norm;
    artifact::ParameterReference output;
};

struct PlePlan {
    artifact::ParameterReference convolution;
    artifact::ParameterReference key_projection;
    artifact::ParameterReference convolution_norm;
    artifact::ParameterReference key_norm;
    artifact::ParameterReference query_norm;
    artifact::ParameterReference value_projection;
    // Vendor FP8 recipes carry a separate table-scale object; the NVFP4 recipe's
    // scale_2 word lives in the table payload, and this reference stays unset.
    artifact::ParameterReference embedding_scale;
    artifact::ParameterReference embedding_table;
    bool nvfp4_table = false;
};

struct TextLayerPlan {
    HyperConnectionPlan attention_hc;
    FullAttentionPlan attention{};
    GdnPlan gdn{};
    bool is_full_attention = false;
    bool has_ple           = false;
    PlePlan ple{};
    HyperConnectionPlan mlp_hc;
    MoePlan moe;
};

struct FinalHyperConnectionPlan {
    artifact::ParameterReference norm;
    artifact::ParameterReference down;
    artifact::ParameterReference up;
};

struct MtpPlan {
    artifact::ParameterReference embedding_norm;
    artifact::ParameterReference hidden_norm;
    artifact::ParameterReference embedding_projection;
    artifact::ParameterReference hidden_projection;
    HyperConnectionPlan attention_hc;
    FullAttentionPlan attention;
    HyperConnectionPlan mlp_hc;
    MoePlan moe;
    FinalHyperConnectionPlan final_hc;
};

struct DFlash2Plan {
    artifact::ParameterReference feature_projection;
    artifact::ParameterReference context_norm;
    artifact::ParameterReference final_norm;

    struct Layer {
        artifact::ParameterReference input_norm;
        artifact::ParameterReference post_attention_norm;
        artifact::ParameterReference query_key_value;
        artifact::ParameterReference context_key;
        artifact::ParameterReference context_value;
        artifact::ParameterReference query_norm;
        artifact::ParameterReference key_norm;
        artifact::ParameterReference output;
        artifact::ParameterReference attention_conv_base_kernel;
        artifact::ParameterReference attention_conv_kernel_projection;
        artifact::ParameterReference mlp_conv_base_kernel;
        artifact::ParameterReference mlp_conv_kernel_projection;
        artifact::ParameterReference mlp_gate_up;
        artifact::ParameterReference mlp_down;
    };

    std::array<Layer, 5> layers;
    artifact::ParameterReference selector_hidden_projection;
    artifact::ParameterReference selector_predecessor_codebook;
    artifact::ParameterReference selector_successor_codebook;
};

struct VisionPlan {
    artifact::ParameterReference patch_embedding;
    artifact::ParameterReference patch_embedding_bias;
    artifact::ParameterReference position_embedding;

    struct Layer {
        artifact::ParameterReference qkv;
        artifact::ParameterReference qkv_bias;
        artifact::ParameterReference output;
        artifact::ParameterReference output_bias;
        artifact::ParameterReference fc1;
        artifact::ParameterReference fc1_bias;
        artifact::ParameterReference fc2;
        artifact::ParameterReference fc2_bias;
        artifact::ParameterReference norm1_weight;
        artifact::ParameterReference norm1_bias;
        artifact::ParameterReference norm2_weight;
        artifact::ParameterReference norm2_bias;
    };

    std::array<Layer, 27> layers;
    artifact::ParameterReference merger_fc1;
    artifact::ParameterReference merger_fc1_bias;
    artifact::ParameterReference merger_fc2;
    artifact::ParameterReference merger_fc2_bias;
    artifact::ParameterReference merger_norm_weight;
    artifact::ParameterReference merger_norm_bias;
};

struct BindingPlan {
    qwen3_8_flash_next::StartupFeatures features;
    artifact::MappedRange ple_mapping;
    std::array<artifact::ObjectHandle, 6> frontend;
    artifact::ParameterReference token_embedding;
    std::array<TextLayerPlan, kTextLayers> text_layers;
    FinalHyperConnectionPlan final_hc;
    artifact::ParameterReference output_head;
    artifact::ParameterReference optimized_proposal_head;
    artifact::ParameterReference optimized_proposal_token_ids;
    MtpPlan mtp;
    DFlash2Plan dflash2;
    VisionPlan vision;
};

struct ArtifactLoadPlan {
    BindingPlan bindings;
    artifact::MappedRange ple_table;
    // Device-resident tensor objects the plan bound; callers turn them into PlacementRequests.
    std::vector<artifact::ObjectHandle> device_objects;
    // SP-4 tiered banks: the binder's tier state for the artifact's tier plan, fed to the
    // tier-aware materialization; empty for an untiered artifact.
    std::vector<artifact::TierPlanInput> tier_inputs;
    artifact::PreparedResources materialization;
};

ArtifactLoadPlan plan_artifact(artifact::Binder& binder,
                               qwen3_8_flash_next::StartupFeatures features = {});

} // namespace ninfer::models::qwen4_35b_a3b
