#pragma once

#include "artifact/materializer.h"
#include "ninfer/ops/moe.h"
#include <variant>
#include "ninfer/ops/flash_next_gdn.h"
#include "ninfer/ops/flash_next_ple.h"
#include "ninfer/ops/flash_next_qsa.h"
#include "ninfer/ops/hyperconnection.h"
#include "models/qwen3_8_flash_next/impl/ple_table.h"
#include "models/qwen4_35b_a3b/impl/load_plan.h"
#include <ninfer/models/qwen4_35b_a3b/package.h>
#include <ninfer/models/qwen3_8_flash_next/frontend_resources.h>
#include <ninfer/models/qwen3_8_flash_next/model_view.h>
#include <ninfer/models/qwen3_8_flash_next/startup_features.h>
#include <ninfer/models/qwen3_8_flash_next/vision.h>

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <utility>

namespace ninfer::models::qwen4_35b_a3b {

using GdnWeights = ops::FlashNextGdnWeights;

// The post-mixer MoE on the general `ops::moe` route (slice S2). The Op takes operands and a
// profile; the profile is a pure function of the operands (bank geometry/formats and the
// shared-expert encodings), so it is derived once at view construction and carried beside the
// operands instead of being rebuilt per token. `sparse_moe` and `FlashNextMoeWeights` are no
// longer routes for this model: the 35B has no EXL3 route and the 125B keeps its own
// `flash_next_moe` dispatch (scope §8.2).
struct MoeWeights {
    ops::MoeWeights weights;
    ops::MoeProfile profile;
};

struct FullLayerWeights {
    Tensor input_norm;
    ops::HyperConnectionWeights attention_hc;
    ops::FlashNextQsaWeights projection;
    Tensor query_norm;
    Tensor key_norm;
    Weight output;
    Tensor post_attention_norm;
    bool has_ple = false;
    ops::FlashNextPleWeights ple{};
    ops::HyperConnectionWeights mlp_hc;
    MoeWeights post_mixer;
};

struct GdnLayerWeights {
    Tensor input_norm;
    ops::HyperConnectionWeights attention_hc;
    GdnWeights projection;
    Tensor convolution;
    Tensor norm;
    Weight output;
    Tensor post_attention_norm;
    bool has_ple = false;
    ops::FlashNextPleWeights ple{};
    ops::HyperConnectionWeights mlp_hc;
    MoeWeights post_mixer;
};

struct FinalHyperConnectionWeights {
    Tensor norm;
    Weight down;
    Weight up;
};

struct MtpWeights {
    Weight input_projection;
    Tensor embedding_norm;
    Tensor hidden_norm;
    Weight embedding_projection;
    Weight hidden_projection;
    Tensor input_norm;
    ops::HyperConnectionWeights attention_hc;
    ops::FlashNextQsaWeights attention;
    Tensor query_norm;
    Tensor key_norm;
    Weight output;
    Tensor post_attention_norm;
    ops::HyperConnectionWeights mlp_hc;
    MoeWeights moe;
    MoeWeights post_mixer;
    FinalHyperConnectionWeights final_hc;
    Tensor final_norm;
};

using EmptyDFlashWeights = qwen3_8_flash_next::DFlashWeights<0>;
// The 35B's published DFlash2 companion has five sliding-attention layers; the optional
// view is unset for an artifact that does not carry the component.
using DFlash2Weights = qwen3_8_flash_next::DFlash2Weights<5>;

struct OptimizedProposalWeights {
    Weight head;
    Tensor token_ids;
};

struct RuntimeModelView {
    using FullLayer = FullLayerWeights;
    using GdnLayer  = GdnLayerWeights;
    using MtpLayer  = MtpWeights;
    using DFlash    = EmptyDFlashWeights;

    std::uint64_t weight_bytes = 0;
    Weight token_embedding;
    std::array<FullLayerWeights, kFullAttentionLayers> full_layers;
    std::array<GdnLayerWeights, kGdnLayers> gdn_layers;
    FinalHyperConnectionWeights final_hc;
    Tensor final_norm;
    Weight output_head;
    qwen3_8_flash_next::StartupFeatures features;
    std::optional<OptimizedProposalWeights> optimized_proposal;
    std::optional<MtpWeights> mtp;
    std::optional<EmptyDFlashWeights> dflash;
    std::optional<DFlash2Weights> dflash2;
    std::optional<qwen3_8_flash_next::VisionWeights> vision;
    // The file-backed NF4 disk table (the 35B recipe's format) the host gather decodes.
    const qwen3_8_flash_next::PleNf4Table* ple_table = nullptr;
    // The package's PLE n-gram hash constants. The 35B parses its artifact's
    // frontend/ple_hash_controls resource at plan time and copies the parsed values in at
    // view construction (the baked kPleHashControls125B is only a placeholder default).
    qwen3_8_flash_next::PleHashControls ple_hash = qwen3_8_flash_next::kPleHashControls125B;
};

class LoadedModelData {
public:
    LoadedModelData(BindingPlan plan, artifact::MaterializedArtifact materialized);

    artifact::MaterializedArtifact backing;
    // The NF4 PLE disk table (host file-backed mappings), owned so RuntimeModelView's
    // ple_table pointer stays valid for the model's lifetime.
    std::unique_ptr<qwen3_8_flash_next::PleNf4Table> ple_nf4_table;
    // Decode-in-gather NVFP4 PLE route: the device BF16 one the consumer applies to the
    // rows whose scale_2 the host gather already folded in.
    std::optional<DeviceBuffer> ple_nvfp4_scale;
    // Load-time MoE composition: the [257,2048] router/shared-score control matrix and the Q8
    // shared-expert banks quantized from the artifact's BF16 shared expert, one entry per
    // MoE layer in model order.
    std::vector<DeviceBuffer> moe_storage;
    // The DFlash2 selector codebooks are stored Q8 row-split in the artifact and decoded to
    // the selector op's BF16 form once at load; Stage 2's Q8 selector port can consume the
    // stored form directly and drop this buffer.
    std::vector<DeviceBuffer> dflash2_storage;
    qwen3_8_flash_next::FrontendResources frontend;
    RuntimeModelView runtime;
};

namespace detail {
class LoadedModel::Impl {
public:
    Impl(WeightsProfile profile, BindingPlan plan, artifact::MaterializedArtifact materialized)
        : weights_profile(profile), data(std::move(plan), std::move(materialized)) {}

    WeightsProfile weights_profile;
    LoadedModelData data;
};
} // namespace detail

} // namespace ninfer::models::qwen4_35b_a3b
