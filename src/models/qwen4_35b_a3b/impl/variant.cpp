#include "models/qwen4_35b_a3b/impl/variant.h"

#include "core/device.h"
#include "ninfer/ops/flash_next_qsa.h"
#include "ninfer/ops/hyperconnection.h"
#include "ninfer/ops/flash_next_ple.h"
#include "ninfer/ops/flash_next_gdn.h"
#include "ninfer/ops/gdn_gating.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/sparse_moe.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#define NINFER_QWEN38_FLASH_NEXT_VARIANT                                                           \
    ::ninfer::models::qwen4_35b_a3b::detail::Variant
#define NINFER_QWEN38_FLASH_NEXT_RUNTIME_NS qwen4_35b_a3b_runtime
#define NINFER_QWEN38_FLASH_NEXT            1
#include "models/qwen3_8_flash_next/impl/runtime/instantiate.h"
#undef NINFER_QWEN38_FLASH_NEXT

namespace ninfer::models::qwen4_35b_a3b::detail {
namespace {

// TODO(binding): the 35B leaf instantiations (HC bf16 h2048 norm_combine + FP8 mix, QSA 16/2
// ratio-8, GDN 16/32, PLE 128 NF4, MoE i512_e256) land with the leaf workers. Until then the
// frozen leaves refuse with a named error instead of running the 125B-tuned op shapes on a
// 35B artifact; the shape-generic leaves (dense linear, residual, rmsnorm, HC stream
// reshapes) keep their shared op entry points.
[[noreturn]] void pending_leaf(const char* leaf) {
    throw std::logic_error(std::string("Qwen4-35B leaf not bound yet: ") + leaf);
}

// QSA attends densely, without index scoring or selection, when a call's visible keys all fit the
// selected-token budget (ops::flash_next_qsa). A profile whose envelope fits therefore records a
// different node topology from one that does not, and owns a separate executable.
// TODO(binding): kFlashNextQsaSelectedTokens is the 125B ratio-12 budget; the 35B ratio-8
// indexer budget comes from the leaf worker's HeadGeometry<16,2> port — confirm or replace.
constexpr std::uint32_t kDenseQsa = 5;

bool dense_qsa(std::uint64_t max_visible_keys) {
    return max_visible_keys <= static_cast<std::uint64_t>(ops::kFlashNextQsaSelectedTokens);
}

std::vector<GraphExecutionProfile> profiles(std::uint32_t capacity) {
    if (capacity == 0) { return {}; }
    std::vector<GraphExecutionProfile> out;
    std::uint32_t begin = 0;
    for (const std::uint32_t frontier :
         {127U, 511U, 2047U, 8191U, 16383U, 32767U, 65535U, 131071U, 196607U}) {
        if (begin >= capacity) { break; }
        const std::uint32_t end = std::min(frontier, capacity - 1);
        const std::uint32_t topology_class =
            end <= 16383U ? 0U : (end <= 32767U ? 1U : (end <= 131071U ? 2U : 3U));
        out.push_back({begin, end, topology_class});
        begin = end + 1;
    }
    if (begin < capacity) { out.push_back({begin, capacity - 1, 3U}); }
    return out;
}

} // namespace

std::vector<GraphExecutionProfile> Variant::ordinary_graph_profiles(std::uint32_t capacity) {
    auto out = profiles(capacity);
    // Ordinary decode attends over at most the profile maximum plus the new token.
    for (GraphExecutionProfile& profile : out) {
        if (dense_qsa(static_cast<std::uint64_t>(profile.max) + 1ULL)) {
            profile.topology_class = kDenseQsa;
        }
    }
    return out;
}

std::vector<GraphExecutionProfile> Variant::mtp_graph_profiles(std::uint32_t capacity,
                                                               std::uint32_t draft_window) {
    if (draft_window == 0) { return {}; }
    auto out = profiles(capacity);
    // A profile's executable may be updated only to definitions of the same node topology. The MTP
    // schedule changes topology where ordinary single-token decode does not:
    // - between the 65K and 131K envelopes (the four-token verify/draft schedule);
    // - where the verify envelope (profile maximum + K + 1, clamped to the capacity like the
    //   Program's envelope) fits the QSA budget and QSA attends densely.
    for (GraphExecutionProfile& profile : out) {
        const std::uint64_t verify_visible = std::min<std::uint64_t>(
            capacity, static_cast<std::uint64_t>(profile.max) + draft_window + 1ULL);
        if (dense_qsa(verify_visible)) {
            profile.topology_class = kDenseQsa;
        } else if (profile.max > 65535U) {
            profile.topology_class = profile.max <= 131071U ? 3U : 4U;
        }
    }
    return out;
}

std::vector<GraphExecutionProfile> Variant::dflash_graph_profiles(std::uint32_t capacity,
                                                                  std::uint32_t draft_window,
                                                                  std::uint32_t batch_size) {
    if (draft_window == 0 || batch_size == 0) { return {}; }
    auto out = profiles(capacity);
    // The DFlash round shares the target verify's node-topology transitions with the MTP round
    // (the four-token verify/draft schedule between the 65K and 131K envelopes, and QSA going
    // dense where the verify envelope fits its budget), and its own draft schedule is fixed at
    // startup, so the topology classes carry over unchanged.
    for (GraphExecutionProfile& profile : out) {
        const std::uint64_t verify_visible = std::min<std::uint64_t>(
            capacity, static_cast<std::uint64_t>(profile.max) + draft_window + 1ULL);
        if (dense_qsa(verify_visible)) {
            profile.topology_class = kDenseQsa;
        } else if (profile.max > 65535U) {
            profile.topology_class = profile.max <= 131071U ? 3U : 4U;
        }
    }
    return out;
}

void Variant::attention_projection(const Tensor&, const FullAttentionProjectionWeights&,
                                   Tensor&, Tensor&, Tensor&, Tensor&,
                                   qwen3_8_flash_next::TextPhase, MemoryArena&,
                                   CudaExecutionView) {
    pending_leaf("QSA query/gate projection (16/2 ratio-8)");
}

void Variant::attention_output_projection(const Tensor& attention, const Weight& weight,
                                          Tensor& residual, qwen3_8_flash_next::TextPhase,
                                          MemoryArena& workspace, CudaExecutionView execution) {
    cudaStream_t stream = execution.stream();
    auto scope          = workspace.scope();
    Tensor delta        = workspace.alloc(DType::BF16, {weight.n, attention.ne[1]});
    ops::linear(attention, weight, delta, execution);
    ops::residual_add(delta, residual, execution);
}

void Variant::mtp_attention_projection(const Tensor& hidden,
                                       const MtpAttentionProjectionWeights& weights, Tensor& query,
                                       Tensor& gate, Tensor& key, Tensor& value,
                                       MemoryArena& workspace, CudaExecutionView execution) {
    cudaStream_t stream = execution.stream();
    attention_projection(hidden, weights, query, gate, key, value,
                         qwen3_8_flash_next::TextPhase::Verify, workspace, execution);
}

void Variant::mtp_kv_projection(const Tensor& hidden, const MtpAttentionProjectionWeights& weights,
                                Tensor& key, Tensor& value, MemoryArena&,
                                CudaExecutionView execution) {
    cudaStream_t stream = execution.stream();
    ops::linear(hidden, weights.key, key, execution);
    ops::linear(hidden, weights.value, value, execution);
}

void Variant::mtp_q_gate_projection(const Tensor&, const MtpAttentionProjectionWeights&, Tensor&,
                                    Tensor&, MemoryArena&, CudaExecutionView) {
    pending_leaf("QSA query/gate projection (16/2 ratio-8, MTP)");
}

void Variant::gdn_input_projection(const Tensor& hidden, const GdnProjectionWeights& weights,
                                   Tensor& qkv, Tensor& output_gate, qwen3_8_flash_next::TextPhase,
                                   MemoryArena&, CudaExecutionView execution) {
    cudaStream_t stream = execution.stream();
    ops::linear(hidden, weights.query_key_value, qkv, execution);
    ops::linear(hidden, weights.output_gate, output_gate, execution);
}

void Variant::gdn_input_projection_snapshot(const Tensor&, const GdnProjectionWeights&,
                                            const Tensor&, Tensor&, const Tensor&, const Tensor&,
                                            const Tensor&, Tensor&, Tensor&, Tensor&, Tensor&,
                                            qwen3_8_flash_next::TextPhase, MemoryArena&,
                                            CudaExecutionView execution) {
    throw std::logic_error("Qwen4-35B GDN snapshot route is not bound to the Flash schedule");
}

void Variant::gdn_input_projection_record(const Tensor&, const GdnProjectionWeights&, const Tensor&,
                                          const Tensor&, const Tensor&, const Tensor&, Tensor&,
                                          Tensor&, Tensor&, Tensor&, Tensor&,
                                          qwen3_8_flash_next::TextPhase, MemoryArena&,
                                          CudaExecutionView execution) {
    throw std::logic_error("Qwen4-35B GDN record route is not bound to the Flash schedule");
}

void Variant::gdn_output_projection(const Tensor& hidden, const Weight& weight, Tensor& residual,
                                    qwen3_8_flash_next::TextPhase phase, MemoryArena& workspace,
                                    CudaExecutionView execution) {
    cudaStream_t stream = execution.stream();
    attention_output_projection(hidden, weight, residual, phase, workspace, execution);
}

void Variant::gdn_norm_control_projection(const Tensor& residual, const Tensor& norm_weight,
                                          float eps, const GdnProjectionWeights& weights,
                                          Tensor& hidden, Tensor& g, Tensor& beta,
                                          MemoryArena& workspace, CudaExecutionView execution) {
    ops::rmsnorm(residual, norm_weight, eps, true, hidden, execution);
    auto scope = workspace.scope();
    // The gating projections have one row per GDN value head (32), derived as
    // 2 * gdn_value_heads = 64 rows of workspace (125B: 2 * 48 = 96).
    Tensor a   = workspace.alloc(DType::BF16, {TextConfig::gdn_value_heads, hidden.ne[1]});
    Tensor b   = workspace.alloc(DType::BF16, {TextConfig::gdn_value_heads, hidden.ne[1]});
    ops::linear(hidden, weights.a_projection, a, execution);
    ops::linear(hidden, weights.b_projection, b, execution);
    ops::gdn_gating(a, b, weights.a_log, weights.dt_bias, g, beta, execution.stream());
}

void Variant::post_mixer(const Tensor&, const PostMixerWeights&, Tensor&,
                         qwen3_8_flash_next::TextPhase, MemoryArena&, CudaExecutionView) {
    pending_leaf("MoE post-mixer (256 experts x 512, NVFP4 A16/A4)");
}

void Variant::mtp_post_mixer(const Tensor& hidden, const MtpPostMixerWeights& weights,
                             Tensor& residual, MemoryArena& workspace,
                             CudaExecutionView execution) {
    cudaStream_t stream = execution.stream();
    post_mixer(hidden, weights, residual, qwen3_8_flash_next::TextPhase::Verify, workspace,
               execution);
}

std::size_t Variant::mtp_attention_projection_workspace_capacity_bytes(std::int32_t first,
                                                                       std::int32_t last) {
    return ops::flash_next_qsa_workspace_capacity_bytes(last, static_cast<std::uint32_t>(last));
}

std::size_t Variant::mtp_kv_projection_workspace_capacity_bytes(std::int32_t, std::int32_t) {
    return 0;
}

std::size_t Variant::mtp_q_gate_projection_workspace_capacity_bytes(std::int32_t,
                                                                    std::int32_t last) {
    return ops::flash_next_query_gate_workspace_capacity_bytes(last);
}

std::size_t Variant::attention_projection_workspace_capacity_bytes(WeightsProfile,
                                                                   qwen3_8_flash_next::TextPhase,
                                                                   std::int32_t,
                                                                   std::int32_t last) {
    return ops::flash_next_query_gate_workspace_capacity_bytes(last);
}

std::size_t Variant::attention_output_projection_workspace_capacity_bytes(
    WeightsProfile, qwen3_8_flash_next::TextPhase, std::int32_t, std::int32_t last) {
    return static_cast<std::size_t>(TextConfig::hidden) * last * sizeof(std::uint16_t);
}

std::size_t Variant::gdn_input_projection_workspace_capacity_bytes(WeightsProfile,
                                                                   qwen3_8_flash_next::TextPhase,
                                                                   std::int32_t, std::int32_t) {
    return 0;
}

std::size_t Variant::gdn_input_projection_snapshot_workspace_capacity_bytes(
    WeightsProfile, qwen3_8_flash_next::TextPhase, std::int32_t, std::int32_t, std::int32_t) {
    return 0;
}

std::size_t Variant::gdn_input_projection_record_workspace_capacity_bytes(
    WeightsProfile, qwen3_8_flash_next::TextPhase, std::int32_t, std::int32_t, std::int32_t) {
    return 0;
}

std::size_t Variant::gdn_output_projection_workspace_capacity_bytes(
    WeightsProfile p, qwen3_8_flash_next::TextPhase ph, std::int32_t first, std::int32_t last) {
    return attention_output_projection_workspace_capacity_bytes(p, ph, first, last);
}

std::size_t Variant::gdn_norm_control_projection_workspace_capacity_bytes(std::int32_t,
                                                                          std::int32_t last) {
    // The a/b gating tensors: 2 * gdn_value_heads rows (2 * 32 = 64; 125B: 2 * 48 = 96).
    return static_cast<std::size_t>(2 * TextConfig::gdn_value_heads) * last *
           sizeof(std::uint16_t);
}

std::size_t Variant::post_mixer_workspace_capacity_bytes(WeightsProfile profile,
                                                         qwen3_8_flash_next::TextPhase,
                                                         std::int32_t first, std::int32_t last) {
    const std::size_t delta = static_cast<std::size_t>(TextConfig::hidden) *
                              static_cast<std::size_t>(last) * sizeof(std::uint16_t);
    if (profile == WeightsProfile::Exl3) {
        // TODO(binding): the 35B routes are NVFP4 A16/A4; the EXL3 trellis route is not a 35B
        // recipe. kSparseMoe125B is the only registered sparse-MoE shape today — replace with
        // a 35B shape constant if an EXL3 35B recipe ever lands.
        return delta + ops::sparse_moe_workspace_capacity_bytes(QType::EXL3, QType::EXL3, first,
                                                                last, ops::kSparseMoe125B);
    }
    return delta + ops::flash_next_moe_workspace_capacity_bytes(last);
}

void Variant::flash_next_qsa(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                             const Tensor&, const FullAttentionProjectionWeights&,
                             PagedKVBatchLayerView, ops::CausalAttentionExecutionEnvelope, Tensor&,
                             MemoryArena&, cudaStream_t, ops::Bf16GemmContext*,
                             ops::FlashNextQsaIndexControl) {
    pending_leaf("QSA sparse attention (16/2 ratio-8)");
}

void Variant::flash_next_gdn(const Tensor&, const GdnProjectionWeights&, const Tensor&, Tensor&,
                             const Tensor&, Tensor&, Tensor&, MemoryArena&, CudaExecutionView,
                             ops::Bf16GemmContext*) {
    pending_leaf("GDN mixer (16 key / 32 value heads)");
}

void Variant::flash_next_gdn_batch_update(const Tensor&, const GdnProjectionWeights&, Tensor&,
                                          Tensor&, const Tensor&, const Tensor&, Tensor&,
                                          MemoryArena&, cudaStream_t) {
    pending_leaf("GDN batch update (16 key / 32 value heads)");
}

void Variant::flash_next_gdn_replay_record(const Tensor&, const GdnProjectionWeights&, Tensor&,
                                           Tensor&, const Tensor&, const Tensor&,
                                           GdnReplayRecordLayer, Tensor&, MemoryArena&,
                                           cudaStream_t, const ops::FlashNextGdnPendingFold*) {
    pending_leaf("GDN replay-record (16 key / 32 value heads)");
}

void Variant::flash_next_ple(const Tensor&, const Tensor&, const ops::FlashNextPleWeights&,
                             const Tensor&, Tensor&, Tensor&, MemoryArena&, cudaStream_t,
                             ops::Bf16GemmContext*) {
    pending_leaf("PLE gather stage (128-wide NF4)");
}

void Variant::flash_next_ple_batch_update(const Tensor&, const Tensor&,
                                          const ops::FlashNextPleWeights&, Tensor&, const Tensor&,
                                          const Tensor&, const Tensor&, std::int32_t,
                                          std::int32_t, Tensor&, MemoryArena&, cudaStream_t,
                                          ops::Bf16GemmContext*) {
    pending_leaf("PLE batch update (128-wide NF4)");
}

void Variant::flash_next_ple_replay_record(const Tensor&, const Tensor&,
                                           const ops::FlashNextPleWeights&, const Tensor&,
                                           const Tensor&, const Tensor&, std::int32_t,
                                           std::int32_t, Tensor&, Tensor&, MemoryArena&,
                                           cudaStream_t, ops::Bf16GemmContext*) {
    pending_leaf("PLE replay-record (128-wide NF4)");
}

void Variant::hyperconnection_repeat(const Tensor& input, Tensor& hyper, cudaStream_t stream) {
    ops::hyperconnection_repeat(input, hyper, stream);
}

void Variant::hyperconnection_add_repeated(const Tensor& embedding, Tensor& hyper,
                                           cudaStream_t stream) {
    ops::hyperconnection_add_repeated(embedding, hyper, stream);
}

void Variant::hyperconnection_mean(const Tensor& hyper, Tensor& out, cudaStream_t stream) {
    ops::hyperconnection_mean(hyper, out, stream);
}

void Variant::hyperconnection_mix(const Tensor&, const ops::HyperConnectionWeights&, Tensor&,
                                  Tensor*, MemoryArena&, cudaStream_t, ops::Bf16GemmContext*) {
    pending_leaf("HyperConnection mix (h2048 norm_combine + FP8 mix)");
}

void Variant::hyperconnection_combine_mix(Tensor&, const Tensor&, const Tensor&,
                                          const ops::HyperConnectionWeights&, Tensor&, Tensor*,
                                          MemoryArena&, cudaStream_t, ops::Bf16GemmContext*) {
    pending_leaf("HyperConnection combine-mix (h2048 norm_combine + FP8 mix)");
}

void Variant::hyperconnection_combine(Tensor& hyper, const Tensor& block_output,
                                      const Tensor& injection, cudaStream_t stream) {
    ops::hyperconnection_combine(hyper, block_output, injection, stream);
}

std::size_t Variant::mtp_post_mixer_workspace_capacity_bytes(std::int32_t first,
                                                             std::int32_t last) {
    // The MTP banks' route (native flash_next_moe or EXL3 sparse_moe) is a load-time choice
    // this signature cannot see; size for whichever route the artifact binds.
    const std::size_t nvfp4 = post_mixer_workspace_capacity_bytes(
        WeightsProfile::Nvfp4, qwen3_8_flash_next::TextPhase::Verify, first, last);
    const std::size_t exl3 = post_mixer_workspace_capacity_bytes(
        WeightsProfile::Exl3, qwen3_8_flash_next::TextPhase::Verify, first, last);
    return std::max(nvfp4, exl3);
}

} // namespace ninfer::models::qwen4_35b_a3b::detail
