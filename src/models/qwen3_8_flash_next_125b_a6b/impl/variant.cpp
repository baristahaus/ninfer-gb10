#include "models/qwen3_8_flash_next_125b_a6b/impl/variant.h"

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

#define NINFER_QWEN38_FLASH_NEXT_VARIANT                                                           \
    ::ninfer::models::qwen3_8_flash_next_125b_a6b::detail::Variant
#define NINFER_QWEN38_FLASH_NEXT_RUNTIME_NS qwen3_8_flash_next_125b_a6b_runtime
#define NINFER_QWEN38_FLASH_NEXT            1
#include "models/qwen3_8_flash_next/impl/runtime/instantiate.h"
#undef NINFER_QWEN38_FLASH_NEXT

namespace ninfer::models::qwen3_8_flash_next_125b_a6b::detail {
namespace {

// QSA attends densely, without index scoring or selection, when a call's visible keys all fit the
// selected-token budget (ops::flash_next_qsa). A profile whose envelope fits therefore records a
// different node topology from one that does not, and owns a separate executable.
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

void Variant::attention_projection(const Tensor& hidden,
                                   const FullAttentionProjectionWeights& weights, Tensor& query,
                                   Tensor& gate, Tensor& key, Tensor& value,
                                   qwen3_8_flash_next::TextPhase, MemoryArena& workspace,
                                   CudaExecutionView execution) {
    cudaStream_t stream = execution.stream();
    ops::flash_next_project_query_gate(hidden, weights.query_gate, query, gate, workspace, stream);
    ops::linear(hidden, weights.key, key, execution);
    ops::linear(hidden, weights.value, value, execution);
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

void Variant::mtp_q_gate_projection(const Tensor& hidden,
                                    const MtpAttentionProjectionWeights& weights, Tensor& query,
                                    Tensor& gate, MemoryArena& workspace,
                                    CudaExecutionView execution) {
    cudaStream_t stream = execution.stream();
    ops::flash_next_project_query_gate(hidden, weights.query_gate, query, gate, workspace, stream);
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
    throw std::logic_error("Flash-Next GDN snapshot route is not bound to the Flash schedule");
}

void Variant::gdn_input_projection_record(const Tensor&, const GdnProjectionWeights&, const Tensor&,
                                          const Tensor&, const Tensor&, const Tensor&, Tensor&,
                                          Tensor&, Tensor&, Tensor&, Tensor&,
                                          qwen3_8_flash_next::TextPhase, MemoryArena&,
                                          CudaExecutionView execution) {
    throw std::logic_error("Flash-Next GDN record route is not bound to the Flash schedule");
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
    Tensor a   = workspace.alloc(DType::BF16, {48, hidden.ne[1]});
    Tensor b   = workspace.alloc(DType::BF16, {48, hidden.ne[1]});
    ops::linear(hidden, weights.a_projection, a, execution);
    ops::linear(hidden, weights.b_projection, b, execution);
    ops::gdn_gating(a, b, weights.a_log, weights.dt_bias, g, beta, execution.stream());
}

void Variant::post_mixer(const Tensor& hidden, const PostMixerWeights& weights, Tensor& residual,
                         qwen3_8_flash_next::TextPhase, MemoryArena& workspace,
                         CudaExecutionView execution) {
    cudaStream_t stream = execution.stream();
    auto scope          = workspace.scope();
    Tensor delta        = workspace.alloc(DType::BF16, {TextConfig::hidden, hidden.ne[1]});
    if (const auto* sparse = std::get_if<ops::SparseMoeWeights>(&weights)) {
        // sparse_moe's AddResidual epilogue adds the destination's incoming value, so the
        // zeroed scratch turns the epilogue into flash_next_moe's plain overwrite.
        CUDA_CHECK(cudaMemsetAsync(delta.data, 0, delta.bytes(), execution.stream()));
        ops::sparse_moe(hidden, *sparse, ops::SparseMoeEpilogue::AddResidual, delta, workspace,
                        execution.stream());
    } else {
        ops::flash_next_moe(hidden, std::get<ops::FlashNextMoeWeights>(weights), delta, workspace,
                            execution);
    }
    ops::residual_add(delta, residual, execution);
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
    return ops::flash_next_qsa_workspace_capacity_bytes(ops::FlashNextQsaGeometry::Flash2560_24x2,
                                                        last, static_cast<std::uint32_t>(last));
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
    return static_cast<std::size_t>(96) * last * sizeof(std::uint16_t);
}

std::size_t Variant::post_mixer_workspace_capacity_bytes(WeightsProfile profile,
                                                         qwen3_8_flash_next::TextPhase,
                                                         std::int32_t first, std::int32_t last) {
    const std::size_t delta = static_cast<std::size_t>(TextConfig::hidden) *
                              static_cast<std::size_t>(last) * sizeof(std::uint16_t);
    if (profile == WeightsProfile::Exl3) {
        // The sparse-MoE route takes this package's own bank geometry: a package built on the
        // 256-expert 2048/512 contract shape sizes for that shape instead of this one.
        return delta + ops::sparse_moe_workspace_capacity_bytes(
                           QType::EXL3, QType::EXL3, first, last,
                           ops::sparse_moe_shape(TextConfig::hidden, TextConfig::intermediate));
    }
    // This package's non-EXL3 post-mixer is the NVFP4 flash_next_moe route, whose bank shapes are
    // frozen to this geometry. A package binding routed experts in a groupwise-int codec instead
    // sizes through ops::sparse_moe_workspace_capacity_bytes with ops::sparse_moe_shape of its own
    // hidden and expert-intermediate widths.
    return delta + ops::flash_next_moe_workspace_capacity_bytes(last);
}

void Variant::flash_next_qsa(const Tensor& input, const Tensor& cache_positions,
                             const Tensor& rope_positions, const Tensor& valid_columns,
                             const Tensor& table_rows,
                             const FullAttentionProjectionWeights& weights,
                             PagedKVBatchLayerView cache,
                             ops::CausalAttentionExecutionEnvelope envelope, Tensor& destination,
                             MemoryArena& workspace, cudaStream_t stream,
                             ops::Bf16GemmContext* bf16_gemm,
                             ops::FlashNextQsaIndexControl index_control) {
    ops::flash_next_qsa(input, cache_positions, rope_positions, valid_columns, table_rows, weights,
                        cache, envelope, destination, workspace, stream, bf16_gemm, index_control);
}

void Variant::flash_next_gdn(const Tensor& input, const GdnProjectionWeights& weights,
                             const Tensor& convolution_state_in, Tensor& convolution_state_out,
                             const Tensor& recurrent_state_in, Tensor& recurrent_state_out,
                             Tensor& destination, MemoryArena& workspace,
                             CudaExecutionView execution, ops::Bf16GemmContext* bf16_gemm) {
    ops::flash_next_gdn(input, weights, convolution_state_in, convolution_state_out,
                        recurrent_state_in, recurrent_state_out, destination, workspace, execution,
                        bf16_gemm);
}

void Variant::flash_next_gdn_batch_update(const Tensor& input, const GdnProjectionWeights& weights,
                                          Tensor& convolution_states, Tensor& recurrent_states,
                                          const Tensor& source_slots,
                                          const Tensor& destination_slots, Tensor& destination,
                                          MemoryArena& workspace, cudaStream_t stream) {
    ops::flash_next_gdn_batch_update(input, weights, convolution_states, recurrent_states,
                                     source_slots, destination_slots, destination, workspace,
                                     stream);
}

void Variant::flash_next_gdn_replay_record(const Tensor& input, const GdnProjectionWeights& weights,
                                           Tensor& convolution_states, Tensor& recurrent_states,
                                           const Tensor& valid_columns, const Tensor& source_slots,
                                           GdnReplayRecordLayer records, Tensor& destination,
                                           MemoryArena& workspace, cudaStream_t stream,
                                           const ops::FlashNextGdnPendingFold* pending) {
    ops::flash_next_gdn_replay_record(input, weights, convolution_states, recurrent_states,
                                      valid_columns, source_slots, records, destination, workspace,
                                      stream, pending);
}

void Variant::flash_next_ple(const Tensor& hyper, const Tensor& gathered,
                             const ops::FlashNextPleWeights& weights, const Tensor& source_state,
                             Tensor& destination_state, Tensor& destination, MemoryArena& workspace,
                             cudaStream_t stream, ops::Bf16GemmContext* bf16_gemm) {
    ops::flash_next_ple(hyper, gathered, weights, source_state, destination_state, destination,
                        workspace, stream, bf16_gemm);
}

void Variant::flash_next_ple_batch_update(const Tensor& hyper, const Tensor& gathered,
                                          const ops::FlashNextPleWeights& weights, Tensor& states,
                                          const Tensor& valid_columns, const Tensor& source_slots,
                                          const Tensor& destination_slots, std::int32_t width,
                                          std::int32_t batch, Tensor& destination,
                                          MemoryArena& workspace, cudaStream_t stream,
                                          ops::Bf16GemmContext* bf16_gemm) {
    ops::flash_next_ple_batch_update(hyper, gathered, weights, states, valid_columns, source_slots,
                                     destination_slots, width, batch, destination, workspace,
                                     stream, bf16_gemm);
}

void Variant::flash_next_ple_replay_record(const Tensor& hyper, const Tensor& gathered,
                                           const ops::FlashNextPleWeights& weights,
                                           const Tensor& states, const Tensor& valid_columns,
                                           const Tensor& source_slots, std::int32_t width,
                                           std::int32_t batch, Tensor& records, Tensor& destination,
                                           MemoryArena& workspace, cudaStream_t stream,
                                           ops::Bf16GemmContext* bf16_gemm) {
    ops::flash_next_ple_replay_record(hyper, gathered, weights, states, valid_columns, source_slots,
                                      width, batch, records, destination, workspace, stream,
                                      bf16_gemm);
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

void Variant::hyperconnection_mix(const Tensor& hyper, const ops::HyperConnectionWeights& weights,
                                  Tensor& block_input, Tensor* injection, MemoryArena& workspace,
                                  cudaStream_t stream, ops::Bf16GemmContext* bf16_gemm) {
    ops::hyperconnection_mix(hyper, weights, block_input, injection, workspace, stream, bf16_gemm);
}

void Variant::hyperconnection_combine_mix(Tensor& hyper, const Tensor& previous_block_output,
                                          const Tensor& previous_injection,
                                          const ops::HyperConnectionWeights& weights,
                                          Tensor& block_input, Tensor* injection,
                                          MemoryArena& workspace, cudaStream_t stream,
                                          ops::Bf16GemmContext* bf16_gemm) {
    ops::hyperconnection_combine_mix(hyper, previous_block_output, previous_injection, weights,
                                     block_input, injection, workspace, stream, bf16_gemm);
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

} // namespace ninfer::models::qwen3_8_flash_next_125b_a6b::detail
