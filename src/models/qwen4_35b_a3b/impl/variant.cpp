#include "models/qwen4_35b_a3b/impl/variant.h"

#include "core/device.h"
#include "ninfer/ops/flash_next_qsa.h"
#include "ninfer/ops/hyperconnection.h"
#include "ninfer/ops/flash_next_ple.h"
#include "ninfer/ops/flash_next_gdn.h"
#include "ninfer/ops/gdn_gating.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/moe.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#define NINFER_QWEN38_FLASH_NEXT_VARIANT    ::ninfer::models::qwen4_35b_a3b::detail::Variant
#define NINFER_QWEN38_FLASH_NEXT_RUNTIME_NS qwen4_35b_a3b_runtime
#define NINFER_QWEN38_FLASH_NEXT            1
#include "models/qwen3_8_flash_next/impl/runtime/instantiate.h"
#undef NINFER_QWEN38_FLASH_NEXT

namespace ninfer::models::qwen4_35b_a3b::detail {
namespace {

// TODO(binding): the HC bf16 h2048 (norm_combine + FP8 mix), PLE 128 NF4 and MoE i512_e256
// leaf instantiations land with the leaf workers. Until then those frozen leaves refuse with
// a named error instead of running the 125B-tuned op shapes on a 35B artifact; the
// geometry-dispatching leaves (GDN 16/32, QSA 16/2 ratio-8) and the shape-generic leaves
// (dense linear, residual, rmsnorm, HC stream reshapes) keep their shared op entry points.
[[noreturn]] void pending_leaf(const char* leaf) {
    throw std::logic_error(std::string("Qwen4-35B leaf not bound yet: ") + leaf);
}

// QSA attends densely, without index scoring or selection, when a call's visible keys all fit the
// selected-token budget (ops::flash_next_qsa). The budget is the op's registered constant,
// shared by every head geometry the op dispatches over (12/1, 24/2, 16/2), so no per-geometry
// seam is needed here. A profile whose envelope fits therefore records a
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
    // The query/gate projection dispatches on the registered head geometry from the packed
    // rows; 35B is the 16/2 ratio-8 instantiation.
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
    Tensor a = workspace.alloc(DType::BF16, {TextConfig::gdn_value_heads, hidden.ne[1]});
    Tensor b = workspace.alloc(DType::BF16, {TextConfig::gdn_value_heads, hidden.ne[1]});
    ops::linear(hidden, weights.a_projection, a, execution);
    ops::linear(hidden, weights.b_projection, b, execution);
    ops::gdn_gating(a, b, weights.a_log, weights.dt_bias, g, beta, execution.stream());
}

namespace {
// The MoE contribution into `destination`. Both call sites want a plain overwrite (the
// destination's incoming value is never part of the result), so the Op's Write epilogue is the
// contract: it stores the full output and reads no old destination. The earlier shape zeroed the
// destination with a 4 KB `cudaMemsetAsync` before every layer and then used AddResidual; on the
// decode graph that memset was a side-stream node with two cross-stream dependencies per layer.
// Routing, the top-k order, the softmax and the shared gate all live inside the fused Op now
// (`ops::moe`, scope §5 S2).
void moe_into(const Tensor& hidden, const Variant::PostMixerWeights& weights, Tensor& destination,
              MemoryArena& workspace, CudaExecutionView execution) {
    // The Op takes its scratch from the arena's current cursor and requires that cursor to be
    // 256-aligned. The layer loop's per-token scratch is not a multiple of 256, so realign here:
    // an allocation at the arena's default 256 alignment always ends on a 256 boundary. The
    // per-phase scratch term reserves this pad (`post_mixer_workspace_capacity_bytes`).
    (void)workspace.alloc_bytes(256);
    ops::topk_softmax_swiglu_moe(hidden, weights.profile, weights.weights, ops::ExpertSubset{},
                                 ops::MoeEpilogue::Write, destination, workspace, execution);
}
} // namespace

void Variant::post_mixer(const Tensor& hidden, const PostMixerWeights& weights, Tensor& residual,
                         qwen3_8_flash_next::TextPhase, MemoryArena& workspace,
                         CudaExecutionView execution) {
    auto scope   = workspace.scope();
    Tensor delta = workspace.alloc(DType::BF16, {TextConfig::hidden, hidden.ne[1]});
    moe_into(hidden, weights, delta, workspace, execution);
    ops::residual_add(delta, residual, execution);
}

void Variant::post_mixer_moe(const Tensor& hidden, const PostMixerWeights& weights,
                             Tensor& destination, MemoryArena& workspace,
                             CudaExecutionView execution) {
    // The Flash-Next layer loop's MoE: the hyper-column injection carries the residual, so the
    // Op's result lands in `destination` and nothing else is touched.
    moe_into(hidden, weights, destination, workspace, execution);
}

void Variant::mtp_post_mixer(const Tensor&, const MtpPostMixerWeights&, Tensor&, MemoryArena&,
                             CudaExecutionView) {
    // The 35B recipe emits no MTP component (plan_artifact refuses the feature), so this
    // hook never binds; refuse by name rather than run a foreign bank shape.
    throw std::logic_error("Qwen4-35B artifact has no mtp component");
}

std::size_t Variant::mtp_attention_projection_workspace_capacity_bytes(std::int32_t first,
                                                                       std::int32_t last) {
    return ops::flash_next_qsa_workspace_capacity_bytes(ops::FlashNextQsaGeometry::Flash2048_16x2,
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
    // The a/b gating tensors: 2 * gdn_value_heads rows (2 * 32 = 64; 125B: 2 * 48 = 96).
    return static_cast<std::size_t>(2 * TextConfig::gdn_value_heads) * last * sizeof(std::uint16_t);
}

std::size_t Variant::post_mixer_workspace_capacity_bytes(WeightsProfile,
                                                         qwen3_8_flash_next::TextPhase,
                                                         std::int32_t first, std::int32_t last) {
    const std::size_t delta = static_cast<std::size_t>(TextConfig::hidden) *
                              static_cast<std::size_t>(last) * sizeof(std::uint16_t);
    // The shared expert is always the Q8 row-split bank the load-time quantization emits.
    constexpr ops::SwiGLUProfile shared{.hidden         = TextConfig::hidden,
                                        .intermediate   = TextConfig::intermediate,
                                        .gate_up_type   = QType::Q8_G32_FP16,
                                        .down_type      = QType::Q8_G32_FP16,
                                        .gate_up_layout = QuantLayout::RowSplit,
                                        .down_layout    = QuantLayout::RowSplit};
    // One capacity query has to cover every artifact this package serves, and the grouped
    // expert kernel's layout differs between the routes, so the answer is the maximum of the
    // registered profiles: the q8/q8 and q4/q5 row-split pairs and, since S3 registered the
    // h2048_i512_e256_k8 block-scaled profile, the rank-3 NVFP4 bank.
    // The trailing 256 is the realignment pad `moe_into` takes from the arena so the Op's
    // scratch begins on the 256-byte boundary its workspace contract requires.
    const auto capacity = [&](ops::SwiGLUProfile routed_ffn) {
        const ops::MoeProfile profile{
            .routed = ops::RoutedSwiGLUProfile{.ffn     = routed_ffn,
                                               .experts = TextConfig::moe_experts,
                                               .top_k   = TextConfig::moe_top_k},
            .shared = shared};
        return ops::topk_softmax_swiglu_moe_workspace_capacity_bytes(
            profile, ops::ExpertSubsetKind::All, ops::MoeEpilogue::Write, first, last);
    };
    const auto row_split = [&](QType gate_up, QType down) {
        return ops::SwiGLUProfile{.hidden         = TextConfig::hidden,
                                  .intermediate   = TextConfig::intermediate,
                                  .gate_up_type   = gate_up,
                                  .down_type      = down,
                                  .gate_up_layout = QuantLayout::RowSplit,
                                  .down_layout    = QuantLayout::RowSplit};
    };
    return delta +
           std::max({capacity(row_split(QType::Q4_G64_FP16, QType::Q5_G64_FP16)),
                     capacity(row_split(QType::Q8_G32_FP16, QType::Q8_G32_FP16)),
                     capacity(ops::SwiGLUProfile{.hidden         = TextConfig::hidden,
                                                 .intermediate   = TextConfig::intermediate,
                                                 .gate_up_type   = QType::NVFP4,
                                                 .down_type      = QType::NVFP4,
                                                 .gate_up_layout = QuantLayout::BlockScaleK16M128x4,
                                                 .down_layout    = QuantLayout::BlockScaleK16M128x4,
                                                 .gate_up_policy = ops::LinearPolicy::AllowA4,
                                                 .down_policy    = ops::LinearPolicy::AllowA4})}) +
           256;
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
    // The QSA block dispatches on the registered head geometry (16/2 for the 35B).
    ops::flash_next_qsa(input, cache_positions, rope_positions, valid_columns, table_rows, weights,
                        cache, envelope, destination, workspace, stream, bf16_gemm, index_control);
}

void Variant::flash_next_gdn(const Tensor& input, const GdnProjectionWeights& weights,
                             const Tensor& convolution_state_in, Tensor& convolution_state_out,
                             const Tensor& recurrent_state_in, Tensor& recurrent_state_out,
                             Tensor& destination, MemoryArena& workspace,
                             CudaExecutionView execution, ops::Bf16GemmContext* bf16_gemm) {
    // The GDN block selects its registered instantiation from the exact operand shapes;
    // 35B is the 2048-hidden, 16 key / 32 value head, 8192-channel geometry.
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
    // The MTP hook refuses (no 35B MTP component); the capacity still sizes the same native
    // route the plan structure binds, so planning never sees a foreign shape.
    return post_mixer_workspace_capacity_bytes(WeightsProfile::Nvfp4,
                                               qwen3_8_flash_next::TextPhase::Verify, first, last);
}

} // namespace ninfer::models::qwen4_35b_a3b::detail
