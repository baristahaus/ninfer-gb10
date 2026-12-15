#pragma once

#include "core/device.h"

#include "models/qwen4_35b_a3b/impl/config.h"
#include "models/qwen4_35b_a3b/impl/model.h"
#include <ninfer/models/qwen4_35b_a3b/package.h>
#include <ninfer/models/qwen3_8_flash_next/runtime.h>
#include <ninfer/ops/hyperconnection.h>
#include <ninfer/ops/flash_next_ple.h>
#include <ninfer/ops/flash_next_gdn.h>
#include <ninfer/ops/flash_next_qsa.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::models::qwen4_35b_a3b::detail {

using GraphExecutionProfile = qwen3_8_flash_next::GraphExecutionProfile;

struct Variant {
    using WeightsProfile                 = detail::WeightsProfile;
    using TextConfig                     = detail::TextConfig;
    using VisionConfig                   = detail::VisionConfig;
    using DFlashConfig                   = detail::DFlashConfig;
    using ModelView                      = RuntimeModelView;
    using FullAttentionProjectionWeights = ops::FlashNextQsaWeights;
    using GdnProjectionWeights           = qwen4_35b_a3b::GdnWeights;
    using PostMixerWeights               = MoeWeights;
    using MtpAttentionProjectionWeights  = ops::FlashNextQsaWeights;
    using MtpPostMixerWeights            = MoeWeights;
    using VisionWeights                  = qwen3_8_flash_next::VisionWeights;
    using GraphExecutionProfile          = detail::GraphExecutionProfile;

    static constexpr bool flash_next = true;
    // The 35B owns its post-mixer route (`ops::moe`, scope §5 S2), so the family runtime calls
    // `Variant::post_mixer_moe` instead of dispatching on the Flash-Next weight variant.
    static constexpr bool owns_post_mixer_route                = true;
    static constexpr float attention_scale                     = kAttentionScale;
    static constexpr float gdn_scale                           = kGdnScale;
    static constexpr std::uint32_t prefill_chunk_alignment     = kPrefillChunkAlignment;
    static constexpr std::uint32_t maximum_mtp_draft_tokens    = kMaximumMtpDraftTokens;
    static constexpr std::uint32_t maximum_dflash_draft_tokens = kMaximumDFlash2DraftTokens;
    static constexpr std::uint32_t maximum_context             = kNativeContext;
    // The 35B artifact carries the published DFlash2 companion (the `dflash2` component);
    // the v1 DFlash binder stays the placeholder shape and is refused, so the two paths are
    // split: only the DFlash2 schedule opens. Both are inert for an artifact without the
    // component because every allocation is additionally gated on the startup feature.
    static constexpr bool supports_dflash               = false;
    static constexpr bool supports_dflash2              = true;
    static constexpr std::int32_t draft_head_rows       = 248320;
    static constexpr std::int32_t draft_head_valid_rows = 248320;

    static void attention_projection(const Tensor&, const FullAttentionProjectionWeights&, Tensor&,
                                     Tensor&, Tensor&, Tensor&, qwen3_8_flash_next::TextPhase,
                                     MemoryArena&, CudaExecutionView execution);
    static void attention_output_projection(const Tensor&, const Weight&, Tensor&,
                                            qwen3_8_flash_next::TextPhase, MemoryArena&,
                                            CudaExecutionView execution);
    static void mtp_attention_projection(const Tensor&, const MtpAttentionProjectionWeights&,
                                         Tensor&, Tensor&, Tensor&, Tensor&, MemoryArena&,
                                         CudaExecutionView execution);
    static void mtp_kv_projection(const Tensor&, const MtpAttentionProjectionWeights&, Tensor&,
                                  Tensor&, MemoryArena&, CudaExecutionView execution);
    static void mtp_q_gate_projection(const Tensor&, const MtpAttentionProjectionWeights&, Tensor&,
                                      Tensor&, MemoryArena&, CudaExecutionView execution);
    static void gdn_input_projection(const Tensor&, const GdnProjectionWeights&, Tensor&, Tensor&,
                                     qwen3_8_flash_next::TextPhase, MemoryArena&,
                                     CudaExecutionView execution);
    static void gdn_input_projection_snapshot(const Tensor&, const GdnProjectionWeights&,
                                              const Tensor&, Tensor&, const Tensor&, const Tensor&,
                                              const Tensor&, Tensor&, Tensor&, Tensor&, Tensor&,
                                              qwen3_8_flash_next::TextPhase, MemoryArena&,
                                              CudaExecutionView execution);
    static void gdn_input_projection_record(const Tensor&, const GdnProjectionWeights&,
                                            const Tensor&, const Tensor&, const Tensor&,
                                            const Tensor&, Tensor&, Tensor&, Tensor&, Tensor&,
                                            Tensor&, qwen3_8_flash_next::TextPhase, MemoryArena&,
                                            CudaExecutionView execution);
    static void gdn_output_projection(const Tensor&, const Weight&, Tensor&,
                                      qwen3_8_flash_next::TextPhase, MemoryArena&,
                                      CudaExecutionView execution);
    static void gdn_norm_control_projection(const Tensor&, const Tensor&, float,
                                            const GdnProjectionWeights&, Tensor&, Tensor&, Tensor&,
                                            MemoryArena&, CudaExecutionView);
    static void post_mixer(const Tensor&, const PostMixerWeights&, Tensor&,
                           qwen3_8_flash_next::TextPhase, MemoryArena&,
                           CudaExecutionView execution);
    // The Flash-Next layer loop's MoE: writes the complete MoE contribution into `destination`
    // (overwrite contract — the hyper-column injection, not this hook, carries the residual).
    static void post_mixer_moe(const Tensor&, const PostMixerWeights&, Tensor&, MemoryArena&,
                               CudaExecutionView execution);
    static void mtp_post_mixer(const Tensor&, const MtpPostMixerWeights&, Tensor&, MemoryArena&,
                               CudaExecutionView execution);

    static void hyperconnection_repeat(const Tensor&, Tensor&, cudaStream_t);
    static void hyperconnection_add_repeated(const Tensor&, Tensor&, cudaStream_t);
    static void hyperconnection_mean(const Tensor&, Tensor&, cudaStream_t);
    static void hyperconnection_mix(const Tensor&, const ops::HyperConnectionWeights&, Tensor&,
                                    Tensor*, MemoryArena&, cudaStream_t,
                                    ops::Bf16GemmContext* = nullptr);
    static void hyperconnection_combine_mix(Tensor&, const Tensor&, const Tensor&,
                                            const ops::HyperConnectionWeights&, Tensor&, Tensor*,
                                            MemoryArena&, cudaStream_t,
                                            ops::Bf16GemmContext* = nullptr);
    static void hyperconnection_combine(Tensor&, const Tensor&, const Tensor&, cudaStream_t);

    static void flash_next_qsa(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                               const Tensor&, const FullAttentionProjectionWeights&,
                               PagedKVBatchLayerView, ops::CausalAttentionExecutionEnvelope,
                               Tensor&, MemoryArena&, cudaStream_t, ops::Bf16GemmContext* = nullptr,
                               ops::FlashNextQsaIndexControl = {});
    static void flash_next_gdn(const Tensor&, const GdnProjectionWeights&, const Tensor&, Tensor&,
                               const Tensor&, Tensor&, Tensor&, MemoryArena&, CudaExecutionView,
                               ops::Bf16GemmContext* = nullptr);
    static void flash_next_gdn_batch_update(const Tensor&, const GdnProjectionWeights&, Tensor&,
                                            Tensor&, const Tensor&, const Tensor&, Tensor&,
                                            MemoryArena&, cudaStream_t);
    static void flash_next_gdn_replay_record(const Tensor&, const GdnProjectionWeights&, Tensor&,
                                             Tensor&, const Tensor&, const Tensor&,
                                             GdnReplayRecordLayer, Tensor&, MemoryArena&,
                                             cudaStream_t,
                                             const ops::FlashNextGdnPendingFold* = nullptr);
    static void flash_next_ple(const Tensor&, const Tensor&, const ops::FlashNextPleWeights&,
                               const Tensor&, Tensor&, Tensor&, MemoryArena&, cudaStream_t,
                               ops::Bf16GemmContext* = nullptr);
    static void flash_next_ple_batch_update(const Tensor&, const Tensor&,
                                            const ops::FlashNextPleWeights&, Tensor&, const Tensor&,
                                            const Tensor&, const Tensor&, std::int32_t,
                                            std::int32_t, Tensor&, MemoryArena&, cudaStream_t,
                                            ops::Bf16GemmContext* = nullptr);
    static void flash_next_ple_replay_record(const Tensor&, const Tensor&,
                                             const ops::FlashNextPleWeights&, const Tensor&,
                                             const Tensor&, const Tensor&, std::int32_t,
                                             std::int32_t, Tensor&, Tensor&, MemoryArena&,
                                             cudaStream_t, ops::Bf16GemmContext* = nullptr);

    static std::size_t mtp_attention_projection_workspace_capacity_bytes(std::int32_t,
                                                                         std::int32_t);
    static std::size_t mtp_kv_projection_workspace_capacity_bytes(std::int32_t, std::int32_t);
    static std::size_t mtp_q_gate_projection_workspace_capacity_bytes(std::int32_t, std::int32_t);
    static std::size_t attention_projection_workspace_capacity_bytes(WeightsProfile,
                                                                     qwen3_8_flash_next::TextPhase,
                                                                     std::int32_t, std::int32_t);
    static std::size_t attention_output_projection_workspace_capacity_bytes(
        WeightsProfile, qwen3_8_flash_next::TextPhase, std::int32_t, std::int32_t);
    static std::size_t gdn_input_projection_workspace_capacity_bytes(WeightsProfile,
                                                                     qwen3_8_flash_next::TextPhase,
                                                                     std::int32_t, std::int32_t);
    static std::size_t gdn_input_projection_snapshot_workspace_capacity_bytes(
        WeightsProfile, qwen3_8_flash_next::TextPhase, std::int32_t, std::int32_t, std::int32_t);
    static std::size_t gdn_input_projection_record_workspace_capacity_bytes(
        WeightsProfile, qwen3_8_flash_next::TextPhase, std::int32_t, std::int32_t, std::int32_t);
    static std::size_t gdn_output_projection_workspace_capacity_bytes(WeightsProfile,
                                                                      qwen3_8_flash_next::TextPhase,
                                                                      std::int32_t, std::int32_t);
    static std::size_t gdn_norm_control_projection_workspace_capacity_bytes(std::int32_t,
                                                                            std::int32_t);
    static std::size_t post_mixer_workspace_capacity_bytes(WeightsProfile,
                                                           qwen3_8_flash_next::TextPhase,
                                                           std::int32_t, std::int32_t);
    static std::size_t mtp_post_mixer_workspace_capacity_bytes(std::int32_t, std::int32_t);

    static std::vector<GraphExecutionProfile> ordinary_graph_profiles(std::uint32_t);
    static std::vector<GraphExecutionProfile> mtp_graph_profiles(std::uint32_t, std::uint32_t);
    static std::vector<GraphExecutionProfile> dflash_graph_profiles(std::uint32_t, std::uint32_t,
                                                                    std::uint32_t);
};

} // namespace ninfer::models::qwen4_35b_a3b::detail
