#pragma once
#include "models/qwen3_8_flash_next/impl/runtime/instance.h"
// Qwen3.8 family runtime implementation; instantiated only by exact variants.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "ninfer/ops/gdn_replay.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sliding_window_attention.h"
#include "ninfer/ops/softmax_attention.h"
#include "models/qwen3_8_flash_next/impl/runtime/dflash_context.h"
#include "models/qwen3_8_flash_next/impl/runtime/text_context.h"
#include "models/qwen3_8_flash_next/impl/runtime/vision_context.h"
#include "models/qwen3_8_flash_next/impl/runtime/vision_prefill.h"
#include <ninfer/models/qwen3_8_flash_next/decoder_state.h>
#include <ninfer/models/qwen3_8_flash_next/prepared_prompt.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>

namespace ninfer::models::qwen3_8_flash_next::detail::NINFER_QWEN38_FLASH_NEXT_RUNTIME_NS::
    schedule {

using qwen3_8_flash_next::PreparedPromptData;
using qwen3_8_flash_next::PromptModality;

struct ExecutionCore {
    DeviceContext& device;
    const LoadedModelData& model;
    MemoryArena& work;
    LinearAttentionStatePool& linear_attention;
    Tensor* ple_state;
    Tensor* ple_records;
    const GdnReplayRecords* replay_records;
    qwen3_8_flash_next::RoundState& io;
    Tensor& prefill_hidden;
    std::uint32_t prefill_chunk;
    ProposalHead proposal_head;
    Tensor* mtp_prefill_hidden            = nullptr;
    Tensor* mtp_continuation_hidden_store = nullptr;
    ops::Bf16GemmContext* bf16_gemm       = nullptr;
};

struct PrefillContext {
    ExecutionCore execution;
    qwen3_8_flash_next::PagedKVCacheView text_kv;
    qwen3_8_flash_next::PagedKVCacheView mtp_kv;
    const qwen3_8_flash_next::PagedKVCache& text_cache;
    const qwen3_8_flash_next::PagedKVCache* mtp_cache;
    DFlashPersistentState* dflash;
    std::uint32_t text_kv_base;
    const ops::SamplingConfig* sampling;
    Tensor* rewrite_checkpoint_hidden;
    Tensor* rewrite_checkpoint_mtp_hidden;
    std::int32_t state_source_slot                                     = 0;
    std::int32_t state_destination_slot                                = 0;
    std::uint32_t mtp_proposal_extent                                  = 0;
    const qwen3_8_flash_next::DFlashDecodeIngress* dflash_host_ingress = nullptr;
};

struct OrdinaryBatchContext {
    ExecutionCore execution;
    const qwen3_8_flash_next::PagedKVCache& text_cache;
    qwen3_8_flash_next::OrdinaryDecodeState& frame;
    const qwen3_8_flash_next::OrdinaryDecodeIngress& host_ingress;
    qwen3_8_flash_next::OrdinaryDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    const Tensor* ple_embeddings = nullptr;
    // The host PLE gather stage (Flash-Next): when bound, the round publishes its column's row IDs
    // at its head and waits for the staged rows before its first PLE consumer, so the host gather
    // runs under the layers that precede that consumer instead of on the token boundary. When
    // null, the host stages the row itself before the launch (the pre-stage path).
    ops::FlashNextPleStageMailbox* ple_stage_mailbox    = nullptr;
    const void* ple_stage_staging                       = nullptr;
    const qwen3_8_flash_next::PleHashControls* ple_hash = nullptr;
};

struct MtpBatchContext {
    ExecutionCore execution;
    const qwen3_8_flash_next::PagedKVCache& text_cache;
    const qwen3_8_flash_next::PagedKVCache& mtp_cache;
    // The device ingress frame persists across rounds: each round advances it for the next
    // round (mtp_advance_round) and echoes it to host_frame; the host uploads a frame only when
    // its own differs from that echo.
    qwen3_8_flash_next::MtpDecodeState& frame;
    qwen3_8_flash_next::MtpDecodeIngress& host_frame;
    qwen3_8_flash_next::MtpDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    const Tensor* ple_embeddings = nullptr;
    // The previous round's deferred commits (frame.pending_folds, first pending_fold_rows record
    // rows; zero rows folds nothing). The round head copies those record rows into
    // pending_snapshot and folds the PLE commits; the verify folds the GDN commits into each
    // row's states as it reads them (flash_next_gdn_replay_record with a pending fold). That
    // requires every pending entry to name, in place, the state slot of one row of this round;
    // the Program settles deferred folds on the host before any round where that does not hold.
    const GdnReplayRecords* pending_snapshot = nullptr;
    std::int32_t pending_fold_rows           = 0;
    // The host PLE gather stage (Flash-Next): the round publishes its verify columns' row IDs
    // at its head and waits for the staged rows before its first PLE consumer.
    ops::FlashNextPleStageMailbox* ple_stage_mailbox    = nullptr;
    const void* ple_stage_staging                       = nullptr;
    const qwen3_8_flash_next::PleHashControls* ple_hash = nullptr;
};

struct DFlashBatchContext {
    ExecutionCore execution;
    const qwen3_8_flash_next::PagedKVCache& text_cache;
    DFlashPersistentState& dflash;
    qwen3_8_flash_next::DFlashDecodeState& frame;
    const qwen3_8_flash_next::DFlashDecodeIngress& host_ingress;
    qwen3_8_flash_next::DFlashDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    // The Flash-Next target's verify columns consume PLE rows exactly as the MTP round's do:
    // either pre-staged rows or the host gather stage the round publishes into.
    const Tensor* ple_embeddings                        = nullptr;
    ops::FlashNextPleStageMailbox* ple_stage_mailbox    = nullptr;
    const void* ple_stage_staging                       = nullptr;
    const qwen3_8_flash_next::PleHashControls* ple_hash = nullptr;
};

struct DFlashAppendContext {
    ExecutionCore execution;
    DFlashPersistentState& dflash;
};

struct MtpCausalAttentionEnvelopes {
    ops::CausalAttentionExecutionEnvelope target_verify;
    ops::CausalAttentionExecutionEnvelope batch;
    std::array<ops::CausalAttentionExecutionEnvelope, kMaximumMtpDraftTokens - 1> ar;
};

struct DFlashEnvelopes {
    ops::SlidingWindowAttentionExecutionEnvelope local;
    ops::ContextAttentionExecutionEnvelope full;
    ops::KVCacheAppendPrefixExecutionEnvelope append;
};

struct TargetVerifyFrameView {
    Tensor ids;
    Tensor cache_positions;
    Tensor rope_positions;
    Tensor valid_columns;
    Tensor kv_table_rows;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    Tensor target_hidden;
    Tensor target_mtp_hidden;
    Tensor target_logits;
    Tensor target_tokens;
    Tensor drafts;
    Tensor current_extents;
    Tensor frontiers;
    Tensor anchors;
    Tensor licensed_tokens;
    Tensor licensed_counts;
    Tensor accepted_drafts;
    Tensor selected_hidden;
    Tensor selected_mtp_hidden;
    const GdnReplayRecords* replay_records = nullptr;
    // Pending GDN commits folded by the verify: rows I32 [4,R] over snapshot record rows [0,R).
    const GdnReplayRecords* pending_records = nullptr;
    Tensor pending_folds;
    const ops::SamplingConfig* sampling = nullptr;
    DFlashFeatureSink* feature_sink     = nullptr;
};

void configure_text_card(TextContext& card, const ExecutionCore& execution,
                         const ops::SamplingConfig* sampling, std::int32_t state_source_slot,
                         std::int32_t state_destination_slot, std::uint32_t mtp_proposal_extent);
void target_verify_accept(ExecutionCore& execution, Tensor& continuation_hidden_store,
                          TextContext& card, TargetVerifyFrameView frame,
                          ops::CausalAttentionExecutionEnvelope envelope);

[[nodiscard]] PrefillChunkResult prefill_text_chunk(PrefillContext& state,
                                                    std::span<const TokenId> ids,
                                                    std::uint32_t nominal_length,
                                                    std::optional<std::uint32_t> split_frontier,
                                                    bool finalize_at_end);

[[nodiscard]] PrefillChunkResult
prefill_multimodal_chunk(PrefillContext& state, const PreparedPromptData& prompt,
                         VisionPrefillSession& vision, std::uint32_t nominal_length,
                         std::optional<std::uint32_t> split_frontier, bool finalize_at_end);

struct MtpBridgeInput {
    const Tensor* previous_hidden = nullptr;
    std::int32_t position         = 0;
    std::array<std::int32_t, 3> rope_position{};
};

void sample_from_hidden(PrefillContext& state, const Tensor& hidden, std::int32_t absolute_position,
                        std::int32_t purpose);
void mtp_bridge_and_propose(PrefillContext& state, const Tensor& next_token,
                            const Tensor& previous_hidden, std::int32_t position,
                            std::span<const std::int32_t> rope_position, bool build_proposal,
                            const Tensor* next_embedding = nullptr);
void mtp_bridge_multimodal(PrefillContext& state, const PreparedPromptData& prompt,
                           VisionPrefillSession& vision, const MtpBridgeInput& bridge);

// Executes one exact-B ordinary decode traversal. All request rows enter through the stable
// ordinary ingress, share one model schedule, publish continuation hidden by selector, and leave
// through one compact egress transfer.
void capture_ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   DecodeGraphDefinition& definition);
void ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                           ops::CausalAttentionExecutionEnvelope envelope,
                           DecodeGraphExecutable* executable);

// Executes one exact-B MTP verification/alignment/proposal transaction. Each row may carry a
// different current and next proposal extent while the model traversal remains batched.
void capture_mtp_decode_batch(MtpBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                              MtpCausalAttentionEnvelopes envelopes,
                              DecodeGraphDefinition& definition);
void mtp_decode_batch(MtpBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                      MtpCausalAttentionEnvelopes envelopes, DecodeGraphExecutable* executable);

[[nodiscard]] DFlashFeatureSink
dflash_feature_sink(PrefillContext& state, DFlashFeatureSink::PrefillConsumer consume_prefill = {});
void dflash_append_context(DFlashAppendContext& state, const Tensor& features,
                           const Tensor& positions, const Tensor& commit_counts,
                           const Tensor& lanes, const Tensor& table_rows,
                           ops::KVCacheAppendPrefixExecutionEnvelope envelope);
void dflash_append_context(PrefillContext& state, const Tensor& features, const Tensor& positions,
                           const Tensor& commit_counts, const Tensor& lanes,
                           const Tensor& table_rows,
                           ops::KVCacheAppendPrefixExecutionEnvelope envelope);
void capture_dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size,
                                 std::uint32_t k, DFlashEnvelopes envelopes,
                                 ops::CausalAttentionExecutionEnvelope target_envelope,
                                 DecodeGraphDefinition& definition);
void dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                         DFlashEnvelopes envelopes,
                         ops::CausalAttentionExecutionEnvelope target_envelope,
                         DecodeGraphExecutable* executable);

} // namespace
  // ninfer::models::qwen3_8_flash_next::detail::NINFER_QWEN38_FLASH_NEXT_RUNTIME_NS::schedule
