#pragma once

// Qwen4-35B-A3B Variant config for the Flash-Next (q38fn) family.
//
// This package is the first Qwen4 instance on the q38fn strategic codepath. The
// family runtime is templated on a Variant, so the 27B dense and 122B+ MoE
// variants are peer packages with their own TextConfig and the same runtime.
//
// Workspace-capacity arithmetic (mirrors the 125B package's 2560-based derivations):
//   residual_width = 4 * hidden = 8192 (the 125B's 4 * 2560 = 10240);
//   HC lowrank 256 (125B: 320); GDN 16 key / 32 value heads of 128 (125B: 16/48);
//   QSA 16/2 heads of 256 (125B: 24/2); PLE width 128 (125B: 160);
//   MoE 256 experts, top-8, intermediate 512 (125B: 512 experts, top-10, 640).

#include <ninfer/models/qwen3_8_flash_next/hybrid_topology.h>
#include <ninfer/models/qwen3_8_flash_next/vision.h>

#include <array>
#include <cstdint>

namespace ninfer::models::qwen4_35b_a3b::detail {

struct TextConfig {
    static constexpr int hidden       = 2048;
    static constexpr int layers       = 40;
    static constexpr int intermediate = 512;
    // The post-mixer MoE geometry the ops::moe h2048_i512_e256_k8 profile registers.
    static constexpr int moe_experts    = 256;
    static constexpr int moe_top_k      = 8;
    static constexpr int output_rows    = 248320;
    static constexpr int token_domain   = 248320;
    static constexpr int residual_width = hidden * 4;
    // HyperConnection low-rank width: the Down matrix has this many rows.
    static constexpr int hc_rank                  = 256;
    static constexpr int ple_width                = 128;
    static constexpr int ple_rows                 = 160003584;
    static constexpr int ple_shards               = 128;
    static constexpr int ple_rows_per_shard       = 1250028;
    static constexpr int gdn_conv_kernel          = 4;
    static constexpr int gdn_conv_state_width     = 3;
    static constexpr int gdn_key_heads            = 16;
    static constexpr int gdn_key_head_dim         = 128;
    static constexpr int gdn_value_heads          = 32;
    static constexpr int gdn_value_head_dim       = 128;
    static constexpr int query_heads              = 16;
    static constexpr int kv_heads                 = 2;
    static constexpr int head_dim                 = 256;
    static constexpr int rotary_dim               = 64;
    static constexpr int qsa_index_head_dim       = 128;
    static constexpr float rms_epsilon            = 1.0e-6F;
    static constexpr float rope_theta             = 1.0e7F;
    static constexpr int key_dim                  = gdn_key_heads * gdn_key_head_dim;
    static constexpr int value_dim                = gdn_value_heads * gdn_value_head_dim;
    static constexpr int convolution_dim          = 2 * key_dim + value_dim;
    static constexpr int query_size               = query_heads * head_dim;
    static constexpr int kv_size                  = kv_heads * head_dim;
    static constexpr int query_projection_rows    = 2 * query_size;
    static constexpr int mtp_layers               = 1;
    static constexpr int mtp_input_rows           = 2 * hidden;
    static constexpr int mtp_attention_input_rows = 2 * query_size + 2 * kv_size;
    static constexpr int mtp_mlp_gate_up_rows     = 2 * intermediate;

    // The indexer's slot geometry, from the artifact's text config (indexer_n_heads 4,
    // indexer_kv_heads 1, indexer_head_dim 128) and the recipe's INDEXER_ROWS:
    // 640 = 5 head-slots of 128 (4 query, 1 KV) — the same packing as the 125B.
    static constexpr int qsa_index_slots      = 5;
    static constexpr int qsa_index_query_rows = 4 * qsa_index_head_dim;
    static constexpr int qsa_index_rows       = qsa_index_slots * qsa_index_head_dim;

    static constexpr bool is_full_attention(int layer) { return layer % 4 == 3; }

    static constexpr int full_attention_layers() { return 10; }

    static constexpr int gdn_layers() { return 30; }

    static constexpr int full_attention_index(int layer) { return layer / 4; }

    static constexpr int gdn_index(int layer) { return layer - layer / 4; }
};

struct VisionConfig : qwen3_8_flash_next::VisionBackboneConfig {
    static constexpr int output_hidden = TextConfig::hidden;
};

// The 35B's masked-draft companion is the published RadixArk DFlash2 checkpoint: five
// sliding-attention layers at hidden 2048, 16/2 heads of 128, rope theta 1e7, two-tap
// dynamic convolutions, and a candidate selector over the target's completed layers
// 19/23/27/31/35 (the official's zero-based ids, all full-attention layers).
struct DFlashConfig {
    static constexpr bool supported                           = true;
    static constexpr int layers                               = 5;
    static constexpr int local_layers                         = 5;
    static constexpr int local_capacity                       = 2048;
    static constexpr int query_heads                          = 16;
    static constexpr int kv_heads                             = 2;
    static constexpr int head_dim                             = 128;
    static constexpr int hidden                               = 2048;
    static constexpr int intermediate                         = 6144;
    static constexpr int query_size                           = query_heads * head_dim;
    static constexpr int kv_size                              = kv_heads * head_dim;
    static constexpr int groups                               = hidden / 16;
    static constexpr int feature_rows                         = 5 * hidden;
    static constexpr int mask_token                           = 248077;
    static constexpr float rms_epsilon                        = 1.0e-6F;
    static constexpr float rope_theta                         = 1.0e7F;
    static constexpr float attention_scale                    = 1.0F / 11.3137085F; // 1/sqrt(128)
    // The artifact declares the reference's tap ids {19,23,27,31,35} (DFlash2Config below). The
    // reference copies the hc_mix output at layer i, i.e. the mixture feeding layer i; this
    // runtime's tap fires at the end of layer `layer-1` and copies the mixture feeding `layer`,
    // so the same five tensors are `id - 1`. The 2026-11-02 A/B found the two conventions
    // equivalent in effect; Stage 2 measures A on both and ships the winner.
    static constexpr std::array<int, 5> target_feature_layers = {19, 23, 27, 31, 35};
    static constexpr int selector_rank                        = 256;
    static constexpr int selector_top_k                       = 16;
};

struct DFlash2Config {
    static constexpr bool supported            = DFlashConfig::supported;
    static constexpr int layers                = 5;
    static constexpr int hidden                = 2048;
    static constexpr int intermediate          = 6144;
    static constexpr int query_heads           = 16;
    static constexpr int kv_heads              = 2;
    static constexpr int head_dim              = 128;
    static constexpr int query_size            = query_heads * head_dim;
    static constexpr int kv_size               = kv_heads * head_dim;
    static constexpr int conv_kernel_size      = 2;
    static constexpr int conv_group_size       = 16;
    static constexpr int conv_projection_rows  = 2 * conv_kernel_size * (hidden / conv_group_size);
    static constexpr int selector_rank         = 256;
    static constexpr int selector_top_k        = 16;
    static constexpr int block_size            = 8;
    static constexpr int mask_token_id         = 248077;
    static constexpr std::size_t target_layers = 5;
    static constexpr int feature_projection_cols                     = target_layers * hidden;
    static constexpr std::array<int, target_layers> target_layer_ids = {19, 23, 27, 31, 35};
    static constexpr float rope_theta                                = 1.0e7F;
};

inline constexpr float kAttentionScale                    = 0.0625F; // 1/sqrt(256)
inline constexpr float kGdnScale                          = 0.08838834764831845F;
inline constexpr std::uint32_t kPrefillChunkAlignment     = 128;
inline constexpr std::uint32_t kMaximumMtpDraftTokens     = 3;
inline constexpr std::uint32_t kMaximumDFlashDraftTokens  = 0;
inline constexpr std::uint32_t kMaximumDFlash2DraftTokens = DFlash2Config::block_size - 1;
inline constexpr std::uint32_t kNativeContext             = 1048576;

} // namespace ninfer::models::qwen4_35b_a3b::detail
