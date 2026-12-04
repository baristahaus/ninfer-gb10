#include "models/qwen4_35b_a3b/impl/shard_rules.h"

#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::qwen4_35b_a3b {
namespace {

using artifact::ShardAxis;



// Suffixes are relative to one layer's prefix, so the same rows serve the 40 text layers and the
// MTP layer. The extents are the fixed 35B-A3B geometry from the model reference: hidden 2048,
// residual width 8192, HC lowrank 256, QSA 16/2 of 256, GDN 16 key / 32 value heads of 128,
// 256 experts of intermediate 512.
constexpr std::array<ParameterShard, 29> kParameterShards{{
    // ---- QSA (10 full-attention layers) -------------------------------------------------------
    // Rows by the 16 gated query heads: 8192 = 32 head-slots of 256. See the header's packing
    // note.
    {"self_attn.q_proj.weight", ShardAxis::Rows, {8192}, 1},
    // Rows by the 2 KV heads: 512 = 2 x 256.
    {"self_attn.k_proj.weight", ShardAxis::Rows, {512}, 1},
    {"self_attn.v_proj.weight", ShardAxis::Rows, {512}, 1},
    // Columns by the 16 query heads: 4096 = 16 x 256.
    {"self_attn.o_proj.weight", ShardAxis::Columns, {4096}, 1},
    // Per-head norms are whole on every rank: each rank owns its own heads' norms.
    {"self_attn.q_norm.weight", ShardAxis::Replicated, {256}, 1},
    {"self_attn.k_norm.weight", ShardAxis::Replicated, {256}, 1},
    // TODO(binding): the 35B indexer's slot packing (384 rows = 2 query + 1 KV slots of 128,
    // the ratio-8 placeholder in detail::TextConfig) is unconfirmed, so the indexer is
    // replicated until its packing is settled, exactly like the 125B's KV slot.
    {"self_attn.indexer.index_qk_proj.weight", ShardAxis::Replicated, {384}, 1},
    {"self_attn.indexer.q_layernorm.weight", ShardAxis::Replicated, {128}, 1},
    {"self_attn.indexer.k_layernorm.weight", ShardAxis::Replicated, {128}, 1},

    // ---- GDN (30 linear-attention layers) -----------------------------------------------------
    // Rows by the 32 value heads.
    {"linear_attn.A_log", ShardAxis::Rows, {32}, 1},
    {"linear_attn.dt_bias", ShardAxis::Rows, {32}, 1},
    {"linear_attn.in_proj_a.weight", ShardAxis::Rows, {32}, 1},
    {"linear_attn.in_proj_b.weight", ShardAxis::Rows, {32}, 1},
    // Columns by the 8192 Q|K|V convolution channels, as THREE segments: the convolution is the
    // same [4, 8192] tensor whose channels are Q|K|V (2048 | 2048 | 4096), which is exactly how
    // the QKV projection's rows are segmented below. A single contiguous half would desync the
    // channels and each rank's projection — a wrong convolution weight per rank, silently. Each
    // segment must divide on its own.
    {"linear_attn.conv1d.weight", ShardAxis::Columns, {2048, 2048, 4096}, 3},
    // Rows by the 64 Q|K|V head-slots: 16 Q, 16 K, 32 V. See the header's packing note.
    {"linear_attn.in_proj_qkv.weight", ShardAxis::Rows, {2048, 2048, 4096}, 3},
    // Rows by the 32 value heads: 4096 = 32 x 128.
    {"linear_attn.in_proj_z.weight", ShardAxis::Rows, {4096}, 1},
    {"linear_attn.norm.weight", ShardAxis::Replicated, {128}, 1},
    // Columns by the 32 value heads.
    {"linear_attn.out_proj.weight", ShardAxis::Columns, {4096}, 1},

    // ---- HyperConnection (per layer, and the final mixer) -------------------------------------
    // The four residual streams are whole on every rank.
    {"attn_hyper_connection.block_inject_weight.weight", ShardAxis::Replicated, {32768}, 1},
    {"attn_hyper_connection.hc_norm.weight", ShardAxis::Replicated, {8192}, 1},
    // The mix contracts over the 8192 residual width, so its columns shard and its rows do not.
    {"attn_hyper_connection.input_mix_weight_down.weight", ShardAxis::Columns, {8192}, 1},
    {"attn_hyper_connection.input_mix_weight_up.weight", ShardAxis::Rows, {8192}, 1},

    // ---- MoE ----------------------------------------------------------------------------------
    // The router is whole on every rank: each rank routes its own tokens and must see all 256
    // experts plus the shared-gate row, whatever experts it actually holds.
    {"mlp.gate.weight", ShardAxis::Replicated, {257}, 1},
    // The shared expert is dense, so it splits like a dense MLP: gate and up by their 512
    // intermediate rows, down by its 512 intermediate columns, and each rank's partial output is
    // summed by the all-reduce. The shared-expert gate is one row and stays whole.
    {"shared_expert.gate_proj.weight", ShardAxis::Rows, {512}, 1},
    {"shared_expert.up_proj.weight", ShardAxis::Rows, {512}, 1},
    {"shared_expert.down_proj.weight", ShardAxis::Columns, {512}, 1},
    {"shared_expert_gate.weight", ShardAxis::Replicated, {1}, 1},

    // ---- Output head ---------------------------------------------------------------------------
    // Rows by the 248320-entry vocabulary: 124160 each at width 2.
    {"lm_head.weight", ShardAxis::Rows, {248320}, 1},

    // ---- PLE -----------------------------------------------------------------------------------
    // The 160M-entry n-gram table is host-mapped and read whole by every rank's gather, which
    // indexes it by n-gram hash and not by rank, so it is replicated: sharding it would put a
    // different vocabulary slice on each rank and every lookup outside the local slice would miss.
    {"ple_embedding.ngram_embedding.weight", ShardAxis::Replicated, {160003584}, 1},
}};

// The comment block above the QKV row is where the segmentation came from; keep it adjacent.
} // namespace

std::int64_t total_extent(const ParameterShard& shard) noexcept {
    std::int64_t total = 0;
    for (std::uint8_t index = 0; index < shard.segment_count; ++index) {
        total += shard.segments[index];
    }
    return total;
}

std::vector<artifact::ShardRange> ranges_for(const ParameterShard& shard, int width, int rank) {
    std::vector<artifact::ShardRange> ranges;
    ranges.reserve(shard.segment_count);
    std::int64_t offset = 0;
    for (std::uint8_t index = 0; index < shard.segment_count; ++index) {
        const std::int64_t segment = shard.segments[index];
        const auto placement       = artifact::split_evenly(shard.axis, segment, width);
        const auto& range          = placement.ranges[static_cast<std::size_t>(rank)];
        ranges.push_back(artifact::ShardRange{offset + range.begin, range.extent});
        offset += segment;
    }
    return ranges;
}

namespace {

// The table row whose suffix is the tail of `name`. Parameters are bound with a layer prefix, so
// the match is on the suffix.
const ParameterShard* shard_for(std::string_view name) noexcept {
    for (const ParameterShard& shard : kParameterShards) {
        if (name.size() < shard.suffix.size()) { continue; }
        if (name.substr(name.size() - shard.suffix.size()) == shard.suffix) { return &shard; }
    }
    return nullptr;
}

} // namespace

artifact::ParameterReference shard_parameter(const artifact::ParameterReference& reference,
                                             int width, int rank) {
    if (width <= 1) { return reference; }
    const ParameterShard* shard = shard_for(reference.name);
    if (shard == nullptr) { return reference; } // Replicated: not in the table.

    const auto ranges = ranges_for(*shard, width, rank);
    // The table declares the extent along the sharded axis, which is a row or column count for a
    // split and the whole element count for a placement that does not split. `binding.elements` is
    // always the TOTAL element count, so comparing it against a row count is a unit mismatch: for
    // text/output_head the binding is 248320 * 5120 elements against a declared 248320 rows. The
    // synthetic tests never caught it because they set `elements` to the extent by hand.
    // The check exists to catch a table/model mismatch for a parameter that actually SPLITS: the
    // table declares the extent along the sharded axis, and `shape[axis]` must agree. A Replicated
    // or PrimaryOnly placement never reads its extent — the ranges are the whole parameter — so
    // validating it there would only police a number nothing uses, and the tables legitimately
    // state the leading dimension for those rows.
    if (shard->axis == artifact::ShardAxis::Rows || shard->axis == artifact::ShardAxis::Columns) {
        const std::size_t axis_index = shard->axis == artifact::ShardAxis::Rows ? 0 : 1;
        if (reference.shape.size() <= axis_index) {
            throw std::invalid_argument("sharding: " + std::string(reference.name) +
                                        " has no axis to shard");
        }
        const std::uint64_t declared = static_cast<std::uint64_t>(total_extent(*shard));
        const std::uint64_t bound    = reference.shape[axis_index];
        if (declared != bound) {
            throw std::invalid_argument(
                "sharding: " + std::string(reference.name) + " binds " + std::to_string(bound) +
                " along its sharded axis but the table declares " + std::to_string(declared));
        }
    }

    artifact::ParameterReference sharded = reference;

    // `ranges_for` returns ranges along the SHARDED AXIS, but a Binding's parts are in the
    // parameter's flat logical element order, which is row-major: a block of rows is one contiguous
    // element range, while a block of columns is one short range per row. Passing an axis-space
    // range straight to `shard_binding_ranges` therefore works for Rows and silently takes a
    // contiguous slab of rows for Columns — the first real width-2 load failed its coverage check
    // exactly there.
    std::vector<artifact::ShardRange> logical;
    if (shard->axis == artifact::ShardAxis::Rows) {
        const std::uint64_t columns = reference.shape.size() > 1 ? reference.shape[1] : 1;
        for (const auto& range : ranges) {
            logical.push_back({static_cast<std::uint64_t>(range.begin) * columns,
                               static_cast<std::uint64_t>(range.extent) * columns});
        }
    } else if (shard->axis == artifact::ShardAxis::Columns) {
        const std::uint64_t rows    = reference.shape[0];
        const std::uint64_t columns = reference.shape[1];
        for (const auto& range : ranges) {
            for (std::uint64_t row = 0; row < rows; ++row) {
                logical.push_back({row * columns + static_cast<std::uint64_t>(range.begin),
                                   static_cast<std::uint64_t>(range.extent)});
            }
        }
    } else {
        // Replicated and PrimaryOnly do not split: a rank that holds the parameter holds ALL of it,
        // whose size is the binding's element count and not the table's declared leading dimension.
        // Using the declared extent here took only the first `extent` elements of a 2-D parameter —
        // a silently truncated weight rather than a whole one.
        const std::uint64_t whole = reference.binding.elements;
        for (const auto& range : ranges) {
            logical.push_back(range.extent == 0 ? artifact::ShardRange{0, 0}
                                                : artifact::ShardRange{0, whole});
        }
    }
    try {
        sharded.binding = artifact::shard_binding_ranges(reference.binding, logical);
    } catch (const std::invalid_argument& error) {
        // The resolver has no parameter name, so a range error there is anonymous. Name the
        // parameter here: an error that says which weight is wrong is worth the two lines.
        throw std::invalid_argument("sharding: " + std::string(reference.name) + ": " +
                                    error.what());
    }

    std::uint64_t share = 0;
    for (const auto& range : ranges) { share += static_cast<std::uint64_t>(range.extent); }

    // Only a split changes the shape. Replicated keeps every rank's shape whole, and PrimaryOnly
    // keeps rank 0's shape whole while a rank that holds none reports a zero extent on the axis it
    // would have owned — which for these parameters is the row axis.
    if (shard->axis == artifact::ShardAxis::Rows || shard->axis == artifact::ShardAxis::Columns) {
        const std::size_t axis_index = shard->axis == artifact::ShardAxis::Rows ? 0 : 1;
        if (sharded.shape.size() <= axis_index) {
            throw std::invalid_argument("sharding: " + std::string(reference.name) +
                                        " has no axis to shard");
        }
        sharded.shape[axis_index] = share;
    } else if (shard->axis == artifact::ShardAxis::PrimaryOnly) {
        if (!sharded.shape.empty()) { sharded.shape[0] = share; }
    }
    return sharded;
}

std::span<const ParameterShard> parameter_shards() noexcept { return kParameterShards; }

artifact::Binder::ShardTransform shard_transform(int width, int rank) {
    if (width <= 1) { return {}; }
    if (rank < 0 || rank >= width) {
        throw std::invalid_argument("sharding: rank " + std::to_string(rank) + " outside width " +
                                    std::to_string(width));
    }
    return [width, rank](const artifact::ParameterReference& reference) {
        return shard_parameter(reference, width, rank);
    };
}

} // namespace ninfer::models::qwen4_35b_a3b
