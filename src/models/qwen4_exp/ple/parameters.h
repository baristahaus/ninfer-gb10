#pragma once

#include "artifact/schema.h"
#include "core/weight_view.h"

#include <array>
#include <span>

namespace ninfer::artifact {
class Reader;
}

namespace ninfer::models::qwen4_exp::ple {

enum class Placement { Disk, Device };

inline constexpr std::uint32_t kHeads = 16; // Hash heads: (ngram - 1) * heads_per_ngram.

struct HashGeometry {
    std::uint32_t ngram_size, heads_per_ngram;
};

struct HashControls {
    std::array<std::int64_t, 3> multipliers;
    std::array<std::int64_t, kHeads> vocab_sizes;
    std::array<std::int64_t, kHeads> offsets;
};

struct TableShard {
    artifact::ObjectHandle object;
    WeightGeometry geometry;
    std::uint64_t row_end;
    float divisor;
};

// Immutable lookup parameters in binding order. Representation and logical rows do not
// prescribe residency. Object handles belong to the Reader used to load these parameters.
struct LookupParameters {
    HashControls hash;
    std::vector<TableShard> shards;
    std::uint64_t rows;
    std::uint32_t row_width = 0;
    std::uint32_t embedding = 0;

    [[nodiscard]] std::size_t embedding_bytes() const {
        return std::size_t(embedding) * sizeof(std::uint16_t);
    }
};

// Parses controls and reads divisors, without materializing table rows or opening I/O backing.
// The supported representation is complete NF4_G16_E4M3FN/RowPagedG16_4K shards whose width
// is the configuration's positive multiple of sixteen; embedding = kHeads * row_width.
[[nodiscard]] LookupParameters load_lookup_parameters(const artifact::Reader&,
                                                      const artifact::Binding& table,
                                                      std::span<const std::byte> controls,
                                                      HashGeometry);

} // namespace ninfer::models::qwen4_exp::ple
