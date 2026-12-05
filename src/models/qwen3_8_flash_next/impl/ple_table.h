#pragma once

#include "artifact/reader.h"
#include "core/dtype.h"
#include "core/nf4.h"
#include "ninfer/ops/flash_next_ple_stage.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::qwen3_8_flash_next {

inline constexpr std::int32_t kPleHeads    = 16;
inline constexpr std::int32_t kPleEosToken = 248044;

// The two supported PLE table widths (elements per hashed row). The staged embedding
// width is kPleHeads * width, which equals the variant's hidden (2560 for the Flash-Next
// 125B geometry, 2048 for the Qwen4-35B geometry).
inline constexpr std::int32_t kPleHeadWidth125B = 160;
inline constexpr std::int32_t kPleHeadWidth35B  = 128;

// Staging representation selected by a package's ple_width: the 160-wide FP8/NVFP4
// tables stage one FP8 E4M3FN byte per element; the 128-wide NF4 disk table stages the
// final BF16 word per element (the Host gather folds each shard's divisor through its
// exact decode LUT, so the leaf applies no further embedding scale).
constexpr std::int32_t ple_stage_element_bytes(std::int32_t ple_width) {
    return ple_width == kPleHeadWidth35B ? 2 : 1;
}
constexpr std::int32_t ple_stage_bytes_per_token(std::int32_t ple_width) {
    return kPleHeads * ple_width * ple_stage_element_bytes(ple_width);
}
constexpr DType ple_stage_dtype(std::int32_t ple_width) {
    return ple_width == kPleHeadWidth35B ? DType::BF16 : DType::FP8_E4M3FN;
}

/** Row count and hashed-row width of one package's PLE table, from its TextConfig. */
struct PleTableGeometry {
    std::uint64_t rows       = 0;
    std::int32_t head_width  = 0;
};

using PleIds = std::array<std::uint32_t, kPleHeads>;

// One package's PLE n-gram hash constants (multipliers, per-head vocab sizes and offsets).
// The 125B package bakes its values into its configuration; the Qwen4-35B package parses
// its artifact's frontend/ple_hash_controls resource with parse_ple_hash_controls.
using PleHashControls = ops::FlashNextPleHashControls;

inline constexpr PleHashControls kPleHashControls125B = {
    {23703573157769LL, 20109073645365LL, 8052911324071LL},
    {20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
     20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171},
    {0,         20000003,  40000026,  60000059,  80000106,  100000165, 120000228, 140000297,
     160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275},
};

/** Parses a frontend/ple_hash_controls resource: 280 bytes, three int64 LE arrays
 * (3 multipliers, 16 vocab sizes, 16 head offsets) exactly as the checkpoint stores them.
 * Validates each head fits inside the table's row count. */
PleHashControls parse_ple_hash_controls(std::span<const std::byte> controls,
                                        std::uint64_t table_rows);

/** Compute the exact bigram/trigram row IDs for one complete token sequence. */
void compute_ple_ids(std::span<const std::int32_t> tokens, std::span<PleIds> output,
                     const PleHashControls& controls);

/** Gather the 16 head rows for each token into token-major contiguous FP8
 * storage (kPleHeads * geometry.head_width bytes per token). The vendor FP8 table's E4M3
 * codes are staged unchanged; the NVFP4 group-16 table's rows are decoded to FP8 with the
 * table's scale_2 folded into the staged values (the gather consumer route for
 * block_scale_k16_v1). geometry selects the package's table (row count and row width). */
void gather_ple_fp8(const artifact::MappedRange& table, std::span<const PleIds> ids,
                    std::span<std::byte> output, PleTableGeometry geometry);

/** Gather the 16 NVFP4 head rows for each token, decode them to FP8 with the
 * table's scale_2 folded in, and store them token-major (kPleHeads * head_width
 * bytes/token). */
void gather_ple_nvfp4(const artifact::MappedRange& table, std::span<const PleIds> ids,
                      std::span<std::byte> output, PleTableGeometry geometry);

/** Read the table's trailing FP32 scale_2 word. */
float ple_nvfp4_scale2(const artifact::MappedRange& table, PleTableGeometry geometry);

/** Decode one NVFP4 head row (width/2 packed E2M1 code bytes low-nibble-first, width/16
 * E4M3FN group-scale bytes) into width BF16 values, exact on the BF16 grid and without
 * the table's scale_2 multiplier. A NaN group scale throws. */
void decode_ple_nvfp4_row_bf16(std::span<const std::byte> codes, std::span<const std::byte> scales,
                               std::span<std::byte> output_bf16);

/**
 * File-backed NF4 PLE table: the Qwen4-35B disk format. The binding's parts are complete
 * NF4_G16_E4M3FN shards in RowPagedG16_4K layout (each encoded row is width/2 low-even
 * code bytes followed by width/16 nonnegative E4M3 scale bytes, packed floor(4096 /
 * row_bytes) rows per 4096-byte page); every shard carries its own positive FP32 divisor.
 * Construction maps each shard object and builds its exact BF16 decode table
 * (codebook * E4M3FN(scale) / divisor), then gather() decodes the 16 hashed rows per
 * token into token-major final BF16 words (kPleHeads * width per token). Rows are
 * addressed table-wide in binding order.
 */
class PleNf4Table {
public:
    /** One shard's mapped RowPagedG16_4K payload and divisor (direct construction for
     * callers that already own the mapping, e.g. qualification over host memory). */
    struct ShardSpec {
        artifact::MappedRange pages;
        std::uint64_t rows      = 0;
        std::int32_t row_width  = 0;
        float divisor           = 1.0F;
    };

    /** Binds every complete part of the table object; validates the representation and
     * reads each shard's divisor. */
    PleNf4Table(const artifact::Reader&, const artifact::Binding& table);
    explicit PleNf4Table(std::span<const ShardSpec> shards);
    PleNf4Table(PleNf4Table&&) noexcept;
    PleNf4Table& operator=(PleNf4Table&&) noexcept;
    PleNf4Table(const PleNf4Table&)            = delete;
    PleNf4Table& operator=(const PleNf4Table&) = delete;
    ~PleNf4Table();

    [[nodiscard]] std::uint64_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::int32_t head_width() const noexcept { return head_width_; }
    [[nodiscard]] std::size_t shard_count() const noexcept;

    /** Token-major BF16 staging of the selected rows; output is
     * ids.size() * kPleHeads * head_width elements. */
    void gather(std::span<const PleIds> ids, std::span<std::byte> output) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::uint64_t rows_      = 0;
    std::int32_t head_width_ = 0;
};

/** Gather route dispatch: the package's LoadedModel supplies either the file-backed
 * FP8/NVFP4 table (Flash-Next 125B) or the NF4 disk table (Qwen4-35B). The geometry
 * comes from the package's TextConfig; the NF4 route checks it against the table. */
inline void gather_ple(const artifact::MappedRange& table, std::span<const PleIds> ids,
                       std::span<std::byte> output, PleTableGeometry geometry) {
    gather_ple_fp8(table, ids, output, geometry);
}
inline void gather_ple(const PleNf4Table& table, std::span<const PleIds> ids,
                       std::span<std::byte> output, PleTableGeometry geometry) {
    if (table.rows() != geometry.rows || table.head_width() != geometry.head_width) {
        throw std::invalid_argument("PLE gather geometry differs from the NF4 table");
    }
    table.gather(ids, output);
}

} // namespace ninfer::models::qwen3_8_flash_next
