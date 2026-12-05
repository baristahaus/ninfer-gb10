#include "models/qwen3_8_flash_next/impl/ple_table.h"

#include "core/performance.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ninfer::models::qwen3_8_flash_next {
namespace {

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

std::uint64_t ple_fp8_table_bytes(PleTableGeometry geometry) {
    return geometry.rows * static_cast<std::uint64_t>(geometry.head_width);
}

// block_scale_k16_v1 plane geometry: head_width/2 packed E2M1 code bytes per row, then
// the natural [rows, head_width/16] E4M3FN group-scale plane (the code plane size is
// 256-aligned), then one trailing FP32 scale_2 word.
std::uint64_t ple_nvfp4_scale_plane_offset(PleTableGeometry geometry) {
    return align_up(geometry.rows * static_cast<std::uint64_t>(geometry.head_width / 2), 256);
}
std::uint64_t ple_nvfp4_table_bytes(PleTableGeometry geometry) {
    return ple_nvfp4_scale_plane_offset(geometry) +
           geometry.rows * static_cast<std::uint64_t>(geometry.head_width / 16) + 4;
}

void require_geometry(PleTableGeometry geometry) {
    if (geometry.rows == 0 || geometry.head_width <= 0 || geometry.head_width % 16) {
        throw std::invalid_argument("PLE table geometry is invalid");
    }
}

std::uint32_t positive_remainder(std::uint64_t bits, std::int64_t modulus) noexcept {
    const auto signed_value   = std::bit_cast<std::int64_t>(bits);
    std::int64_t result       = signed_value % modulus;
    if (result < 0) { result += modulus; }
    return static_cast<std::uint32_t>(result);
}

std::uint64_t product(std::int32_t token, std::uint64_t multiplier) noexcept {
    return static_cast<std::uint64_t>(static_cast<std::int64_t>(token)) * multiplier;
}

float decode_e4m3_host(unsigned word) noexcept {
    const unsigned exponent = (word >> 3) & 0xF;
    const unsigned fraction = word & 7;
    if (exponent == 15 && fraction == 7) { return std::numeric_limits<float>::quiet_NaN(); }
    const std::uint32_t sign = static_cast<std::uint32_t>(word & 0x80) << 24;
    if (exponent == 0) {
        // Subnormal: fraction * 2^-9.
        return std::bit_cast<float>(
            sign | std::bit_cast<std::uint32_t>(static_cast<float>(fraction) * 0x1p-9F));
    }
    return std::bit_cast<float>(sign | ((exponent + 120U) << 23) | (fraction << 20));
}

float decode_e2m1_host(unsigned nibble) noexcept {
    static constexpr float kMagnitudes[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    const float magnitude                 = kMagnitudes[nibble & 7];
    return (nibble & 8) != 0 ? -magnitude : magnitude;
}

std::uint16_t bf16_bits_rn(float value) noexcept {
    const std::uint32_t bits    = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t lsb     = (bits >> 16) & 1;
    const std::uint32_t rounded = (bits + 0x7FFFU + lsb) & 0xFFFF0000U;
    return static_cast<std::uint16_t>(rounded >> 16);
}

constexpr std::uint32_t round_rne(std::uint32_t value, unsigned shift) noexcept {
    // value >> shift with round-to-nearest-even on the dropped bits; shift in [1, 24].
    const std::uint32_t half      = 1U << (shift - 1);
    std::uint32_t quotient        = value >> shift;
    const std::uint32_t remainder = value & ((1U << shift) - 1U);
    if (remainder > half || (remainder == half && (quotient & 1)) != 0U) { ++quotient; }
    return quotient;
}

// Round-to-nearest-even E4M3FN encode of a finite value, saturating past 448
// exactly like the hardware convert (the staged FP8 rows must never produce
// the reserved 0x7F/0xFF words).
std::uint8_t encode_e4m3_rn_satfinite(float value) noexcept {
    const auto bits               = std::bit_cast<std::uint32_t>(value);
    const bool negative           = (bits >> 31) != 0;
    const std::uint32_t magnitude = bits & 0x7fff'ffff;
    const std::uint32_t sign      = static_cast<std::uint32_t>(negative) << 7;
    if (magnitude < 0x3a80'0000) { return static_cast<std::uint8_t>(sign); } // |value| < 2^-10
    if (magnitude >= 0x7f80'0000 || magnitude >= 0x43e8'0000) {              // inf/NaN or >= 464
        return static_cast<std::uint8_t>(sign | 0x7E);
    }
    const int exponent           = static_cast<int>(magnitude >> 23) - 127;
    const std::uint32_t mantissa = magnitude & 0x007f'ffff;
    if (exponent < -6) {
        // Subnormal target: quantize |value| / 2^-9 with round-to-nearest-even; the exponent
        // floor above keeps the shift in [21, 24].
        const std::uint32_t quantum = round_rne(0x0080'0000U | mantissa, 14 - exponent);
        if (quantum == 8) { return static_cast<std::uint8_t>(sign | 0x08); } // the minimum normal
        return static_cast<std::uint8_t>(sign | quantum);
    }
    std::uint32_t top             = mantissa >> 20;
    const std::uint32_t remainder = mantissa & 0x000f'ffff;
    if (remainder > 0x0008'0000U || (remainder == 0x0008'0000U && (top & 1)) != 0U) { ++top; }
    int biased = exponent + 7;
    if (top == 8) { // the rounding carried into the next exponent
        top = 0;
        ++biased;
    }
    if (biased > 15 || (biased == 15 && top == 7)) {
        return static_cast<std::uint8_t>(sign | 0x7E);
    }
    return static_cast<std::uint8_t>(sign | (static_cast<std::uint32_t>(biased) << 3) | top);
}

} // namespace

PleHashControls parse_ple_hash_controls(std::span<const std::byte> controls,
                                        std::uint64_t table_rows) {
    // The resource stores the checkpoint's three int64 LE arrays verbatim:
    // 3 multipliers, 16 vocab sizes, 16 head offsets (280 bytes).
    if (controls.size() != 280) {
        throw artifact::ArtifactError("invalid PLE hash controls resource");
    }
    const auto word = [&](std::size_t index) {
        std::uint64_t bits = 0;
        for (int byte = 0; byte < 8; ++byte) {
            bits |= static_cast<std::uint64_t>(controls[index * 8 + static_cast<std::size_t>(byte)])
                  << (8 * byte);
        }
        return std::bit_cast<std::int64_t>(bits);
    };
    PleHashControls out;
    for (std::size_t index = 0; index < 3; ++index) { out.multipliers[index] = word(index); }
    for (std::size_t head = 0; head < kPleHeads; ++head) {
        out.vocab_sizes[head] = word(3 + head);
        out.offsets[head]     = word(3 + kPleHeads + head);
        if (out.vocab_sizes[head] <= 0 || out.offsets[head] < 0 ||
            static_cast<std::uint64_t>(out.offsets[head]) > table_rows ||
            static_cast<std::uint64_t>(out.vocab_sizes[head]) >
                table_rows - static_cast<std::uint64_t>(out.offsets[head])) {
            throw artifact::ArtifactError("PLE hash head exceeds table rows");
        }
    }
    return out;
}

void compute_ple_ids(std::span<const std::int32_t> tokens, std::span<PleIds> output,
                     const PleHashControls& controls) {
    NINFER_PERF_SCOPE("ninfer.host/1|ple.hash");

    if (tokens.size() != output.size()) {
        throw std::invalid_argument("PLE token and output lengths must match");
    }
    std::int32_t previous          = kPleEosToken;
    std::int32_t previous2         = kPleEosToken;
    std::uint32_t segment_position = 0;
    for (std::size_t position = 0; position < tokens.size(); ++position) {
        const std::int32_t current  = tokens[position];
        const std::int32_t shifted1 = segment_position >= 1 ? previous : kPleEosToken;
        const std::int32_t shifted2 = segment_position >= 2 ? previous2 : kPleEosToken;
        const std::uint64_t first =
            product(current, static_cast<std::uint64_t>(controls.multipliers[0]));
        const std::uint64_t bigram =
            first ^ product(shifted1, static_cast<std::uint64_t>(controls.multipliers[1]));
        const std::uint64_t trigram =
            bigram ^ product(shifted2, static_cast<std::uint64_t>(controls.multipliers[2]));
        for (std::size_t head = 0; head < 8; ++head) {
            output[position][head] = static_cast<std::uint32_t>(controls.offsets[head]) +
                                     positive_remainder(bigram, controls.vocab_sizes[head]);
        }
        for (std::size_t head = 8; head < kPleHeads; ++head) {
            output[position][head] = static_cast<std::uint32_t>(controls.offsets[head]) +
                                     positive_remainder(trigram, controls.vocab_sizes[head]);
        }

        previous2 = previous;
        previous  = current;
        if (current == kPleEosToken) {
            segment_position = 0;
        } else if (segment_position != std::numeric_limits<std::uint32_t>::max()) {
            ++segment_position;
        }
    }
}

void gather_ple_fp8(const artifact::MappedRange& table, std::span<const PleIds> ids,
                    std::span<std::byte> output, PleTableGeometry geometry) {
    NINFER_PERF_SCOPE("ninfer.host/1|ple.gather");

    require_geometry(geometry);
    if (table.size() == ple_nvfp4_table_bytes(geometry)) {
        return gather_ple_nvfp4(table, ids, output, geometry);
    }
    const std::uint64_t table_bytes = ple_fp8_table_bytes(geometry);
    if (table.size() != table_bytes) {
        throw std::invalid_argument("PLE table has the wrong byte length");
    }
    const std::int32_t head_width = geometry.head_width;
    const std::uint64_t required = static_cast<std::uint64_t>(ids.size()) * kPleHeads * head_width;
    if (output.size() != required) {
        throw std::invalid_argument("PLE gathered output has the wrong byte length");
    }
    // The table does not fit in page cache next to the weights on a unified-memory device, and
    // hashed rows are scattered, so an uncached row is one page fault. Copying row by row would
    // serve those faults one at a time. Instead the reads of the next kPrefetchRows rows are
    // started ahead of the copy, so their I/O overlaps; the window bounds the advice calls in
    // flight for a long prefill chunk.
    constexpr std::size_t kPrefetchRows = 512;
    const std::size_t rows              = ids.size() * kPleHeads;
    const auto row_id                   = [&ids, geometry](std::size_t index) -> std::uint64_t {
        const std::uint64_t row = ids[index / kPleHeads][index % kPleHeads];
        if (row >= geometry.rows) { throw std::out_of_range("PLE row ID is outside the table"); }
        return row;
    };
    std::size_t prefetched = 0;
    for (std::size_t index = 0; index < rows; ++index) {
        for (const std::size_t end = std::min(rows, index + kPrefetchRows); prefetched < end;
             ++prefetched) {
            table.prefetch(row_id(prefetched) * head_width, head_width);
        }
        const std::uint64_t destination = static_cast<std::uint64_t>(index) * head_width;
        table.copy(row_id(index) * head_width, output.subspan(destination, head_width));
    }
}

float ple_nvfp4_scale2(const artifact::MappedRange& table, PleTableGeometry geometry) {
    if (table.size() != ple_nvfp4_table_bytes(geometry)) {
        throw std::invalid_argument("PLE NVFP4 table has the wrong byte length");
    }
    std::array<std::byte, 4> word{};
    table.copy(ple_nvfp4_table_bytes(geometry) - 4, word);
    std::uint32_t bits = 0;
    for (int byte = 0; byte < 4; ++byte) {
        bits |= static_cast<std::uint32_t>(word[byte]) << (8 * byte);
    }
    return std::bit_cast<float>(bits);
}

void decode_ple_nvfp4_row_bf16(std::span<const std::byte> codes, std::span<const std::byte> scales,
                               std::span<std::byte> output_bf16) {
    const std::size_t width = scales.size() * 16;
    if (!width || codes.size() != width / 2 || output_bf16.size() != 2 * width) {
        throw std::invalid_argument("PLE NVFP4 row spans have the wrong size");
    }
    auto out = std::span(reinterpret_cast<std::uint16_t*>(output_bf16.data()), width);
    for (std::size_t group = 0; group < scales.size(); ++group) {
        const float scale = decode_e4m3_host(static_cast<unsigned>(scales[group]));
        if (std::isnan(scale)) {
            throw std::range_error("PLE NVFP4 group scale is not a legal E4M3 value");
        }
        for (int half = 0; half < 8; ++half) {
            const unsigned packed = static_cast<unsigned>(codes[group * 8 + half]);
            // The E2M1 x E4M3-scale product has at most six significand bits, so the BF16
            // rounding below is exact.
            out[group * 16 + 2 * half] = bf16_bits_rn(decode_e2m1_host(packed & 0xF) * scale);
            out[group * 16 + 2 * half + 1] = bf16_bits_rn(decode_e2m1_host(packed >> 4) * scale);
        }
    }
}

void gather_ple_nvfp4(const artifact::MappedRange& table, std::span<const PleIds> ids,
                      std::span<std::byte> output, PleTableGeometry geometry) {
    NINFER_PERF_SCOPE("ninfer.host/1|ple.gather.nvfp4");
    require_geometry(geometry);
    if (table.size() != ple_nvfp4_table_bytes(geometry)) {
        throw std::invalid_argument("PLE NVFP4 table has the wrong byte length");
    }
    const std::uint64_t code_bytes_per_row = geometry.head_width / 2;
    const std::uint64_t scale_bytes_per_row = geometry.head_width / 16;
    const std::uint64_t scale_plane_offset  = ple_nvfp4_scale_plane_offset(geometry);
    const std::uint64_t required = static_cast<std::uint64_t>(ids.size()) * kPleHeads *
                                   geometry.head_width;
    if (output.size() != required) {
        throw std::invalid_argument("PLE gathered output has the wrong byte length");
    }
    // The scale_2 word folds into the staged FP8 values, so the PLE consumer's embedding
    // scale is exactly one; the staged rows carry the same values the vendor FP8 table
    // would stage for the same source weights.
    const float scale_2 = ple_nvfp4_scale2(table, geometry);
    if (!std::isfinite(scale_2) || scale_2 <= 0.0F) {
        throw std::range_error("PLE NVFP4 scale_2 is not finite and positive");
    }
    const std::size_t rows = ids.size() * kPleHeads;
    const auto row_id      = [&ids, geometry](std::size_t index) -> std::uint64_t {
        const std::uint64_t row = ids[index / kPleHeads][index % kPleHeads];
        if (row >= geometry.rows) { throw std::out_of_range("PLE row ID is outside the table"); }
        return row;
    };
    // The same page-fault windowing as the FP8 gather, over both planes: an uncached row is
    // one fault in the code plane and one in the scale plane.
    constexpr std::size_t kPrefetchRows = 512;
    std::vector<std::byte> codes(code_bytes_per_row);
    std::vector<std::byte> scales(scale_bytes_per_row);
    std::vector<std::byte> decoded(2 * geometry.head_width);
    std::size_t prefetched = 0;
    for (std::size_t index = 0; index < rows; ++index) {
        for (const std::size_t end = std::min(rows, index + kPrefetchRows); prefetched < end;
             ++prefetched) {
            const std::uint64_t row = row_id(prefetched);
            table.prefetch(row * code_bytes_per_row, code_bytes_per_row);
            table.prefetch(scale_plane_offset + row * scale_bytes_per_row, scale_bytes_per_row);
        }
        const std::uint64_t row = row_id(index);
        table.copy(row * code_bytes_per_row, codes);
        table.copy(scale_plane_offset + row * scale_bytes_per_row, scales);
        decode_ple_nvfp4_row_bf16(codes, scales, decoded);
        const auto* words = reinterpret_cast<const std::uint16_t*>(decoded.data());
        auto* staged      = output.data() +
                     static_cast<std::uint64_t>(index) * geometry.head_width;
        for (std::int32_t element = 0; element < geometry.head_width; ++element) {
            const float value =
                std::bit_cast<float>(static_cast<std::uint32_t>(words[element]) << 16) * scale_2;
            staged[element] = static_cast<std::byte>(encode_e4m3_rn_satfinite(value));
        }
    }
}

struct PleNf4Table::Impl {
    struct Shard {
        artifact::MappedRange pages;
        Nf4Bf16Lut lut;
        std::uint64_t row_begin     = 0; // First global row of the shard.
        std::uint64_t rows          = 0;
        std::uint64_t rows_per_page = 0;
        std::uint32_t row_bytes     = 0;
    };

    std::vector<Shard> shards; // Binding order: shard i+1 begins where shard i ends.
    std::int32_t head_width    = 0;
};

namespace {

std::uint32_t nf4_row_bytes(std::int32_t row_width) {
    return static_cast<std::uint32_t>(row_width / 2 + row_width / 16);
}

std::uint64_t paged_row_offset(std::uint64_t rows_per_page, std::uint32_t row_bytes,
                               std::uint64_t local_row) {
    return local_row / rows_per_page * 4096 + local_row % rows_per_page * row_bytes;
}

} // namespace

PleNf4Table::PleNf4Table(const artifact::Reader& reader, const artifact::Binding& table)
    : impl_(std::make_unique<Impl>()) {
    if (table.parts.empty()) { throw artifact::ArtifactError("PLE NF4 table has no shards"); }
    std::int32_t row_width = 0;
    for (const auto& part : table.parts) {
        const auto& geometry = reader.geometry(part.object);
        if (geometry.format != QType::NF4_G16_E4M3FN ||
            geometry.layout != QuantLayout::RowPagedG16_4K || geometry.shape.size() != 2 ||
            !geometry.shape[1] || geometry.shape[1] % 16 ||
            (row_width && geometry.shape[1] != static_cast<std::uint64_t>(row_width)) ||
            part.begin || part.end != geometry.elements) {
            throw artifact::ArtifactError(
                "PLE NF4 requires complete NF4 G16 RowPagedG16_4K shards of one width");
        }
        row_width = static_cast<std::int32_t>(geometry.shape[1]);
        std::array<std::byte, 4> word{};
        reader.read_into(reader.directory().tensor(part.object).offset + geometry.divisor_offset,
                         word);
        std::uint32_t bits = 0;
        for (int byte = 0; byte < 4; ++byte) {
            bits |= static_cast<std::uint32_t>(word[byte]) << (8 * byte);
        }
        const auto divisor = std::bit_cast<float>(bits);
        if (!(divisor > 0.0F) || !std::isfinite(divisor)) {
            throw artifact::ArtifactError("PLE NF4 shard requires a positive finite divisor");
        }
        Impl::Shard shard;
        shard.rows          = geometry.shape[0];
        shard.row_begin     = rows_;
        shard.rows_per_page = 4096 / nf4_row_bytes(row_width);
        shard.row_bytes     = nf4_row_bytes(row_width);
        if (!shard.rows_per_page) {
            throw artifact::ArtifactError("PLE NF4 row exceeds one page");
        }
        shard.pages = reader.map_range(reader.directory().tensor(part.object).offset,
                                       geometry.bytes);
        try {
            shard.lut = make_nf4_bf16_lut(divisor);
        } catch (const std::invalid_argument& error) {
            throw artifact::ArtifactError(std::string("PLE NF4 shard divisor: ") + error.what());
        }
        rows_ += shard.rows;
        impl_->shards.push_back(std::move(shard));
    }
    head_width_ = row_width;
    impl_->head_width = row_width;
}

PleNf4Table::PleNf4Table(std::span<const ShardSpec> shards)
    : impl_(std::make_unique<Impl>()) {
    if (shards.empty()) { throw std::invalid_argument("PLE NF4 table has no shards"); }
    std::int32_t row_width = 0;
    for (const auto& spec : shards) {
        if (spec.rows == 0 || spec.row_width <= 0 || spec.row_width % 16 ||
            (row_width && spec.row_width != row_width) || !(spec.divisor > 0.0F) ||
            !std::isfinite(spec.divisor)) {
            throw std::invalid_argument("PLE NF4 shard spec is invalid");
        }
        row_width = spec.row_width;
        Impl::Shard shard;
        shard.pages         = spec.pages;
        shard.rows          = spec.rows;
        shard.row_begin     = rows_;
        shard.rows_per_page = 4096 / nf4_row_bytes(row_width);
        shard.row_bytes     = nf4_row_bytes(row_width);
        if (!shard.rows_per_page) {
            throw std::invalid_argument("PLE NF4 row exceeds one page");
        }
        const auto required =
            (spec.rows + shard.rows_per_page - 1) / shard.rows_per_page * 4096;
        if (spec.pages.size() < required) {
            throw std::invalid_argument("PLE NF4 shard pages are shorter than its rows");
        }
        shard.lut = make_nf4_bf16_lut(spec.divisor);
        rows_ += shard.rows;
        impl_->shards.push_back(std::move(shard));
    }
    head_width_       = row_width;
    impl_->head_width = row_width;
}

PleNf4Table::PleNf4Table(PleNf4Table&&) noexcept = default;
PleNf4Table& PleNf4Table::operator=(PleNf4Table&&) noexcept = default;
PleNf4Table::~PleNf4Table()                                 = default;

std::size_t PleNf4Table::shard_count() const noexcept { return impl_->shards.size(); }

void PleNf4Table::gather(std::span<const PleIds> ids, std::span<std::byte> output) const {
    NINFER_PERF_SCOPE("ninfer.host/1|ple.gather.nf4");
    const std::int32_t width = head_width_;
    if (width <= 0 || width % 16) {
        throw std::invalid_argument("PLE NF4 table has an invalid row width");
    }
    const std::uint64_t required =
        static_cast<std::uint64_t>(ids.size()) * kPleHeads * width * sizeof(std::uint16_t);
    if (output.size() != required) {
        throw std::invalid_argument("PLE NF4 gathered output has the wrong byte length");
    }
    // The same page-fault windowing as the FP8 gather: one row's interleaved code+scale
    // bytes sit in one 4096-byte page, so an uncached row is one fault.
    constexpr std::size_t kPrefetchRows = 512;
    const std::size_t rows              = ids.size() * kPleHeads;
    const auto& shards                  = impl_->shards;
    // Shard selection by global row range (shards are contiguous in binding order).
    const auto locate = [&shards](std::uint64_t row) -> const Impl::Shard& {
        const auto it = std::lower_bound(
            shards.begin(), shards.end(), row, [](const Impl::Shard& shard, std::uint64_t value) {
                return shard.row_begin + shard.rows <= value;
            });
        if (it == shards.end() || row >= it->row_begin + it->rows) {
            throw std::out_of_range("PLE row ID is outside the table");
        }
        return *it;
    };
    const auto row_id = [&ids](std::size_t index) -> std::uint64_t {
        return ids[index / kPleHeads][index % kPleHeads];
    };
    auto* staged = reinterpret_cast<std::uint16_t*>(output.data());
    std::vector<std::uint16_t> decoded(static_cast<std::size_t>(width));
    std::vector<std::byte> row_bytes_storage(nf4_row_bytes(width));
    std::size_t prefetched = 0;
    for (std::size_t index = 0; index < rows; ++index) {
        for (const std::size_t end = std::min(rows, index + kPrefetchRows); prefetched < end;
             ++prefetched) {
            const std::uint64_t row = row_id(prefetched);
            const auto& shard       = locate(row);
            shard.pages.prefetch(paged_row_offset(shard.rows_per_page, shard.row_bytes,
                                                  row - shard.row_begin),
                                 shard.row_bytes);
        }
        const std::uint64_t row         = row_id(index);
        const auto& shard               = locate(row);
        const std::uint64_t local       = row - shard.row_begin;
        shard.pages.copy(paged_row_offset(shard.rows_per_page, shard.row_bytes, local),
                         row_bytes_storage);
        decode_nf4_row(row_bytes_storage, shard.lut, decoded);
        std::copy_n(decoded.begin(), width,
                    staged + static_cast<std::uint64_t>(index) * static_cast<std::size_t>(width));
    }
}

} // namespace ninfer::models::qwen3_8_flash_next
