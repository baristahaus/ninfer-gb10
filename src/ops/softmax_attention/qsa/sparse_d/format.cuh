#pragma once

#include "ninfer/observability/resources.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail::qsa::split_d {

// The official's cache-format descriptors, reduced to the one storage this route reads.
//
// Our Fp8E4M3Row256 cache is E4M3 codes with ONE exact FP16 multiplier per 256-code row;
// the official's Fp8E4m3fnGroup128Ue8m0 is the same codes with two ue8m0 exponents per row.
// The ported body branches on the *codes* format, so we keep the official's tag (their FP16
// expansion path) and override the scale descriptor: Float16 over the full 256-code row,
// which makes scale_bytes == 2 and group_size == 256. sparse_gqa_stage / wait_stage read
// that multiplier directly (see tile.cuh); no exponent expansion or residual applies.
enum class KvCacheVectorFormat {
    BFloat16,
    Float16,
    Int8Group64F16,
    Fp8E4m3fnGroup128Ue8m0,
    Nvfp4Group16Ue4m3,
};

enum class KvCacheScaleFormat : std::uint8_t { None, Float16, Ue8m0, Ue4m3 };

struct KvCacheFormatInfo {
    int value_bits;
    int group_size; // Zero for direct values; groups run along contiguous features.
    KvCacheScaleFormat scale;

    [[nodiscard]] constexpr int scale_bytes() const noexcept {
        return scale == KvCacheScaleFormat::None ? 0 : scale == KvCacheScaleFormat::Float16 ? 2 : 1;
    }
};

[[nodiscard]] constexpr KvCacheFormatInfo kv_cache_format_info(KvCacheVectorFormat format) {
    switch (format) {
    case KvCacheVectorFormat::BFloat16:
        return {16, 0, KvCacheScaleFormat::None};
    case KvCacheVectorFormat::Float16:
        return {16, 0, KvCacheScaleFormat::None};
    case KvCacheVectorFormat::Int8Group64F16:
        return {8, 64, KvCacheScaleFormat::Float16};
    case KvCacheVectorFormat::Fp8E4m3fnGroup128Ue8m0:
        return {8, 256, KvCacheScaleFormat::Float16};
    case KvCacheVectorFormat::Nvfp4Group16Ue4m3:
        return {4, 16, KvCacheScaleFormat::Ue4m3};
    }
    throw std::invalid_argument("unknown KV-cache vector format");
}

struct KvCacheProfileInfo {
    KvCacheVectorFormat key, value;
    const char* name;
};

[[nodiscard]] constexpr KvCacheProfileInfo kv_cache_profile_info(KvCacheStorage storage) {
    switch (storage) {
    case KvCacheStorage::BFloat16:
    case KvCacheStorage::BFloat16KeyValue:
        return {KvCacheVectorFormat::BFloat16, KvCacheVectorFormat::BFloat16, "bf16"};
    case KvCacheStorage::Int8Group64:
        return {KvCacheVectorFormat::Int8Group64F16, KvCacheVectorFormat::Int8Group64F16,
                "int8_g64"};
    case KvCacheStorage::Fp8E4M3Row256:
        return {KvCacheVectorFormat::Fp8E4m3fnGroup128Ue8m0,
                KvCacheVectorFormat::Fp8E4m3fnGroup128Ue8m0, "fp8_e4m3_row256"};
    case KvCacheStorage::Nvfp4Group16:
        return {KvCacheVectorFormat::Nvfp4Group16Ue4m3, KvCacheVectorFormat::Nvfp4Group16Ue4m3,
                "nvfp4_g16"};
    case KvCacheStorage::Fp8KeyNvfp4Value:
        return {KvCacheVectorFormat::Fp8E4m3fnGroup128Ue8m0, KvCacheVectorFormat::Nvfp4Group16Ue4m3,
                "fp8_key_nvfp4_value"};
    }
    throw std::invalid_argument("unknown KV-cache storage");
}

template <KvCacheStorage Storage>
inline constexpr bool kSparseQuantized =
    Storage != KvCacheStorage::BFloat16 && Storage != KvCacheStorage::BFloat16KeyValue;

template <KvCacheStorage Storage>
inline constexpr bool kSparseRotatedValue =
    kv_cache_profile_info(Storage).value == KvCacheVectorFormat::Nvfp4Group16Ue4m3;

} // namespace ninfer::ops::detail::qsa::split_d
