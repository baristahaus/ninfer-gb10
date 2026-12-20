#pragma once

#include <array>
#include <stdexcept>
#include <utility>

namespace ninfer::ops::detail::qsa {

// Shared by the QSA prepare kernels and the fused QSA launch.
inline constexpr int kHeadDim    = 256;
inline constexpr int kIndexDim   = 128;
inline constexpr int kIndexHeads = 4;
inline constexpr int kRatio      = 4;
inline constexpr float kTheta    = 1.0e7F;

struct HeadCounts {
    int query, kv;
    constexpr bool operator==(const HeadCounts&) const = default;
};

// Every QSA route is instantiated only for these query/KV head pairs. The 125B Flash-Next
// instance is 24/2; the Qwen4-35B instance is 16/2 (eight query heads per KV group).
inline constexpr std::array kRegisteredHeadCounts{
    HeadCounts{12, 1},
    HeadCounts{24, 2},
    HeadCounts{16, 2},
};

constexpr bool is_registered_head_geometry(HeadCounts heads) {
    for (const auto registered : kRegisteredHeadCounts)
        if (heads == registered) return true;
    return false;
}

template <int QueryHeads, int KvHeads>
struct HeadGeometry {
    static_assert(QueryHeads > 0 && KvHeads > 0 && QueryHeads % KvHeads == 0);
    static constexpr int query_heads = QueryHeads;
    static constexpr int kv_heads    = KvHeads;
    static constexpr int ratio       = QueryHeads / KvHeads;
    static constexpr HeadCounts counts{QueryHeads, KvHeads};
};

template <class Launch>
void dispatch_head_geometry(HeadCounts heads, const Launch& launch) {
    const bool matched = [&]<std::size_t... I>(std::index_sequence<I...>) {
        return ((heads == kRegisteredHeadCounts[I] &&
                 (launch.template operator()<
                      HeadGeometry<kRegisteredHeadCounts[I].query, kRegisteredHeadCounts[I].kv>>(),
                  true)) ||
                ...);
    }(std::make_index_sequence<kRegisteredHeadCounts.size()>{});
    if (!matched) throw std::invalid_argument("QSA: unsupported query/KV heads");
}

} // namespace ninfer::ops::detail::qsa
