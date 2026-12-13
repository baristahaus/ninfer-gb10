#include "ops/gated_residual/mix/bf16/launch.h"
#include "ops/gated_residual/mix/bf16/select.h"
#include "ops/gated_residual/mix/bf16/workspace.h"
#include <algorithm>
#include <array>
#include <limits>
#include <span>

namespace ninfer::ops::detail::hc::mix::bf16 {
namespace {
struct Route {
    int first, last;
    Plan plan;
};

constexpr int kLast = std::numeric_limits<int>::max();

// TMA80 admits one resident CTA per SM. On 170 SMs, the compact Down needs
// ceil(down_rows/32) row tiles, so the wave completes after floor(170/tiles)*80 columns:
// 1200/1360 for the 324/320-row geometry and 1440/1680 for the 260/256-row one. Past that
// wave a partitioned K avoids the long tail. The smaller-extent boundaries below are the
// token-tile and split-K crossovers, which depend on the token tile rather than the width.
constexpr std::array block_h2560{
    Route{1, 1, {Down::Gemv, Up::Folded16x16}},
    Route{2, 4, {Down::Simt, Up::Folded16x16}},
    Route{5, 32, {Down::Split8x16, Up::Folded16x16}},
    Route{33, 64, {Down::Split8x32, Up::Folded32x32}},
    Route{65, 96, {Down::Split8x32, Up::TmaFolded32x64}},
    Route{97, 128, {Down::TmaSplit4, Up::TmaFolded32x64}},
    Route{129, 160, {Down::Split8x32, Up::TmaFolded32x64}},
    Route{161, 192, {Down::TmaSplit4, Up::TmaFolded16x64}},
    Route{193, 224, {Down::Split8x32, Up::TmaFolded32x64}},
    Route{225, 256, {Down::TmaSplit2, Up::TmaFolded16x64}},
    Route{257, 320, {Down::Tma96Split4, Up::TmaFolded16x64}},
    Route{321, 448, {Down::TmaSplit4, Up::TmaFolded16x64}},
    Route{449, 672, {Down::Tma96Split4, Up::TmaFolded16x64}},
    Route{673, 1200, {Down::Tma80, Up::TmaFolded16x64}},
    Route{1201, kLast, {Down::Tma96Split4, Up::TmaFolded16x64}},
};
constexpr std::array final_h2560{
    Route{1, 1, {Down::Gemv, Up::Folded16x16}},
    Route{2, 4, {Down::Simt, Up::Folded16x16}},
    Route{5, 32, {Down::Split8x16, Up::Folded16x16}},
    Route{33, 64, {Down::Split8x32, Up::Folded32x32}},
    Route{65, 128, {Down::Split8x32, Up::TmaFolded32x64}},
    Route{129, 192, {Down::Tma96Split8, Up::TmaFolded16x64}},
    Route{193, 256, {Down::TmaSplit4, Up::TmaFolded32x64}},
    Route{257, 384, {Down::Tma96Split4, Up::TmaFolded16x64}},
    Route{385, 512, {Down::TmaSplit4, Up::TmaFolded16x64}},
    Route{513, 768, {Down::Tma96Split4, Up::TmaFolded16x64}},
    Route{769, 1360, {Down::Tma80, Up::TmaFolded16x64}},
    Route{1361, 1632, {Down::Tma96Split4, Up::TmaFolded16x64}},
    Route{1633, kLast, {Down::Tma96Split8, Up::TmaFolded16x64}},
};
constexpr std::array block_h2048{
    Route{1, 1, {Down::Gemv, Up::Folded16x16}},
    Route{2, 4, {Down::Simt, Up::Folded16x16}},
    Route{5, 32, {Down::Split8x16, Up::Folded16x16}},
    Route{33, 64, {Down::Split8x32, Up::Folded32x32}},
    Route{65, 96, {Down::Split8x32, Up::TmaFolded32x64}},
    Route{97, 128, {Down::TmaSplit4, Up::TmaFolded32x64}},
    Route{129, 160, {Down::Split8x32, Up::TmaFolded32x64}},
    Route{161, 192, {Down::TmaSplit4, Up::TmaFolded16x64}},
    Route{193, 224, {Down::Split8x32, Up::TmaFolded32x64}},
    Route{225, 256, {Down::TmaSplit2, Up::TmaFolded16x64}},
    Route{257, 320, {Down::Tma96Split4, Up::TmaFolded16x64}},
    Route{321, 448, {Down::TmaSplit4, Up::TmaFolded16x64}},
    Route{449, 672, {Down::Tma96Split4, Up::TmaFolded16x64}},
    Route{673, 1440, {Down::Tma80, Up::TmaFolded16x64}},
    Route{1441, kLast, {Down::Tma96Split4, Up::TmaFolded16x64}},
};
constexpr std::array final_h2048{
    Route{1, 1, {Down::Gemv, Up::Folded16x16}},
    Route{2, 4, {Down::Simt, Up::Folded16x16}},
    Route{5, 32, {Down::Split8x16, Up::Folded16x16}},
    Route{33, 64, {Down::Split8x32, Up::Folded32x32}},
    Route{65, 128, {Down::Split8x32, Up::TmaFolded32x64}},
    Route{129, 192, {Down::Tma96Split8, Up::TmaFolded16x64}},
    Route{193, 256, {Down::TmaSplit4, Up::TmaFolded32x64}},
    Route{257, 384, {Down::Tma96Split4, Up::TmaFolded16x64}},
    Route{385, 512, {Down::TmaSplit4, Up::TmaFolded16x64}},
    Route{513, 768, {Down::Tma96Split4, Up::TmaFolded16x64}},
    Route{769, 1680, {Down::Tma80, Up::TmaFolded16x64}},
    Route{1681, 2016, {Down::Tma96Split4, Up::TmaFolded16x64}},
    Route{2017, kLast, {Down::Tma96Split8, Up::TmaFolded16x64}},
};

constexpr bool closed(std::span<const Route> routes) {
    std::int64_t next = 1;
    for (const auto& route : routes) {
        if (route.first != next || route.last < route.first) return false;
        next = std::int64_t(route.last) + 1;
    }
    return next == std::int64_t(kLast) + 1;
}

static_assert(closed(block_h2560) && closed(final_h2560) && closed(block_h2048) &&
              closed(final_h2048));

std::span<const Route> routes(Shape shape, Kind kind) {
    if (shape == Shape{Hc2560::kWidth, Hc2560::kRank})
        return kind == Kind::Block ? std::span<const Route>{block_h2560}
                                   : std::span<const Route>{final_h2560};
    return kind == Kind::Block ? std::span<const Route>{block_h2048}
                               : std::span<const Route>{final_h2048};
}

Plan select_routes(std::span<const Route> table, Kind kind, std::int32_t columns) {
    validate_interval(columns, columns);
    for (const auto& route : table)
        if (columns >= route.first && columns <= route.last) return route.plan;
    throw std::logic_error("hc_mix: missing production route");
}

Plan select_h2560(Kind kind, std::int32_t columns) {
    return select_routes(routes(Shape{Hc2560::kWidth, Hc2560::kRank}, kind), kind, columns);
}

Plan select_h2048(Kind kind, std::int32_t columns) {
    return select_routes(routes(Shape{Hc2048::kWidth, Hc2048::kRank}, kind), kind, columns);
}

constexpr Implementation kImplementations[]{
    {Shape{Hc2560::kWidth, Hc2560::kRank}, select_h2560, launch_h2560},
    {Shape{Hc2048::kWidth, Hc2048::kRank}, select_h2048, launch_h2048},
};
} // namespace

const Implementation& implementation(Shape shape) {
    for (const auto& entry : kImplementations)
        if (entry.shape == shape) return entry;
    throw std::invalid_argument("hc_mix: this target has no instantiation for the geometry");
}

std::size_t capacity(Weights weights, std::int32_t first, std::int32_t last) {
    const auto shape = resolve(weights);
    describe_weights(shape, weights);
    validate_interval(first, last);
    std::size_t peak = 0;
    // Each route's allocation grows monotonically; the complete interval need not.
    for (const auto& route : routes(shape, weights.kind)) {
        if (route.last < first || route.first > last) continue;
        peak = std::max(peak, layout(shape, weights.kind, std::min(last, route.last),
                                     split_factor(route.plan.down))
                                  .bytes);
    }
    return peak;
}
} // namespace ninfer::ops::detail::hc::mix::bf16
