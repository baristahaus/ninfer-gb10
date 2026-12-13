#include "ops/gated_residual/mix/bf16/launch.h"
#include "ops/gated_residual/mix/bf16/select.h"
#include "ops/gated_residual/mix/bf16/workspace.h"
#include "ops/gated_residual/mix/bf16/implementation.h"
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

// Direct variants share one activation allocation; their wave counts differ.
constexpr std::array block_h2560{
    Route{1, 1, {Down::Gemv, Up::Gemv}},
    Route{2, 2, {Down::Simt, Up::Folded16x16}},
    Route{3, 4, {Down::Simt4, Up::Folded16x16}},
    Route{5, 24, {Down::Split8x16, Up::Folded16x16}},
    Route{25, 32, {Down::Split8x16, Up::TmaFolded16x64}},
    Route{33, 64, {Down::Split8x32, Up::TmaFolded16x64}},
    Route{65, 96, {Down::Tma96Split4, Up::TmaFolded32Warp64}},
    Route{97, 128, {Down::TmaSplit4, Up::TmaFolded16x64}},
    Route{129, 192, {Down::Tma96Split4, Up::TmaFolded32Warp64}},
    Route{193, 256, {Down::TmaSplit2, Up::TmaFolded32Warp64}},
    Route{257, 320, {Down::Tma96Split4, Up::TmaFolded32Warp64}},
    Route{321, 512, {Down::Direct64S6, Up::TmaFolded32Warp64}},
    Route{513, 1024, {Down::Direct128S4, Up::TmaPrefetched32Warp64}},
    Route{1025, kLast, {Down::Direct64S6, Up::TmaPrefetched32Warp64}},
};

constexpr std::array final_h2560{
    Route{1, 1, {Down::Gemv, Up::Gemv}},
    Route{2, 2, {Down::Simt, Up::Folded16x16}},
    Route{3, 4, {Down::Simt4, Up::Folded16x16}},
    Route{5, 24, {Down::Split8x16, Up::Folded16x16}},
    Route{25, 32, {Down::Split8x16, Up::TmaFolded16x64}},
    Route{33, 64, {Down::Split8x32, Up::TmaFolded16x64}},
    Route{65, 96, {Down::Split8x32, Up::TmaFolded32x64}},
    Route{97, 128, {Down::Split8x32, Up::TmaFolded16x64}},
    Route{129, 160, {Down::Tma96Split8, Up::TmaFolded32Warp64}},
    Route{161, 192, {Down::Tma96Split8, Up::TmaFolded16x64}},
    Route{193, 256, {Down::TmaSplit4, Up::TmaFolded32Warp64}},
    Route{257, 320, {Down::Tma96Split4, Up::TmaFolded32Warp64}},
    Route{321, 576, {Down::Direct64S6, Up::TmaFolded32Warp64}},
    Route{577, 768, {Down::Direct128S4, Up::TmaFolded32Warp64}},
    Route{769, 896, {Down::Direct64S3, Up::TmaFolded32Warp64}},
    Route{897, 1216, {Down::Direct64S3, Up::TmaPrefetched32Warp64}},
    Route{1217, kLast, {Down::Direct64S6, Up::TmaPrefetched32Warp64}},
};

constexpr bool closed(std::span<const Route> routes) {
    std::int64_t next = 1;
    for (const auto& route : routes) {
        if (route.first != next || route.last < route.first) return false;
        next = std::int64_t(route.last) + 1;
    }
    return next == std::int64_t(kLast) + 1;
}

// Qwen4.0 35B-A3B. The Down needs ceil(down_rows/64) row tiles for the Direct routes, so
// with 260/256 rows the 64-row-tile wave completes one tile earlier than for 324/320 rows;
// the Direct onset moves from 321/577 to 257/513 columns and the heuristic below scales the
// same wave model. The remaining token-tile boundaries carry over from the 125B table.
constexpr std::array block_h2048{
    Route{1, 1, {Down::Gemv, Up::Gemv}},
    Route{2, 2, {Down::Simt, Up::Folded16x16}},
    Route{3, 4, {Down::Simt4, Up::Folded16x16}},
    Route{5, 24, {Down::Split8x16, Up::Folded16x16}},
    Route{25, 32, {Down::Split8x16, Up::TmaFolded16x64}},
    Route{33, 64, {Down::Split8x32, Up::TmaFolded16x64}},
    Route{65, 96, {Down::Tma96Split4, Up::TmaFolded32Warp64}},
    Route{97, 128, {Down::TmaSplit4, Up::TmaFolded16x64}},
    Route{129, 192, {Down::Tma96Split4, Up::TmaFolded32Warp64}},
    Route{193, 256, {Down::TmaSplit2, Up::TmaFolded32Warp64}},
    Route{257, 512, {Down::Direct64S6, Up::TmaFolded32Warp64}},
    Route{513, 1024, {Down::Direct128S4, Up::TmaPrefetched32Warp64}},
    Route{1025, kLast, {Down::Direct64S6, Up::TmaPrefetched32Warp64}},
};

constexpr std::array final_h2048{
    Route{1, 1, {Down::Gemv, Up::Gemv}},
    Route{2, 2, {Down::Simt, Up::Folded16x16}},
    Route{3, 4, {Down::Simt4, Up::Folded16x16}},
    Route{5, 24, {Down::Split8x16, Up::Folded16x16}},
    Route{25, 32, {Down::Split8x16, Up::TmaFolded16x64}},
    Route{33, 64, {Down::Split8x32, Up::TmaFolded16x64}},
    Route{65, 96, {Down::Split8x32, Up::TmaFolded32x64}},
    Route{97, 128, {Down::Split8x32, Up::TmaFolded16x64}},
    Route{129, 160, {Down::Tma96Split8, Up::TmaFolded32Warp64}},
    Route{161, 192, {Down::Tma96Split8, Up::TmaFolded16x64}},
    Route{193, 256, {Down::TmaSplit4, Up::TmaFolded32Warp64}},
    Route{257, 512, {Down::Direct64S6, Up::TmaFolded32Warp64}},
    Route{513, 576, {Down::Direct64S6, Up::TmaFolded32Warp64}},
    Route{577, 768, {Down::Direct128S4, Up::TmaFolded32Warp64}},
    Route{769, 896, {Down::Direct64S3, Up::TmaFolded32Warp64}},
    Route{897, 1216, {Down::Direct64S3, Up::TmaPrefetched32Warp64}},
    Route{1217, kLast, {Down::Direct64S6, Up::TmaPrefetched32Warp64}},
};

static_assert(closed(block_h2560) && closed(final_h2560) && closed(block_h2048) &&
              closed(final_h2048));

constexpr Shape kH2560{Hc2560::kWidth, Hc2560::kRank}, kH2048{Hc2048::kWidth, Hc2048::kRank};

std::span<const Route> routes(Shape shape, Kind kind) {
    if (shape == kH2560)
        return kind == Kind::Block ? std::span<const Route>{block_h2560}
                                   : std::span<const Route>{final_h2560};
    return kind == Kind::Block ? std::span<const Route>{block_h2048}
                               : std::span<const Route>{final_h2048};
}

// Beyond the Direct onset the wave model picks the row tile that fills the machine.
Plan select_routes(Shape shape, Kind kind, std::int32_t columns) {
    validate_interval(columns, columns);
    for (const auto& route : routes(shape, kind)) {
        if (columns < route.first || columns > route.last) continue;
        auto plan              = route.plan;
        const int direct_start = kind == Kind::Block ? 1024 : 1216;
        if (columns > direct_start) {
            const std::int64_t tt = (std::int64_t(columns) + 63) / 64;
            const auto work64     = (((kind == Kind::Block ? 6 : 5) * tt + 47) / 48) * 64 * 64;
            const auto deep       = ((3 * tt + 47) / 48) * 128 * 64;
            const auto two        = ((3 * tt + 95) / 96) * 2 * 128 * 64;
            if (deep < two && deep <= work64)
                plan.down = Down::Direct128S4;
            else if (kind == Kind::Block ? 3 * two <= 4 * work64 : two <= work64)
                plan.down = Down::Direct128S2;
            else
                plan.down = Down::Direct64S6;
        }
        return plan;
    }
    throw std::logic_error("hc_mix: missing production route");
}

Plan select_h2560(Kind kind, std::int32_t columns) { return select_routes(kH2560, kind, columns); }

Plan select_h2048(Kind kind, std::int32_t columns) { return select_routes(kH2048, kind, columns); }

constexpr Implementation kImplementations[]{
    {kH2560, select_h2560, launch_h2560},
    {kH2048, select_h2048, launch_h2048},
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
