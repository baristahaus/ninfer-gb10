#include "ops/gated_residual/mix/fp8/rtx5090/dispatch.h"

#include <stdexcept>
#include <string>

namespace ninfer::ops::detail::hc::mix::fp8 {
namespace {
constexpr Implementation kImplementations[] = {
    {Hc2048::kWidth, Hc2048::kRank, capacity_h2048, launch_h2048},
    {Hc5120::kWidth, Hc5120::kRank, capacity_h5120, launch_h5120},
};
} // namespace

const Implementation& implementation(LinearProfile down, LinearProfile up) {
    for (const auto& entry : kImplementations) {
        const int total = entry.width * hc::kStreams;
        if (down.n == entry.rank && down.k == total && up.n == total && up.k == entry.rank)
            return entry;
    }
    std::string supported;
    for (const auto& entry : kImplementations)
        supported += (supported.empty() ? "hidden_width x hc_rank " : ", ") +
                     std::to_string(entry.width) + "x" + std::to_string(entry.rank);
    throw std::invalid_argument("hc_mix FP8: unsupported down/up geometry: got down " +
                                std::to_string(down.n) + "x" + std::to_string(down.k) + ", up " +
                                std::to_string(up.n) + "x" + std::to_string(up.k) + "; this target " +
                                "instantiates " + supported);
}
} // namespace ninfer::ops::detail::hc::mix::fp8
