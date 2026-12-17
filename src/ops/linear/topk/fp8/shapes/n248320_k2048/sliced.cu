#include "ops/linear/topk/fp8/kernel/sliced.cuh"

namespace ninfer::ops::detail {
namespace {

using Geometry = Fp8N248320K2048;

constexpr int kLastCapacity = 40;
static_assert(kLastCapacity == kLinearTopKNarrowMaxColumns);

// The 35B DFlash2 draft head. `RoundScoreToBf16` keeps the candidate set and the published
// scores bitwise identical to the separate linear + column_topk route the round ran before
// (the head GEMM's BF16 logits are what column_topk ranks). The ladder stops at 40 columns:
// that is the dense vocabulary route's sliced-K range, and each capacity's warp split matches
// the route's schedule at that token extent, so the accumulated sums are bitwise the head
// GEMM's. Beyond 40 the dense route switches to its whole-tile GEMM class, which this
// 16-rows-per-CTA producer cannot reproduce; wider rounds keep the separate route.
template <int Capacity, int KWarps>
void launch_tile(const Tensor& hidden, const Weight& head, const Tensor*,
                 const LinearTopKWorkspace& workspace, cudaStream_t stream) {
    constexpr int valid_rows = kLinearTopKNarrowValidRows;
    using Schedule           = Fp8A16SlicedKMmaSchedule<KWarps, Capacity, 2>;
    static_assert((Geometry::kInputRows % Schedule::kBlockK) == 0);
    fp8_grouped_ksplit_topk_kernel<Capacity, Schedule, Geometry::kInputRows, true>
        <<<workspace.producer_groups, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(hidden.data),
            static_cast<const std::uint8_t*>(head.qdata),
            static_cast<const __nv_bfloat16*>(head.scales), valid_rows,
            static_cast<std::uint64_t*>(workspace.partial_keys.data), workspace.producer_groups,
            hidden.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

constexpr int warps_for(int capacity) { return capacity <= 24 ? 8 : 4; }

template <std::size_t... Indices>
constexpr auto make_launchers(std::index_sequence<Indices...>) {
    return std::array<LinearTopKProducer, sizeof...(Indices)>{
        &launch_tile<8 * (1 + static_cast<int>(Indices)),
                     warps_for(8 * (1 + static_cast<int>(Indices)))>...};
}

constexpr auto kLaunchers = make_launchers(std::make_index_sequence<kLastCapacity / 8>{});

} // namespace

LinearTopKProducer select_topk_fp8_n248320_k2048_sliced(int columns) {
    if (columns > kLastCapacity) {
        throw std::invalid_argument("linear_topk: draft-head column extent exceeds its ladder");
    }
    return kLaunchers[(columns - 1) / 8];
}
} // namespace ninfer::ops::detail
