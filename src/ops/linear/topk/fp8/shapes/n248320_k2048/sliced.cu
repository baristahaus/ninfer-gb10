#include "ops/linear/topk/fp8/kernel/sliced.cuh"

namespace ninfer::ops::detail {
namespace {

// The 35B-class draft head: the full 248,320-row FP8 vocabulary at the 2048 hidden width. The
// kernel is the grouped K-split top-k mainloop compiled against K=2048 with the same per-warp K
// order and split combine the shipped head GEMM uses (Fp8A16SlicedKMmaSchedule<8, ..>), and the
// scores are rounded through BF16, so the published candidates and scores are bitwise the
// linear-then-column_topk pair it replaces.
template <int Capacity>
void launch_tile(const Tensor& hidden, const Weight& head, const Tensor*,
                 const LinearTopKWorkspace& workspace, cudaStream_t stream) {
    constexpr int valid_rows = kLinearTopKFullRows;
    using Schedule           = Fp8A16SlicedKMmaSchedule<8, Capacity, 2>;
    fp8_grouped_ksplit_topk_kernel<Capacity, Schedule, 2048, true>
        <<<workspace.producer_groups, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(hidden.data),
            static_cast<const std::uint8_t*>(head.qdata),
            static_cast<const __nv_bfloat16*>(head.scales), valid_rows,
            static_cast<std::uint64_t*>(workspace.partial_keys.data), workspace.producer_groups,
            hidden.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

template <std::size_t... Indices>
constexpr auto make_launchers(std::index_sequence<Indices...>) {
    return std::array<LinearTopKProducer, sizeof...(Indices)>{&launch_tile<8 * (1 + Indices)>...};
}

constexpr auto kLaunchers = make_launchers(std::make_index_sequence<3>{});

} // namespace

LinearTopKProducer select_topk_fp8_n248320_k2048_sliced(int columns) {
    return kLaunchers[(columns - 1) / 8];
}
} // namespace ninfer::ops::detail
