// Q8 linear_pair shape table: one row per geometry.
#include "ops/linear/common/shape_table.h"
#include <stdexcept>
#include "ops/linear/pair/dispatch.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/linear/kernels/q8/q8_geometry.h"
#include "ops/linear/kernels/q8/q8_instances.cuh"
#include "ops/linear/kernels/q8/q8_sliced_k_launch.cuh"
#include "ops/linear/kernels/q8/q8_grouped_sliced_k_launch.cuh"
#include "ops/linear/kernels/q8/q8_mma_launch.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/cuda/reduce.cuh"
#include <utility>
#include "ops/common/numeric/math.h"
#include "ops/linear/pair/q8/dual_mma.cuh"
#include "ops/common/host/launch.h"
#include "ops/linear/kernels/q8/q8_simt_launch.cuh"

namespace ninfer::ops::detail {
constexpr int pair_1024_2048_kRows   = 1024;
constexpr int pair_1024_2048_kHidden = 2048;
using pair_1024_2048_PairOutput =
    LinearBf16SegmentedOutput<pair_1024_2048_kRows, pair_1024_2048_kRows>;

template <int TileCols, int KSplits, int NGroups, int MinBlocks>
void pair_1024_2048_launch_medium(const Tensor& x, const Weight& first_weight, const Weight&,
                                  Tensor& first_out, Tensor& second_out, cudaStream_t stream) {
    const auto* first_codes  = static_cast<const std::uint8_t*>(first_weight.qdata);
    const auto* first_scales = static_cast<const std::uint8_t*>(first_weight.scales);
    const pair_1024_2048_PairOutput output{static_cast<__nv_bfloat16*>(first_out.data),
                                           static_cast<__nv_bfloat16*>(second_out.data)};
    launch_q8_a16_grouped_sliced_k_mma<
        Q8A16GroupedSlicedKMmaSchedule<TileCols, KSplits, NGroups, 1, MinBlocks,
                                       pair_1024_2048_kHidden, Cache::cg, Cache::cg, false>>(
        Q8LinearOperands{static_cast<const __nv_bfloat16*>(x.data), first_codes, first_scales,
                         ((2 * pair_1024_2048_kRows) / 16) * 16, pair_1024_2048_kHidden, x.ne[1],
                         pair_1024_2048_kHidden},
        output, LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void pair_1024_2048_launch_concat(const Tensor& x, const Weight& first, const Weight&, Tensor& y0,
                                  Tensor& y1, cudaStream_t stream) {
    const pair_1024_2048_PairOutput output{static_cast<__nv_bfloat16*>(y0.data),
                                           static_cast<__nv_bfloat16*>(y1.data)};
    auto operands = q8_linear_operands(x, first);
    operands.rows = 2 * pair_1024_2048_kRows;
    launch_q8_a16_mma<Schedule>(operands, output, LinearIdentityEpilogue{}, stream);
}
template <class Schedule>
void pair_1024_2048_launch_concat_tail(const Tensor& x, const Weight& first, const Weight& second,
                                       Tensor& y0, Tensor& y1, cudaStream_t stream);
inline constexpr LinearShapeBand<LinearPairLaunch> pair_bands_n1024_k2048[] = {
    {48, pair_1024_2048_launch_medium<48, 4, 2, 3>},
    {64, pair_1024_2048_launch_medium<64, 4, 2, 2>},
    {80, pair_1024_2048_launch_medium<80, 4, 2, 1>},
    {88, pair_1024_2048_launch_medium<88, 4, 1, 1>},
    {96, pair_1024_2048_launch_medium<96, 4, 1, 1>},
    {104, pair_1024_2048_launch_medium<104, 4, 1, 1>},
    {112, pair_1024_2048_launch_medium<112, 4, 1, 1>},
    {128, pair_1024_2048_launch_medium<128, 2, 4, 2>},
    {160, pair_1024_2048_launch_medium<160, 2, 5, 2>},
    {192, pair_1024_2048_launch_medium<192, 2, 6, 2>},
    {384, pair_1024_2048_launch_concat<Q8A16MmaSchedule<32, 64, 64, 32, 16, 2, 3>>},
    {480, pair_1024_2048_launch_concat<Q8A16MmaSchedule<32, 96, 64, 32, 16, 2, 2>>},
    {640, pair_1024_2048_launch_concat<Q8A16MmaSchedule<32, 128, 64, 32, 16, 2, 2>>},
    {641, pair_1024_2048_launch_concat_tail<Q8A16MmaSchedule<32, 128, 64, 32, 16, 2, 2>>},
    {672, pair_1024_2048_launch_concat<Q8A16MmaSchedule<48, 96, 64, 48, 16, 2, 2>>},
    {680, pair_1024_2048_launch_concat_tail<Q8A16MmaSchedule<32, 96, 64, 32, 16, 2, 2>>},
    {784, pair_1024_2048_launch_concat<Q8A16MmaSchedule<48, 112, 64, 48, 16, 2, 2>>},
    {896, pair_1024_2048_launch_concat<Q8A16MmaSchedule<48, 128, 64, 48, 16, 2, 2>>},
    {960, pair_1024_2048_launch_concat<Q8A16MmaSchedule<96, 64, 64, 48, 16, 2, 2>>},
    {976, pair_1024_2048_launch_concat_tail<Q8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>},
    {1280, pair_1024_2048_launch_concat<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>},
    {1316, pair_1024_2048_launch_concat_tail<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>},
    {1344, pair_1024_2048_launch_concat<Q8A16MmaSchedule<128, 64, 64, 64, 16, 2, 2>>},
    {1345, pair_1024_2048_launch_concat_tail<Q8A16MmaSchedule<128, 64, 64, 64, 16, 2, 2>>},
    {1440, pair_1024_2048_launch_concat<Q8A16MmaSchedule<96, 96, 64, 48, 16, 2, 2>>},
    {1466, pair_1024_2048_launch_concat_tail<Q8A16MmaSchedule<96, 96, 64, 48, 16, 2, 2>>},
    {1680, pair_1024_2048_launch_concat<Q8A16MmaSchedule<128, 80, 64, 64, 16, 2, 2>>},
    {1708, pair_1024_2048_launch_concat_tail<Q8A16MmaSchedule<128, 80, 64, 64, 16, 2, 2>>},
    {1920, pair_1024_2048_launch_concat<Q8A16MmaSchedule<48, 128, 64, 48, 16, 2, 2>>},
    {1922, pair_1024_2048_launch_concat_tail<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>},
    {2016, pair_1024_2048_launch_concat<Q8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>},
    {2018, pair_1024_2048_launch_concat_tail<Q8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>},
    {2208, pair_1024_2048_launch_concat<Q8A16MmaSchedule<96, 96, 64, 48, 16, 2, 2>>},
    {2270, pair_1024_2048_launch_concat_tail<Q8A16MmaSchedule<96, 96, 64, 48, 16, 2, 2>>},
    {0, pair_1024_2048_launch_concat<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>},
};

template <class Schedule>
void pair_1024_2048_launch_concat_tail(const Tensor& x, const Weight& first, const Weight& second,
                                       Tensor& y0, Tensor& y1, cudaStream_t stream) {
    const int prefix = x.ne[1] / Schedule::kBlockTokens * Schedule::kBlockTokens;
    const int tail   = x.ne[1] - prefix;
    if (prefix <= 0 || tail < 1 || tail > 62)
        throw std::logic_error("linear_pair: invalid tuned prefix/tail decomposition");
    const auto prefix_x = x.slice(1, 0, prefix);
    auto prefix_y0      = y0.slice(1, 0, prefix);
    auto prefix_y1      = y1.slice(1, 0, prefix);
    pair_1024_2048_launch_concat<Schedule>(prefix_x, first, second, prefix_y0, prefix_y1, stream);
    const auto tail_x = x.slice(1, prefix, tail);
    auto tail_y0      = y0.slice(1, prefix, tail);
    auto tail_y1      = y1.slice(1, prefix, tail);
    select_linear_band<LinearPairLaunch, &pair_bands_n1024_k2048[0]>(tail)(
        tail_x, first, second, tail_y0, tail_y1, stream);
}

template <int TileCols, bool Full>
void pair_1024_5120_launch_variant(const Tensor& x, const Weight& first_weight,
                                   const Weight& second_weight, Tensor& first_out,
                                   Tensor& second_out, cudaStream_t stream) {
    constexpr int BM            = 32;
    constexpr int BN            = TileCols;
    const std::int32_t m        = first_weight.n;
    const std::int32_t k        = first_weight.k;
    const std::int32_t n        = x.ne[1];
    const std::int32_t padded_k = first_weight.padded_shape[1];
    const dim3 grid(static_cast<unsigned>(common::div_up(m, BM)),
                    static_cast<unsigned>(common::div_up(n, BN)), 1u);
    const auto* xp            = static_cast<const __nv_bfloat16*>(x.data);
    const auto* first_codes   = static_cast<const std::uint8_t*>(first_weight.qdata);
    const auto* first_scales  = static_cast<const std::uint8_t*>(first_weight.scales);
    const auto* second_codes  = static_cast<const std::uint8_t*>(second_weight.qdata);
    const auto* second_scales = static_cast<const std::uint8_t*>(second_weight.scales);
    auto* first_output        = static_cast<__nv_bfloat16*>(first_out.data);
    auto* second_output       = static_cast<__nv_bfloat16*>(second_out.data);
    q8_pair_gemm_mma_kernel<TileCols, Full><<<grid, (TileCols / 16) * 32, 0, stream>>>(
        xp, first_codes, first_scales, second_codes, second_scales, first_output, second_output, m,
        k, n, padded_k);
}

template <int TileCols>
void pair_1024_5120_launch_tile(bool full, const Tensor& x, const Weight& first_weight,
                                const Weight& second_weight, Tensor& first_out, Tensor& second_out,
                                cudaStream_t stream) {
    if (full) {
        pair_1024_5120_launch_variant<TileCols, true>(x, first_weight, second_weight, first_out,
                                                      second_out, stream);
    } else {
        pair_1024_5120_launch_variant<TileCols, false>(x, first_weight, second_weight, first_out,
                                                       second_out, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int TileCols>
void pair_1024_5120_launch_two_simt(const Tensor& x, const Weight& first_weight,
                                    const Weight& second_weight, Tensor& first_out,
                                    Tensor& second_out, cudaStream_t stream) {
    using Schedule = Q8A16SimtSchedule<8, TileCols, 1, 32, 2, Cache::cg, 1>;
    launch_q8_a16_simt<Schedule>(
        q8_linear_operands(x, first_weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(first_out.data), first_out.ne[0]},
        LinearIdentityEpilogue{}, stream);
    launch_q8_a16_simt<Schedule>(
        q8_linear_operands(x, second_weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(second_out.data), second_out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <int TileCols>
void pair_1024_5120_launch_dual(const Tensor& x, const Weight& w0, const Weight& w1, Tensor& y0,
                                Tensor& y1, cudaStream_t stream) {
    const bool full = x.ne[1] % TileCols == 0;
    common::for_each_token_slice(x.ne[1], TileCols, [&](int offset, int count) {
        const auto sx = x.slice(1, offset, count);
        auto s0       = y0.slice(1, offset, count);
        auto s1       = y1.slice(1, offset, count);
        pair_1024_5120_launch_tile<TileCols>(full, sx, w0, w1, s0, s1, stream);
    });
}

inline constexpr LinearShapeBand<LinearPairLaunch> pair_bands_n1024_k5120[] = {
    {85, pair_1024_5120_launch_two_simt<4>},
    {960, pair_1024_5120_launch_dual<64>},
    {0, pair_1024_5120_launch_dual<128>},
};
constexpr LinearShapeRow<LinearPairSelector> kShapeRows[] = {
    {1024, 2048, select_linear_band<LinearPairLaunch, &pair_bands_n1024_k2048[0]>},
    {1024, 5120, select_linear_band<LinearPairLaunch, &pair_bands_n1024_k5120[0]>},
};
constexpr LinearShapeTable<LinearPairSelector> kShapes{kShapeRows};

std::span<const LinearShapeRow<LinearPairSelector>> q8_pair_shape_rows() { return kShapes.rows(); }
} // namespace ninfer::ops::detail
