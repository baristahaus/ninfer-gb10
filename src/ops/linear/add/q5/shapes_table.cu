// Q5 linear_add shape table: one row per geometry.
#include "ops/linear/common/shape_table.h"
#include "ops/linear/add/dispatch.h"
#include "ops/linear/add/q5/launch.cuh"
#include "ops/linear/kernels/q5/q5_instances.cuh"

namespace ninfer::ops::detail {
void addq5_5120_6144_launch_wide_tail(const Tensor& x, const Weight& w, Tensor& residual,
                                      cudaStream_t stream);
inline constexpr LinearShapeBand<LinearAddLaunch> addq5_bands_n5120_k6144[] = {
    {8, launch_q5_add_sliced<q5_instances::SlicedR16T8W4S2>},
    {16, launch_q5_add_sliced<q5_instances::SlicedR16T16W4S2>},
    {24, launch_q5_add_sliced<q5_instances::SlicedR16T24W4S2>},
    {32, launch_q5_add_sliced<q5_instances::SlicedR32T32W4S2>},
    {48, launch_q5_add_sliced<q5_instances::SlicedR32T24W4S2Pairwise>},
    {64, launch_q5_add_sliced<q5_instances::SlicedR32T32W4S2>},
    {96, launch_q5_add_pointwise<q5_instances::MmaR32T32K128S2A2>},
    {128, launch_q5_add_sliced<q5_instances::SlicedR32T32W2S2>},
    {160, launch_q5_add_sliced<q5_instances::SlicedR32T64W2S1>},
    {256, launch_q5_add_pointwise<q5_instances::MmaR32T128>},
    {512, launch_q5_add_collective<q5_instances::MmaR64T128>},
    {0, addq5_5120_6144_launch_wide_tail},
};

void addq5_5120_6144_launch_wide_tail(const Tensor& x, const Weight& w, Tensor& residual,
                                      cudaStream_t stream) {
    constexpr auto wide_launch = launch_q5_add_collective<q5_instances::MmaR64T128>;
    const int wide             = (x.ne[1] / 512) * 512;
    const int tail             = x.ne[1] - wide;
    if (wide == 0 || tail == 0 || tail > 192) return wide_launch(x, w, residual, stream);
    const auto prefix_x = x.slice(1, 0, wide);
    auto prefix_out     = residual.slice(1, 0, wide);
    wide_launch(prefix_x, w, prefix_out, stream);
    const auto tail_x = x.slice(1, wide, tail);
    auto tail_out     = residual.slice(1, wide, tail);
    select_linear_band<LinearAddLaunch, &addq5_bands_n5120_k6144[0]>(tail)(tail_x, w, tail_out,
                                                                           stream);
}

void addq5_5120_17408_launch_wide_tail(const Tensor& x, const Weight& w, Tensor& residual,
                                       cudaStream_t stream);
inline constexpr LinearShapeBand<LinearAddLaunch> addq5_bands_n5120_k17408[] = {
    {8, launch_q5_add_sliced<q5_instances::SlicedR16T8W4S2>},
    {16, launch_q5_add_sliced<q5_instances::SlicedR16T16W4S2>},
    {24, launch_q5_add_sliced<q5_instances::SlicedR16T24W4S2>},
    {32, launch_q5_add_sliced<q5_instances::SlicedR32T32W4S2>},
    {48, launch_q5_add_sliced<q5_instances::SlicedR32T24W4S2Pairwise>},
    {64, launch_q5_add_sliced<q5_instances::SlicedR32T32W4S1>},
    {96, launch_q5_add_sliced<q5_instances::SlicedR32T32W4S1>},
    {128, launch_q5_add_sliced<q5_instances::SlicedR32T32W2S2>},
    {160, launch_q5_add_sliced<q5_instances::SlicedR32T64W2S1>},
    {256, launch_q5_add_pointwise<q5_instances::MmaR32T128>},
    {512, launch_q5_add_collective<q5_instances::MmaR64T128>},
    {0, addq5_5120_17408_launch_wide_tail},
};

void addq5_5120_17408_launch_wide_tail(const Tensor& x, const Weight& w, Tensor& residual,
                                       cudaStream_t stream) {
    constexpr auto wide_launch = launch_q5_add_collective<q5_instances::MmaR64T128>;
    const int wide             = (x.ne[1] / 512) * 512;
    const int tail             = x.ne[1] - wide;
    if (wide == 0 || tail == 0 || tail > 192) return wide_launch(x, w, residual, stream);
    const auto prefix_x = x.slice(1, 0, wide);
    auto prefix_out     = residual.slice(1, 0, wide);
    wide_launch(prefix_x, w, prefix_out, stream);
    const auto tail_x = x.slice(1, wide, tail);
    auto tail_out     = residual.slice(1, wide, tail);
    select_linear_band<LinearAddLaunch, &addq5_bands_n5120_k17408[0]>(tail)(tail_x, w, tail_out,
                                                                            stream);
}

constexpr LinearShapeRow<LinearAddSelector> kShapeRows[] = {
    {5120, 6144, select_linear_band<LinearAddLaunch, &addq5_bands_n5120_k6144[0]>},
    {5120, 17408, select_linear_band<LinearAddLaunch, &addq5_bands_n5120_k17408[0]>},
};
constexpr LinearShapeTable<LinearAddSelector> kShapes{kShapeRows};

std::span<const LinearShapeRow<LinearAddSelector>> q5_add_shape_rows() { return kShapes.rows(); }
} // namespace ninfer::ops::detail
