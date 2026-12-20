// Q8 linear_swiglu shape table: one row per geometry.
#include "ops/linear/common/shape_table.h"
#include "ops/linear/swiglu/dispatch.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/linear/swiglu/q8/launch.cuh"
#include "ops/linear/kernels/q8/q8_instances.cuh"
#include "ops/linear/kernels/q8/q8_geometry.h"
#include <utility>
#include "ops/common/numeric/math.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/cuda/reduce.cuh"
#include <array>

namespace ninfer::ops::detail {
inline constexpr LinearShapeBand<LinearSwiGluLaunch> swiglu_bands_n12288_k2048[] = {
    {64, launch_q8_swiglu_mma<Q8A16MmaSchedule<32, 64, 64, 32, 16, 2, 3>>},
    {80, launch_q8_swiglu_mma<Q8A16MmaSchedule<32, 80, 64, 32, 16, 2, 3>>},
    {96, launch_q8_swiglu_mma<Q8A16MmaSchedule<32, 96, 64, 32, 16, 2, 2>>},
    {128, launch_q8_swiglu_mma<Q8A16MmaSchedule<64, 64, 64, 64, 16, 2, 2>>},
    {192, launch_q8_swiglu_mma<Q8A16MmaSchedule<32, 64, 64, 32, 16, 2, 3>>},
    {240, launch_q8_swiglu_mma<Q8A16MmaSchedule<128, 80, 64, 64, 16, 2, 2>>},
    {255, launch_q8_swiglu_mma<Q8A16MmaSchedule<32, 128, 64, 32, 16, 2, 2>>},
    {256, launch_q8_swiglu_mma<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>},
    {264, launch_q8_swiglu_mma<Q8A16MmaSchedule<64, 64, 64, 64, 16, 2, 2>>},
    {288, launch_q8_swiglu_mma<Q8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>},
    {320, launch_q8_swiglu_mma<Q8A16MmaSchedule<64, 64, 64, 64, 16, 2, 2>>},
    {384, launch_q8_swiglu_mma<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>},
    {448, launch_q8_swiglu_mma<Q8A16MmaSchedule<128, 64, 64, 64, 16, 2, 2>>},
    {512, launch_q8_swiglu_mma<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>},
    {560, launch_q8_swiglu_mma<Q8A16MmaSchedule<128, 80, 64, 64, 16, 2, 2>>},
    {0, launch_q8_swiglu_mma<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>},
};
using swiglu_34816_5120_Geometry = Q8LinearGeometry<34816, 5120>;
constexpr std::int32_t swiglu_34816_5120_kIntermediate =
    swiglu_34816_5120_Geometry::kOutputRows / 2;
constexpr std::int32_t swiglu_34816_5120_kLastSmallT = 40;
using swiglu_34816_5120_Launch = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);

template <int Capacity>
void swiglu_34816_5120_launch_tile(const Tensor& x, const Weight& weight, Tensor& out,
                                   cudaStream_t stream) {
    using Schedule =
        Q8A16SlicedKMmaSchedule<Capacity, Capacity == 24 ? 8 : 4, 1, 2, Q8ScaleAccess::Shared>;
    using RowPolicy = Q8SwiGluPairedRows<swiglu_34816_5120_kIntermediate>;
    static_assert((swiglu_34816_5120_Geometry::kInputRows % Schedule::kBlockK) == 0);
    static_assert((swiglu_34816_5120_kIntermediate % RowPolicy::kOutputRowsPerCta) == 0);
    const LinearBf16Output ignored_output{static_cast<__nv_bfloat16*>(out.data),
                                          swiglu_34816_5120_kIntermediate};
    const Q8SwiGluDirectEpilogue epilogue{};
    launch_q8_a16_sliced_k_mma<typename Schedule::template with_problem<
                                   swiglu_34816_5120_Geometry::kInputRows, Capacity, false>,
                               RowPolicy>(q8_linear_operands(x, weight), ignored_output, epilogue,
                                          stream);
    CUDA_CHECK(cudaGetLastError());
}

template <std::size_t... Offsets>
constexpr auto swiglu_34816_5120_make_launchers(std::index_sequence<Offsets...>) {
    return std::array<swiglu_34816_5120_Launch, sizeof...(Offsets)>{
        &swiglu_34816_5120_launch_tile<8 * (1 + static_cast<int>(Offsets))>...};
}

constexpr auto swiglu_34816_5120_kLaunchers =
    swiglu_34816_5120_make_launchers(std::make_index_sequence<swiglu_34816_5120_kLastSmallT / 8>{});
inline constexpr LinearShapeBand<LinearSwiGluLaunch> swiglu_bands_n34816_k5120[] = {
    {63, launch_q8_swiglu_mma<Q8A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>},
    {64, launch_q8_swiglu_mma<Q8A16MmaSchedule<64, 64, 128, 32, 16, 1, 2>>},
    {80, launch_q8_swiglu_mma<Q8A16MmaSchedule<64, 80, 128, 64, 8, 1, 2>>},
    {96, launch_q8_swiglu_mma<Q8A16MmaSchedule<64, 96, 128, 64, 8, 1, 2>>},
    {0, launch_q8_swiglu_mma<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>},
};

LinearSwiGluLaunch select_q8_swiglu_n34816_k5120(std::int32_t tokens) {
    if (tokens <= 40) return swiglu_34816_5120_kLaunchers[(tokens - 1) / 8];
    return select_linear_band<LinearSwiGluLaunch, &swiglu_bands_n34816_k5120[0]>(tokens);
}

constexpr LinearShapeRow<LinearSwiGluSelector> kShapeRows[] = {
    {12288, 2048, select_linear_band<LinearSwiGluLaunch, &swiglu_bands_n12288_k2048[0]>},
    {34816, 5120, select_q8_swiglu_n34816_k5120},
};
constexpr LinearShapeTable<LinearSwiGluSelector> kShapes{kShapeRows};

std::span<const LinearShapeRow<LinearSwiGluSelector>> q8_swiglu_shape_rows() {
    return kShapes.rows();
}
} // namespace ninfer::ops::detail
