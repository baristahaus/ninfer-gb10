// q6 projection shape table: one row per geometry.
#include "ops/linear/common/shape_table.h"
#include "ops/linear/projection/q6/q6_dispatch.h"
#include <stdexcept>

namespace ninfer::ops::detail {
Q6Launch select_q6_n1152_k1536(std::int32_t tokens) {
    if (tokens > 131072 || tokens % 4 != 0) {
        throw std::invalid_argument("q6 linear: T must be a multiple of 4 in [4,131072]");
    }
    if (tokens <= 16) return launch_q6_a16_sliced_r16_t8_w4_s2;
    if (tokens <= 24) return launch_q6_a16_sliced_r16_t24_w4_s2;
    if (tokens <= 80) return launch_q6_a16_sliced_r16_t32_w4_s2;
    if (tokens <= 384) return launch_q6_a16_sliced_r32_t32_w4_s2;
    // This wider capacity wins both bulk anchors; the tiled MMA wins beyond this wave interval.
    if (tokens <= 1152) return launch_q6_a16_sliced_r32_t64_w2_s1;
    return launch_q6_a16_mma_r64_t128;
}

inline constexpr LinearShapeBand<Q6Launch> q6_bands_n248320_k2048[] = {
    // Capacity routes come from complete-Op cold Graph comparisons on RTX 5090.
    {16, launch_q6_a16_sliced_r32_t16_w4_s2}, {32, launch_q6_a16_sliced_r32_t32_w4_s1},
    {40, launch_q6_a16_mma_r64_t40_k128},     {48, launch_q6_a16_mma_r64_t48_k128},
    {56, launch_q6_a16_mma_r64_t56_k128},     {64, launch_q6_a16_sliced_r32_t64_w2_s1},
    {72, launch_q6_a16_mma_r64_t72_k128},     {80, launch_q6_a16_mma_r64_t80},
    {96, launch_q6_a16_mma_r64_t96},          {112, launch_q6_a16_mma_r64_t112},
    {0, launch_q6_a16_mma_r64_t128},
};
inline constexpr LinearShapeBand<Q6Launch> q6_bands_n248320_k5120[] = {
    // Capacity routes come from complete-Op cold Graph comparisons on RTX 5090.
    {8, launch_q6_a16_sliced_r16_t8_w4_s2},   {16, launch_q6_a16_sliced_r32_t16_w4_s2},
    {32, launch_q6_a16_sliced_r32_t32_w4_s1}, {48, launch_q6_a16_mma_r64_t48_k128},
    {56, launch_q6_a16_mma_r64_t56_k128},     {64, launch_q6_a16_mma_r64_t64_k128},
    {80, launch_q6_a16_mma_r64_t80},          {96, launch_q6_a16_mma_r64_t96},
    {112, launch_q6_a16_mma_r64_t112},        {0, launch_q6_a16_mma_r64_t128},
};
constexpr LinearShapeRow<Q6LaunchSelector> kShapeRows[] = {
    {248320, 5120, select_linear_band<Q6Launch, &q6_bands_n248320_k5120[0]>},
    {248320, 2048, select_linear_band<Q6Launch, &q6_bands_n248320_k2048[0]>},
    {1152, 1536, select_q6_n1152_k1536},
};
constexpr LinearShapeTable<Q6LaunchSelector> kShapes{kShapeRows};

std::span<const LinearShapeRow<Q6LaunchSelector>> q6_shape_rows() { return kShapes.rows(); }
} // namespace ninfer::ops::detail
