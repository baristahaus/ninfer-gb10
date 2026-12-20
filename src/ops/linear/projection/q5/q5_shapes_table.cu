// q5 projection shape table: one row per geometry.
#include "ops/linear/common/shape_table.h"
#include "ops/linear/projection/q5/q5_dispatch.h"
#include <stdexcept>
namespace ninfer::ops::detail {
inline constexpr LinearShapeBand<Q5Launch> q5_bands_n1024_k5120[] = {
    // Selected with complete-Op cold CUDA Graph measurements on RTX 5090.
    {8, launch_q5_a16_direct_r2_t4_w2_g8_b4},
    {16, launch_q5_a16_sliced_r16_t8_w4_s2},
    {32, launch_q5_a16_sliced_r16_t16_w4_s2},
    {64, launch_q5_a16_sliced_r16_t32_w4_s2},
    {80, launch_q5_a16_sliced_r16_t16_w4_s2},
    {112, launch_q5_a16_sliced_r32_t24_w4_s2_pairwise},
    {160, launch_q5_a16_sliced_r32_t32_w4_s2},
    {480, launch_q5_a16_sliced_r32_t32_w4_s1},
    {640, launch_q5_a16_sliced_r32_t64_w2_s2},
    {768, launch_q5_a16_sliced_r32_t32_w4_s1},
    {1280, launch_q5_a16_mma_r32_t128},
    {1344, launch_q5_a16_sliced_r32_t64_w2_s1},
    {0, launch_q5_a16_mma_r64_t128},
};
Q5Launch select_q5_n1152_k1152(std::int32_t tokens) {
    if (tokens > 131072 || tokens % 4 != 0)
        throw std::invalid_argument("q5 linear: T must be a multiple of 4 in [4,131072]");
    // Selected with complete-Op cold CUDA Graph measurements on RTX 5090.
    if (tokens <= 8) return launch_q5_a16_direct_r2_t4_w2_g8_b4;
    if (tokens <= 64) return launch_q5_a16_sliced_r16_t16_w4_s2;
    if (tokens <= 128) return launch_q5_a16_sliced_r16_t16_w2_s2;
    if (tokens <= 576) return launch_q5_a16_sliced_r32_t32_w2_s2;
    if (tokens <= 1152) return launch_q5_a16_mma_r32_t128;
    return launch_q5_a16_mma_r64_t128;
}
Q5Launch select_q5_n1152_k4304(std::int32_t tokens) {
    if (tokens > 131072 || tokens % 4 != 0)
        throw std::invalid_argument("q5 linear: T must be a multiple of 4 in [4,131072]");
    // Selected with complete-Op cold CUDA Graph measurements on RTX 5090.
    if (tokens <= 8) return launch_q5_a16_direct_r2_t4_w2_g8_b4;
    if (tokens <= 32) return launch_q5_a16_sliced_r16_t16_w4_s2;
    if (tokens <= 48) return launch_q5_a16_sliced_r16_t24_w4_s2;
    if (tokens <= 64) return launch_q5_a16_sliced_r16_t32_w4_s2;
    if (tokens <= 96) return launch_q5_a16_sliced_r32_t24_w4_s2_pairwise;
    if (tokens <= 288) return launch_q5_a16_sliced_r32_t32_w4_s2;
    if (tokens <= 448) return launch_q5_a16_sliced_r32_t32_w4_s1;
    if (tokens <= 576) return launch_q5_a16_sliced_r32_t64_w2_s2;
    if (tokens <= 672) return launch_q5_a16_sliced_r32_t32_w4_s1;
    if (tokens <= 1152) return launch_q5_a16_mma_r32_t128;
    if (tokens <= 1536) return launch_q5_a16_mma_r64_t96_k128_s1_a1;
    return launch_q5_a16_mma_r64_t128;
}
inline constexpr LinearShapeBand<Q5Launch> q5_bands_n5120_k6144[] = {
    // Selected with complete-Op cold CUDA Graph measurements on RTX 5090.
    {8, launch_q5_a16_sliced_r16_t8_w4_s2},
    {16, launch_q5_a16_sliced_r16_t16_w4_s2},
    {32, launch_q5_a16_sliced_r32_t32_w4_s2},
    {48, launch_q5_a16_sliced_r32_t24_w4_s2_pairwise},
    {64, launch_q5_a16_sliced_r32_t32_w4_s2},
    {128, launch_q5_a16_sliced_r32_t32_w4_s1},
    {160, launch_q5_a16_sliced_r32_t64_w2_s1},
    {256, launch_q5_a16_mma_r32_t128},
    {0, launch_q5_a16_mma_r64_t128},
};
inline constexpr LinearShapeBand<Q5Launch> q5_bands_n5120_k17408[] = {
    // Selected with complete-Op cold CUDA Graph measurements on RTX 5090.
    {8, launch_q5_a16_sliced_r16_t8_w4_s2},
    {16, launch_q5_a16_sliced_r16_t16_w4_s2},
    {24, launch_q5_a16_sliced_r32_t24_w4_s2_pairwise},
    {32, launch_q5_a16_sliced_r32_t32_w4_s2},
    {48, launch_q5_a16_sliced_r32_t24_w4_s2_pairwise},
    {128, launch_q5_a16_sliced_r32_t32_w4_s1},
    {160, launch_q5_a16_sliced_r32_t64_w2_s1},
    {256, launch_q5_a16_mma_r32_t128},
    {0, launch_q5_a16_mma_r64_t128},
};
inline constexpr LinearShapeBand<Q5Launch> q5_bands_n6144_k5120[] = {
    // Selected with complete-Op cold CUDA Graph measurements on RTX 5090.
    {8, launch_q5_a16_sliced_r16_t8_w4_s2},
    {16, launch_q5_a16_sliced_r16_t16_w4_s2},
    {24, launch_q5_a16_sliced_r16_t24_w4_s2},
    {32, launch_q5_a16_sliced_r32_t16_w4_s2},
    {160, launch_q5_a16_sliced_r32_t32_w4_s1},
    {192, launch_q5_a16_sliced_r32_t64_w2_s1},
    {384, launch_q5_a16_mma_r64_t128},
    {448, launch_q5_a16_sliced_r32_t64_w2_s1},
    {672, launch_q5_a16_mma_r64_t96_k128_s1_a1},
    {0, launch_q5_a16_mma_r64_t128},
};
inline constexpr LinearShapeBand<Q5Launch> q5_bands_n7168_k5120[] = {
    // Selected with complete-Op cold CUDA Graph measurements on RTX 5090.
    {8, launch_q5_a16_sliced_r16_t8_w4_s2},
    {16, launch_q5_a16_sliced_r16_t16_w4_s2},
    {24, launch_q5_a16_sliced_r16_t24_w4_s2},
    {32, launch_q5_a16_sliced_r32_t16_w4_s2},
    {96, launch_q5_a16_sliced_r32_t32_w4_s1},
    {128, launch_q5_a16_mma_r32_t128},
    {192, launch_q5_a16_sliced_r32_t64_w2_s1},
    {384, launch_q5_a16_mma_r64_t128},
    {576, launch_q5_a16_mma_r64_t96_k128_s1_a1},
    {0, launch_q5_a16_mma_r64_t128},
};
inline constexpr LinearShapeBand<Q5Launch> q5_bands_n17408_k5120[] = {
    // The groupwise recipe's MLP up rows (Q5, one parent per role). The ladder mirrors
    // n7168_k5120, the nearest same-K sibling; only the row count differs.
    {8, launch_q5_a16_sliced_r16_t8_w4_s2},
    {16, launch_q5_a16_sliced_r16_t16_w4_s2},
    {24, launch_q5_a16_sliced_r16_t24_w4_s2},
    {32, launch_q5_a16_sliced_r32_t16_w4_s2},
    {96, launch_q5_a16_sliced_r32_t32_w4_s1},
    {128, launch_q5_a16_mma_r32_t128},
    {192, launch_q5_a16_sliced_r32_t64_w2_s1},
    {384, launch_q5_a16_mma_r64_t128},
    {576, launch_q5_a16_mma_r64_t96_k128_s1_a1},
    {0, launch_q5_a16_mma_r64_t128},
};
constexpr LinearShapeRow<Q5LaunchSelector> kShapeRows[] = {
    {1024, 5120, select_linear_band<Q5Launch, &q5_bands_n1024_k5120[0]>},
    {6144, 5120, select_linear_band<Q5Launch, &q5_bands_n6144_k5120[0]>},
    {17408, 5120, select_linear_band<Q5Launch, &q5_bands_n17408_k5120[0]>},
    {7168, 5120, select_linear_band<Q5Launch, &q5_bands_n7168_k5120[0]>},
    {5120, 6144, select_linear_band<Q5Launch, &q5_bands_n5120_k6144[0]>},
    {5120, 17408, select_linear_band<Q5Launch, &q5_bands_n5120_k17408[0]>},
    {1152, 1152, select_q5_n1152_k1152},
    {1152, 4304, select_q5_n1152_k4304},
};
constexpr LinearShapeTable<Q5LaunchSelector> kShapes{kShapeRows};
std::span<const LinearShapeRow<Q5LaunchSelector>> q5_shape_rows() { return kShapes.rows(); }
} // namespace ninfer::ops::detail
