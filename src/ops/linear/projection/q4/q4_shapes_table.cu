// q4 projection shape table: one row per geometry.
#include "core/platform.h"
#include "ops/linear/common/shape_table.h"
#include "ops/linear/projection/q4/q4_dispatch.h"
#include "ops/linear/kernels/q4/q4_instance_launch.cuh"
#include <stdexcept>

namespace ninfer::ops::detail {
inline constexpr LinearShapeBand<Q4Launch> q4_bands_n1024_k5120[] = {
    // Selected with complete-Op cold CUDA Graph measurements on RTX 5090.
    {8, launch_q4_a16_simt_r4_t4_w2_g8_s2},
    {32, launch_q4_a16_sliced_r16_t16_w4_s2},
    {64, launch_q4_a16_sliced_r16_t32_w4_s2},
    {80, launch_q4_a16_sliced_r16_t16_w4_s2},
    {320, launch_q4_a16_sliced_r32_t32_w4_s2},
    {576, launch_q4_a16_sliced_r32_t32_w2_s2},
    {768, launch_q4_a16_mma_r32_t64_k64_wr16_wt32_s2_a2_b2},
    {1280, launch_q4_a16_mma_r32_t128_k64_s2_a2},
    {1344, launch_q4_a16_mma_r32_t64_k64_wr16_wt32_s2_a2_b2},
    {0, launch_q4_a16_mma_r64_t128},
};

Q4Launch select_q4_n3456_k1152(std::int32_t tokens) {
    if (tokens > 131072 || tokens % 4 != 0)
        throw std::invalid_argument("q4 linear: T must be a multiple of 4 in [4,131072]");
    // Selected with complete-Op cold CUDA Graph measurements on RTX 5090.
    if (tokens <= 16) return launch_q4_a16_sliced_r32_t16_w4_s2;
    if (tokens <= 64) return launch_q4_a16_sliced_r16_t16_w2_s2;
    if (tokens <= 96) return launch_q4_a16_sliced_r32_t32_w2_s2;
    if (tokens <= 128) return launch_q4_a16_mma_r32_t32_k128_s2_a2;
    if (tokens <= 192) return launch_q4_a16_sliced_r32_t32_w2_s2;
    if (tokens <= 256) return launch_q4_a16_mma_r32_t32_k128_s2_a2;
    if (tokens <= 320) return launch_q4_a16_sliced_r32_t32_w2_s2;
    if (tokens <= 384) return launch_q4_a16_mma_r32_t128_k64_s2_a2;
    return launch_q4_a16_mma_r64_t128;
}

inline constexpr LinearShapeBand<Q4Launch> q4_bands_n4096_k5120[] = {
    // Selected with complete-Op cold CUDA Graph measurements on RTX 5090.
    {8, launch_q4_a16_sliced_r16_t8_w4_s2},
    {16, launch_q4_a16_sliced_r32_t16_w4_s2},
    {64, launch_q4_a16_sliced_r32_t32_w4_s2},
    {96, launch_q4_a16_sliced_r32_t32_w4_s1},
    {128, launch_q4_a16_sliced_r32_t32_w2_s2},
    {320, launch_q4_a16_mma_r32_t32_k64_wr16_wt16_s3_a3_b2},
    {0, launch_q4_a16_mma_r64_t128},
};

Q4Launch select_q4_n4304_k1152(std::int32_t tokens) {
    if (tokens > 131072 || tokens % 4 != 0)
        throw std::invalid_argument("q4 linear: T must be a multiple of 4 in [4,131072]");
    // Selected with complete-Op cold CUDA Graph measurements on RTX 5090.
    if (tokens <= 16) return launch_q4_a16_sliced_r16_t16_w4_s2;
    if (tokens <= 32) return launch_q4_a16_sliced_r16_t32_w4_s2;
    if (tokens <= 64) return launch_q4_a16_sliced_r32_t32_w2_s2;
    if (tokens <= 96) return launch_q4_a16_mma_r32_t32_k128_s2_a2;
    if (tokens <= 384) return launch_q4_a16_sliced_r32_t32_w2_s2;
    return launch_q4_a16_mma_r64_t128;
}

inline constexpr LinearShapeBand<Q4Launch> q4_bands_n5120_k6144[] = {
    // Selected with complete-Op cold CUDA Graph measurements on RTX 5090.
    {8, launch_q4_a16_sliced_r16_t8_w4_s2},
    {16, launch_q4_a16_sliced_r16_t16_w4_s2},
    {64, launch_q4_a16_sliced_r32_t32_w4_s2},
    {96, launch_q4_a16_mma_r32_t32_k128_s2_a2},
    {128, launch_q4_a16_sliced_r32_t32_w2_s2},
    {192, launch_q4_a16_mma_r32_t64_k64_wr16_wt32_s3_a3_b2},
    {0, launch_q4_a16_mma_r64_t128},
};
inline constexpr LinearShapeBand<Q4Launch> q4_bands_n6144_k5120[] = {
    // Selected with complete-Op cold CUDA Graph measurements on RTX 5090.
    {8, launch_q4_a16_sliced_r16_t8_w4_s2},
    {16, launch_q4_a16_sliced_k5120_t16},
    {24, launch_q4_a16_sliced_k5120_t24},
    {48, launch_q4_a16_sliced_r32_t32_w4_s1},
    {64, launch_q4_a16_mma_r32_t32_k128_s2_a2},
    {96, launch_q4_a16_sliced_r32_t32_w4_s1},
    {192, launch_q4_a16_mma_r32_t64_k64_wr16_wt32_s2_a2_b2},
    {384, launch_q4_a16_mma_r64_t128},
    {640, launch_q4_a16_mma_r64_t64_k64_wr32_wt16_s2_a2_b2},
    {0, launch_q4_a16_mma_r64_t128},
};
inline constexpr LinearShapeBand<Q4Launch> q4_bands_n7168_k5120[] = {
    // Selected with complete-Op cold CUDA Graph measurements on RTX 5090.
    {8, launch_q4_a16_sliced_r16_t8_w4_s2},
    {16, launch_q4_a16_sliced_r16_t16_w4_s2},
    {24, launch_q4_a16_sliced_k5120_t24},
    {96, launch_q4_a16_sliced_r32_t32_w4_s1},
    {112, launch_q4_a16_mma_r32_t64_k64_wr16_wt32_s2_a2_b2},
    {128, launch_q4_a16_mma_r64_t48},
    {192, launch_q4_a16_mma_r64_t64_k64_wr32_wt16_s2_a2_b2},
    {288, launch_q4_a16_mma_r64_t96},
    {384, launch_q4_a16_mma_r64_t128},
    {448, launch_q4_a16_mma_r64_t64_k64_wr32_wt16_s2_a2_b2},
    {576, launch_q4_a16_mma_r64_t96},
    {0, launch_q4_a16_mma_r64_t128},
};
inline constexpr LinearShapeBand<Q4Launch> q4_bands_n10240_k5120[] = {
    // The GDN role-rows form's fused (query, key, value) projection: one parent of
    // 10240 rows (2048 + 2048 + 6144). The ladder mirrors n7168_k5120, the nearest
    // K=5120 sibling; only the row count differs.
    {8, launch_q4_a16_sliced_r16_t8_w4_s2},
    {16, launch_q4_a16_sliced_r16_t16_w4_s2},
    {24, launch_q4_a16_sliced_k5120_t24},
    {96, launch_q4_a16_sliced_r32_t32_w4_s1},
    {112, launch_q4_a16_mma_r32_t64_k64_wr16_wt32_s2_a2_b2},
    {128, launch_q4_a16_mma_r64_t48},
    {192, launch_q4_a16_mma_r64_t64_k64_wr32_wt16_s2_a2_b2},
    {288, launch_q4_a16_mma_r64_t96},
    {384, launch_q4_a16_mma_r64_t128},
    {448, launch_q4_a16_mma_r64_t64_k64_wr32_wt16_s2_a2_b2},
    {576, launch_q4_a16_mma_r64_t96},
    {0, launch_q4_a16_mma_r64_t128},
};
inline constexpr LinearShapeBand<Q4Launch> q4_bands_n17408_k5120[] = {
    // The groupwise recipe's MLP gate rows (Q4, one parent per role). The ladder mirrors
    // n34816_k5120, the same-K fused gate/up sibling; only the row count differs.
    {8, launch_q4_a16_sliced_r32_t8_w4_s2},   {16, launch_q4_a16_sliced_r32_t16_w4_s2},
    {63, launch_q4_a16_sliced_r32_t32_w4_s1}, {64, launch_q4_a16_mma_r64_t64_k128_s2_a1},
    {80, launch_q4_a16_mma_r64_t80},          {96, launch_q4_a16_mma_r64_t96},
    {120, launch_q4_a16_mma_r64_t120},        {128, launch_q4_a16_mma_r64_t128},
    {192, launch_q4_a16_mma_r64_t96},         {224, launch_q4_a16_mma_r64_t112},
    {240, launch_q4_a16_mma_r64_t120},        {256, launch_q4_a16_mma_r64_t128},
    {288, launch_q4_a16_mma_r64_t96},         {0, launch_q4_a16_mma_r64_t128},
};
inline constexpr LinearShapeBand<Q4Launch> q4_bands_n34816_k5120[] = {
    // Selected with complete-Op cold CUDA Graph measurements on RTX 5090.
    {8, launch_q4_a16_sliced_r32_t8_w4_s2},   {16, launch_q4_a16_sliced_r32_t16_w4_s2},
    {63, launch_q4_a16_sliced_r32_t32_w4_s1}, {64, launch_q4_a16_mma_r64_t64_k128_s2_a1},
    {80, launch_q4_a16_mma_r64_t80},          {96, launch_q4_a16_mma_r64_t96},
    {120, launch_q4_a16_mma_r64_t120},        {128, launch_q4_a16_mma_r64_t128},
    {192, launch_q4_a16_mma_r64_t96},         {224, launch_q4_a16_mma_r64_t112},
    {240, launch_q4_a16_mma_r64_t120},        {256, launch_q4_a16_mma_r64_t128},
    {288, launch_q4_a16_mma_r64_t96},         {0, launch_q4_a16_mma_r64_t128},
};
#if NINFER_TARGET_SPARK
using q4_124160_2560_Batch8 =
    Q4A16SlicedKMmaSchedule<16, 8, 8, 1, Cache::cg, Cache::ca, 2, 2560, 8>;
using q4_124160_2560_Batch16 =
    Q4A16SlicedKMmaSchedule<16, 16, 8, 1, Cache::cg, Cache::ca, 2, 2560, 16>;
inline constexpr LinearShapeBand<Q4Launch> q4_bands_n124160_k2560[] = {
    {8, launch_q4_a16_sliced_instance<q4_124160_2560_Batch8>},
    {16, launch_q4_a16_sliced_instance<q4_124160_2560_Batch16>},
    {32, launch_q4_a16_sliced_r32_t32_w4_s1},
    {64, launch_q4_a16_mma_r64_t64_k128_s2_a1},
    {0, launch_q4_a16_mma_r64_t128},
};
#else
inline constexpr LinearShapeBand<Q4Launch> q4_bands_n124160_k2560[] = {
    {8, launch_q4_a16_sliced_r32_t8_w4_s2},   {16, launch_q4_a16_sliced_r32_t16_w4_s2},
    {32, launch_q4_a16_sliced_r32_t32_w2_s2}, {64, launch_q4_a16_mma_r64_t64_k128_s2_a1},
    {0, launch_q4_a16_mma_r64_t128},
};
#endif
inline constexpr LinearShapeBand<Q4Launch> q4_bands_n131072_k2048[] = {
    // Selected with complete-Op cold CUDA Graph measurements on RTX 5090.
    {8, launch_q4_a16_sliced_r32_t8_w4_s2},   {16, launch_q4_a16_sliced_r32_t16_w4_s2},
    {32, launch_q4_a16_sliced_r32_t32_w2_s2}, {64, launch_q4_a16_sliced_r32_t64_w2_s1},
    {72, launch_q4_a16_mma_r64_t72},          {80, launch_q4_a16_mma_r64_t80},
    {96, launch_q4_a16_mma_r64_t96},          {112, launch_q4_a16_mma_r64_t112},
    {120, launch_q4_a16_mma_r64_t120},        {0, launch_q4_a16_mma_r64_t128},
};
inline constexpr LinearShapeBand<Q4Launch> q4_bands_n131072_k5120[] = {
    // Selected with complete-Op cold CUDA Graph measurements on RTX 5090.
    {8, launch_q4_a16_sliced_r32_t8_w4_s2},   {16, launch_q4_a16_sliced_r32_t16_w4_s1},
    {32, launch_q4_a16_sliced_r32_t32_w4_s1}, {64, launch_q4_a16_mma_r64_t64_k128_s2_a1},
    {80, launch_q4_a16_mma_r64_t80},          {96, launch_q4_a16_mma_r64_t96},
    {112, launch_q4_a16_mma_r64_t112},        {0, launch_q4_a16_mma_r64_t128},
};
inline constexpr LinearShapeBand<Q4Launch> q4_bands_n147456_k2560[] = {
    // Flash-Next optimized proposal head. Follows the measured 131072-row vocabulary selections,
    // with the generic sliced-K instance where those use a K-specific one; not yet timed on its
    // own shape.
    {8, launch_q4_a16_sliced_r32_t8_w4_s2},   {16, launch_q4_a16_sliced_r32_t16_w4_s2},
    {32, launch_q4_a16_sliced_r32_t32_w2_s2}, {64, launch_q4_a16_sliced_r32_t64_w2_s1},
    {72, launch_q4_a16_mma_r64_t72},          {80, launch_q4_a16_mma_r64_t80},
    {96, launch_q4_a16_mma_r64_t96},          {112, launch_q4_a16_mma_r64_t112},
    {120, launch_q4_a16_mma_r64_t120},        {0, launch_q4_a16_mma_r64_t128},
};
#if NINFER_TARGET_SPARK
using q4_248320_2560_Batch8 =
    Q4A16SlicedKMmaSchedule<16, 8, 8, 1, Cache::cg, Cache::ca, 2, 2560, 8>;
using q4_248320_2560_Batch16 =
    Q4A16SlicedKMmaSchedule<16, 16, 8, 1, Cache::cg, Cache::ca, 2, 2560, 16>;
inline constexpr LinearShapeBand<Q4Launch> q4_bands_n248320_k2560[] = {
    {8, launch_q4_a16_sliced_instance<q4_248320_2560_Batch8>},
    {16, launch_q4_a16_sliced_instance<q4_248320_2560_Batch16>},
    {32, launch_q4_a16_sliced_r32_t32_w4_s1},
    {64, launch_q4_a16_mma_r64_t64_k128_s2_a1},
    {0, launch_q4_a16_mma_r64_t128},
};
#else
inline constexpr LinearShapeBand<Q4Launch> q4_bands_n248320_k2560[] = {
    {8, launch_q4_a16_sliced_r32_t8_w4_s2},   {16, launch_q4_a16_sliced_r32_t16_w4_s2},
    {32, launch_q4_a16_sliced_r32_t32_w2_s2}, {64, launch_q4_a16_mma_r64_t64_k128_s2_a1},
    {0, launch_q4_a16_mma_r64_t128},
};
#endif
constexpr LinearShapeRow<Q4LaunchSelector> kShapeRows[] = {
    {1024, 5120, select_linear_band<Q4Launch, &q4_bands_n1024_k5120[0]>},
    {4096, 5120, select_linear_band<Q4Launch, &q4_bands_n4096_k5120[0]>},
    {10240, 5120, select_linear_band<Q4Launch, &q4_bands_n10240_k5120[0]>},
    {5120, 6144, select_linear_band<Q4Launch, &q4_bands_n5120_k6144[0]>},
    {6144, 5120, select_linear_band<Q4Launch, &q4_bands_n6144_k5120[0]>},
    {7168, 5120, select_linear_band<Q4Launch, &q4_bands_n7168_k5120[0]>},
    {34816, 5120, select_linear_band<Q4Launch, &q4_bands_n34816_k5120[0]>},
    {131072, 5120, select_linear_band<Q4Launch, &q4_bands_n131072_k5120[0]>},
    {17408, 5120, select_linear_band<Q4Launch, &q4_bands_n17408_k5120[0]>},
    {131072, 2048, select_linear_band<Q4Launch, &q4_bands_n131072_k2048[0]>},
    {248320, 2560, select_linear_band<Q4Launch, &q4_bands_n248320_k2560[0]>},
    {124160, 2560, select_linear_band<Q4Launch, &q4_bands_n124160_k2560[0]>},
    {147456, 2560, select_linear_band<Q4Launch, &q4_bands_n147456_k2560[0]>},
    {3456, 1152, select_q4_n3456_k1152},
    {4304, 1152, select_q4_n4304_k1152},
};
constexpr LinearShapeTable<Q4LaunchSelector> kShapes{kShapeRows};

std::span<const LinearShapeRow<Q4LaunchSelector>> q4_shape_rows() { return kShapes.rows(); }
} // namespace ninfer::ops::detail
