// q8 projection shape table: one row per geometry, threshold ladders and schedule aliases preserved
// verbatim.
#include "core/platform.h"
#include "ops/linear/common/shape_table.h"
#include "ops/linear/projection/q8/q8_dispatch.h"
#include "ops/linear/projection/q8/shapes.h"
#include "ops/linear/projection/q8/dgx_spark/launch.h"
#include "ops/linear/kernels/q8/q8_gemv_launch.cuh"
#include "ops/linear/kernels/q8/q8_grouped_sliced_k_launch.cuh"
#include "ops/linear/kernels/q8/q8_mma_launch.cuh"
#include "ops/linear/kernels/q8/q8_sliced_k_launch.cuh"
#include "ops/linear/kernels/q8/q8_a16_tma.cuh"
#include "ops/linear/kernels/q8/q8_instances.cuh"
#include "ops/linear/projection/q8/rtx5090/shapes/n12288_k2560.cuh"
#include <type_traits>
#include "ops/linear/kernels/q8/q8_simt_launch.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/linear/kernels/q8/q8_launch.h"
#include "ops/linear/kernels/q8/q8_instance_launch.cuh"
#include <stdexcept>

namespace ninfer::ops::detail {
// The DFlash2 draft's context key/value slices and its selector hidden projection.
inline constexpr LinearShapeBand<Q8Launch> q8_bands_n256_k2048[] = {
    {16, launch_q8_a16_simt_r8_t4},
    {0, launch_q8_a16_mma_r64_t128},
};
inline constexpr LinearShapeBand<Q8Launch> q8_bands_n1024_k2048[] = {
    {80, launch_q8_a16_sliced_r16_t16_w8_s2},
    {96, launch_q8_a16_sliced_r16_t16_w4_s2},
    {128, launch_q8_a16_sliced_r16_t32_w4_s2},
    {0, launch_q8_a16_mma_r32_t128},
};
inline constexpr LinearShapeBand<Q8Launch> q8_bands_n1024_k5120[] = {
    {80, launch_q8_a16_sliced_r16_t16_w8_s2},
    {96, launch_q8_a16_sliced_r16_t16_w4_s2},
    {128, launch_q8_a16_sliced_r16_t32_w4_s2},
    {0, launch_q8_a16_mma_r32_t128},
};
using q8_2048_4096_Geometry = Q8N2048K4096;
using q8_2048_4096_Access   = Q8ScaleAccess;
using q8_2048_4096_Stage    = Q8ActivationStage;
using q8_2048_4096_C4 = Q8A16SlicedKMmaSchedule<8, 16, 1, 1, q8_2048_4096_Access::Direct, Cache::cg,
                                                Cache::cg, q8_2048_4096_Stage::RuntimeActive>;
using q8_2048_4096_C8 = Q8A16SlicedKMmaSchedule<8, 16, 1, 1, q8_2048_4096_Access::Shared, Cache::ca,
                                                Cache::cg, q8_2048_4096_Stage::RuntimeActive>;
using q8_2048_4096_C40 =
    Q8A16SlicedKMmaSchedule<40, 8, 1, 2, q8_2048_4096_Access::Shared, Cache::cg, Cache::cg,
                            q8_2048_4096_Stage::ActiveOnly>;
using q8_2048_4096_C48 =
    Q8A16SlicedKMmaSchedule<48, 8, 1, 2, q8_2048_4096_Access::Shared, Cache::ca, Cache::cg,
                            q8_2048_4096_Stage::RuntimeActive>;
using q8_2048_4096_C56 =
    Q8A16SlicedKMmaSchedule<56, 8, 1, 2, q8_2048_4096_Access::Shared, Cache::ca, Cache::cg,
                            q8_2048_4096_Stage::ActiveOnly>;
using q8_2048_4096_C64 =
    Q8A16SlicedKMmaSchedule<64, 8, 1, 2, q8_2048_4096_Access::Shared, Cache::ca, Cache::cg,
                            q8_2048_4096_Stage::RuntimeActive>;

Q8Launch select_q8_n2048_k4096(std::int32_t tokens) {
    if (tokens <= 8) return launch_q8_a16_sliced<q8_2048_4096_Geometry, 8, q8_2048_4096_C8>;
    if (tokens <= 32) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens <= 40) return launch_q8_a16_sliced<q8_2048_4096_Geometry, 40, q8_2048_4096_C40>;
    if (tokens <= 48) return launch_q8_a16_sliced<q8_2048_4096_Geometry, 48, q8_2048_4096_C48>;
    if (tokens <= 56) return launch_q8_a16_sliced<q8_2048_4096_Geometry, 56, q8_2048_4096_C56>;
    if (tokens <= 64) return launch_q8_a16_sliced<q8_2048_4096_Geometry, 64, q8_2048_4096_C64>;
    if (tokens <= 128) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens < 896) return launch_q8_a16_mma_r32_t128;
    return launch_q8_a16_mma_r64_t128;
}

Q8Launch select_q8_n2048_k4608(std::int32_t tokens) {
    if (tokens > 32768) throw std::invalid_argument("q8 linear: column extent exceeds 32768");
    if (tokens <= 14 || (tokens <= 32 && tokens % 4 == 0)) return launch_q8_a16_simt_r8_t4;
    if (tokens <= 871) return launch_q8_a16_mma_r32_t128;
    return launch_q8_a16_mma_r64_t128;
}

// The DFlash2 draft's feature projection: five target taps of 2048 rows into the draft hidden.
inline constexpr LinearShapeBand<Q8Launch> q8_bands_n2048_k10240[] = {
    {13, launch_q8_a16_simt_r8_t4},
    {128, launch_q8_a16_mma_r32_t128},
    {0, launch_q8_a16_mma_r64_t128},
};
using q8_2048_16384_Geometry = Q8N2048K16384;
using q8_2048_16384_Access   = Q8ScaleAccess;
using q8_2048_16384_Stage    = Q8ActivationStage;
using q8_2048_16384_C8       = Q8A16SlicedKMmaSchedule<8, 16, 2, 1, q8_2048_16384_Access::Shared>;
using q8_2048_16384_Wide32   = Q8A16SlicedKMmaSchedule<32, 4, 2, 1, q8_2048_16384_Access::Shared>;
using q8_2048_16384_Medium16 = Q8A16SlicedKMmaSchedule<16, 8, 2, 1, q8_2048_16384_Access::Shared>;
using q8_2048_16384_C16 =
    Q8A16SlicedKMmaSchedule<16, 16, 1, 1, q8_2048_16384_Access::Shared, Cache::cg, Cache::cg,
                            q8_2048_16384_Stage::ActiveOnly>;
using q8_2048_16384_C24 =
    Q8A16SlicedKMmaSchedule<24, 16, 1, 1, q8_2048_16384_Access::Shared, Cache::cg, Cache::cg,
                            q8_2048_16384_Stage::ActiveOnly>;
using q8_2048_16384_C32 =
    Q8A16SlicedKMmaSchedule<32, 16, 1, 1, q8_2048_16384_Access::Shared, Cache::cg, Cache::cg,
                            q8_2048_16384_Stage::ActiveOnly>;
using q8_2048_16384_C40 =
    Q8A16SlicedKMmaSchedule<40, 16, 1, 1, q8_2048_16384_Access::Shared, Cache::cg, Cache::cg,
                            q8_2048_16384_Stage::RuntimeActive>;
using q8_2048_16384_C48 =
    Q8A16SlicedKMmaSchedule<48, 8, 1, 2, q8_2048_16384_Access::Shared, Cache::cg, Cache::cg,
                            q8_2048_16384_Stage::ActiveOnly>;

void q8_2048_16384_launch_grouped(const Tensor& x, const Weight& weight, Tensor& out,
                                  cudaStream_t stream) {
    using Schedule =
        Q8A16GroupedSlicedKMmaSchedule<128, 2, 4, 2, 1, 0, Cache::cg, Cache::cg, true, false>;
    launch_q8_a16_grouped_sliced_k_mma<Schedule>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data),
                         q8_2048_16384_Geometry::kOutputRows},
        LinearIdentityEpilogue{}, stream);
}

inline constexpr LinearShapeBand<Q8Launch> q8_bands_n2048_k16384[] = {
    // Broad throughput regions; each selected MMA handles its own complete and partial tiles.
    {8, launch_q8_a16_sliced<q8_2048_16384_Geometry, 8, q8_2048_16384_C8>},
    {16, launch_q8_a16_sliced<q8_2048_16384_Geometry, 16, q8_2048_16384_C16>},
    {24, launch_q8_a16_sliced<q8_2048_16384_Geometry, 24, q8_2048_16384_C24>},
    {32, launch_q8_a16_sliced<q8_2048_16384_Geometry, 32, q8_2048_16384_C32>},
    {40, launch_q8_a16_sliced<q8_2048_16384_Geometry, 40, q8_2048_16384_C40>},
    {48, launch_q8_a16_sliced<q8_2048_16384_Geometry, 48, q8_2048_16384_C48>},
    {64, launch_q8_a16_sliced<q8_2048_16384_Geometry, 32, q8_2048_16384_Wide32>},
    {80, launch_q8_a16_sliced<q8_2048_16384_Geometry, 16, q8_2048_16384_Medium16>},
    {128, q8_2048_16384_launch_grouped},
    {384, launch_q8_a16_mma_r32_t64},
    {480, launch_q8_a16_mma_r32_t96},
    {640, launch_q8_a16_mma_r32_t128},
    {704, launch_q8_a16_mma_r48_t64},
    {960, launch_q8_a16_mma_r64_t96},
    {1344, launch_q8_a16_mma_r128_t64},
    {1680, launch_q8_a16_mma_r128_t80},
    {2016, launch_q8_a16_mma_r64_t96},
    {2112, launch_q8_a16_mma_r96_t96},
    {0, launch_q8_a16_mma_r64_t128},
};
// The DFlash2 draft's fused query/key/value parent: 2048 query rows, 256 key and 256 value rows.
inline constexpr LinearShapeBand<Q8Launch> q8_bands_n2560_k2048[] = {
    {13, launch_q8_a16_simt_r8_t4},
    {128, launch_q8_a16_mma_r32_t128},
    {0, launch_q8_a16_mma_r64_t128},
};
#if NINFER_TARGET_SPARK
using q8_2560_3072_Gemv   = Q8A16GemvSchedule<4, 2, 2, 3072, 4>;
using q8_2560_3072_Small8 = Q8A16SlicedKMmaSchedule<8, 8, 2, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                    Cache::cg, Q8ActivationStage::PaddedZero, 3072>;
using q8_2560_3072_Small16 =
    Q8A16SlicedKMmaSchedule<16, 8, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::PaddedZero, 3072>;
using q8_2560_3072_Small24 =
    Q8A16SlicedKMmaSchedule<24, 8, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::PaddedZero, 3072>;
using q8_2560_3072_Group16 =
    Q8A16GroupedSlicedKMmaSchedule<16, 2, 2, 2, 1, 3072, Cache::cg, Cache::ca, true>;
using q8_2560_3072_Hot32        = Q8A16TmaMmaSchedule<64, 32, 32, 16, 3, 8, 3072>;
using q8_2560_3072_Transition40 = Q8A16TmaMmaSchedule<64, 40, 32, 8, 2, 8, 3072>;
using q8_2560_3072_Hot64        = Q8A16TmaMmaSchedule<64, 64, 64, 16, 3, 8, 3072>;
using q8_2560_3072_Hot96        = Q8A16TmaMmaSchedule<64, 96, 64, 16, 2, 8, 3072>;
using q8_2560_3072_Bulk128      = Q8A16TmaMmaSchedule<64, 128, 64, 16, 2, 8, 3072>;

template <class Schedule>
void q8_2560_3072_gemv(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_gemv<Schedule>(q8_linear_operands(x, weight),
                                 LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
                                 LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_2560_3072_sliced(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_sliced_k_mma<Schedule>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_2560_3072_tma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_tma_mma<Schedule>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_2560_3072_grouped(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_grouped_sliced_k_mma<Schedule>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

Q8Launch select_q8_n2560_k3072(std::int32_t tokens) {
    if (tokens <= 8) return q8_2560_3072_sliced<q8_2560_3072_Small8>;
    if (tokens <= 16) return q8_2560_3072_sliced<q8_2560_3072_Small16>;
    if (tokens <= 24) return q8_2560_3072_sliced<q8_2560_3072_Small24>;
    if (tokens <= 32) return q8_2560_3072_grouped<q8_2560_3072_Group16>;
    if (tokens <= 40) return q8_2560_3072_tma<q8_2560_3072_Transition40>;
    if (tokens <= 64) return q8_2560_3072_tma<q8_2560_3072_Hot32>;
    if (tokens <= 96) return q8_2560_3072_tma<q8_2560_3072_Hot64>;
    if (tokens <= 128) return q8_2560_3072_tma<q8_2560_3072_Bulk128>;
    if (tokens <= 192) return q8_2560_3072_tma<q8_2560_3072_Hot96>;
    if (tokens > 512 && tokens <= 576) return q8_2560_3072_tma<q8_2560_3072_Hot96>;
    if (tokens == 512 || (tokens >= 2048 && tokens % 128 == 0))
        return launch_q8_n2560_k3072_bulk_full;
    return q8_2560_3072_tma<q8_2560_3072_Bulk128>;
}
#endif
Q8Launch select_q8_n2560_k4096(std::int32_t tokens) {
    if (tokens > 32768) throw std::invalid_argument("q8 linear: column extent exceeds 32768");
    if (tokens <= 14 || (tokens <= 32 && tokens % 4 == 0)) return launch_q8_a16_simt_r8_t4;
    if (tokens <= 871) return launch_q8_a16_mma_r32_t128;
    return launch_q8_a16_mma_r64_t128;
}

Q8Launch select_q8_n2560_k4608(std::int32_t tokens) {
    if (tokens > 32768) throw std::invalid_argument("q8 linear: column extent exceeds 32768");
    if (tokens <= 14 || (tokens <= 32 && tokens % 4 == 0)) return launch_q8_a16_simt_r8_t4;
    if (tokens <= 871) return launch_q8_a16_mma_r32_t128;
    return launch_q8_a16_mma_r64_t128;
}
#if NINFER_TARGET_SPARK
using q8_2560_6144_Decode = Q8A16GemvSchedule<4, 1, 2, 6144, 4>;
using q8_2560_6144_Small16 =
    Q8A16SlicedKMmaSchedule<16, 8, 1, 2, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::RuntimeActive, 6144>;

// Give this shape its own CUDA entry.
struct q8_2560_6144_Small32
    : Q8A16SlicedKMmaSchedule<32, 8, 1, 2, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                              Q8ActivationStage::RuntimeActive, 6144> {};

struct q8_2560_6144_Hot64 : Q8A16TmaMmaSchedule<32, 64, 16, 16, 1, 0, 6144, 128> {};

struct q8_2560_6144_Hot128 : Q8A16TmaMmaSchedule<64, 128, 32, 32, 1, 0, 6144, 128> {};

using q8_2560_6144_Bulk  = Q8A16TmaMmaSchedule<64, 128, 64, 16, 2, 8, 6144>;
using q8_2560_6144_Large = Q8A16TmaMmaSchedule<64, 128, 64, 16, 2, 0, 6144>;

void q8_2560_6144_decode(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    launch_q8_a16_gemv<q8_2560_6144_Decode>(
        q8_linear_operands(x, w), LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), y.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_2560_6144_sliced(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    launch_q8_a16_sliced_k_mma<Schedule>(
        q8_linear_operands(x, w), LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), y.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_2560_6144_tma(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    launch_q8_a16_tma_mma<Schedule>(q8_linear_operands(x, w),
                                    LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), y.ne[0]},
                                    LinearIdentityEpilogue{}, stream);
}

Q8Launch select_q8_n2560_k6144(std::int32_t tokens) {
    if (tokens <= 8) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens <= 16) return q8_2560_6144_sliced<q8_2560_6144_Small16>;
    if (tokens <= 32) return q8_2560_6144_sliced<q8_2560_6144_Small32>;
    if (tokens <= 64) return q8_2560_6144_tma<q8_2560_6144_Hot64>;
    if (tokens <= 128) return q8_2560_6144_tma<q8_2560_6144_Hot128>;
    if (tokens == 512) return launch_q8_n2560_k6144_prefill512;
    if (tokens <= 2048) return q8_2560_6144_tma<q8_2560_6144_Bulk>;
    return q8_2560_6144_tma<q8_2560_6144_Large>;
}
#else
using q8_2560_6144_Grouped =
    Q8A16GroupedSlicedKMmaSchedule<32, 4, 2, 1, 1, 6144, Cache::cg, Cache::ca, true>;
using q8_2560_6144_Mma = Q8A16MmaSchedule<32, 32, 128, 16, 16, 2, 3>;

void q8_2560_6144_grouped(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_grouped_sliced_k_mma<q8_2560_6144_Grouped>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

void q8_2560_6144_mma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_mma<q8_2560_6144_Mma>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

Q8Launch select_q8_n2560_k6144(std::int32_t tokens) {
    if (tokens <= 32) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens <= 50) return launch_q8_a16_sliced_r16_t32_w4_s2;
    if (tokens <= 64) return q8_2560_6144_grouped;
    if (tokens <= 128) return q8_2560_6144_mma;
    return launch_q8_a16_mma_r64_t128;
}
#endif
Q8Launch select_q8_n2560_k7680(std::int32_t tokens) {
    if (tokens > 32768) throw std::invalid_argument("q8 linear: column extent exceeds 32768");
    if (tokens <= 14 || (tokens <= 32 && tokens % 4 == 0)) return launch_q8_a16_simt_r8_t4;
    if (tokens <= 871) return launch_q8_a16_mma_r32_t128;
    return launch_q8_a16_mma_r64_t128;
}
#if NINFER_TARGET_SPARK
template <class Base>
struct q8_4096_4096_Q8N4096K4096Schedule : Base {};

using q8_4096_4096_Gemv   = Q8A16GemvSchedule<4, 2, 2, 4096, 4>;
using q8_4096_4096_Small8 = Q8A16SlicedKMmaSchedule<8, 8, 2, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                    Cache::cg, Q8ActivationStage::PaddedZero, 4096>;
using q8_4096_4096_Small24 =
    Q8A16SlicedKMmaSchedule<24, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::PaddedZero, 4096>;
using q8_4096_4096_Group32 =
    Q8A16GroupedSlicedKMmaSchedule<32, 2, 2, 1, 1, 4096, Cache::cg, Cache::ca, true>;
using q8_4096_4096_Small40 =
    Q8A16SlicedKMmaSchedule<40, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::PaddedZero, 4096>;
using q8_4096_4096_Hot32   = Q8A16TmaMmaSchedule<64, 32, 32, 16, 3, 8, 4096>;
using q8_4096_4096_Hot64   = Q8A16TmaMmaSchedule<64, 64, 64, 16, 3, 8, 4096>;
using q8_4096_4096_Hot96   = Q8A16TmaMmaSchedule<64, 96, 64, 16, 2, 8, 4096>;
using q8_4096_4096_Bulk128 = Q8A16TmaMmaSchedule<64, 128, 64, 16, 2, 8, 4096>;

template <class Schedule>
void q8_4096_4096_gemv(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_gemv<q8_4096_4096_Q8N4096K4096Schedule<Schedule>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_4096_4096_sliced(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_sliced_k_mma<q8_4096_4096_Q8N4096K4096Schedule<Schedule>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_4096_4096_grouped(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_grouped_sliced_k_mma<Schedule>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_4096_4096_tma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_tma_mma<q8_4096_4096_Q8N4096K4096Schedule<Schedule>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

Q8Launch select_q8_n4096_k4096(std::int32_t tokens) {
    if (tokens <= 8) return q8_4096_4096_sliced<q8_4096_4096_Small8>;
    if (tokens <= 24) return q8_4096_4096_sliced<q8_4096_4096_Small24>;
    if (tokens <= 40) return q8_4096_4096_sliced<q8_4096_4096_Small40>;
    if (tokens <= 64) return q8_4096_4096_grouped<q8_4096_4096_Group32>;
    if (tokens <= 96) return q8_4096_4096_tma<q8_4096_4096_Hot96>;
    if (tokens <= 128) return q8_4096_4096_tma<q8_4096_4096_Hot32>;
    if (tokens <= 192) return q8_4096_4096_tma<q8_4096_4096_Hot64>;
    if (tokens <= 256) return q8_4096_4096_tma<q8_4096_4096_Hot96>;
    if (tokens >= 2048 && tokens % 128 == 0) return launch_q8_n4096_k4096_bulk_full;
    return q8_4096_4096_tma<q8_4096_4096_Bulk128>;
}
#endif
Q8Launch select_q8_n4608_k4608(std::int32_t tokens) {
    if (tokens > 32768) throw std::invalid_argument("q8 linear: column extent exceeds 32768");
    if (tokens <= 8 || (tokens <= 12 && tokens % 4 == 0)) return launch_q8_a16_simt_r8_t4;
    if (tokens <= 256) return launch_q8_a16_mma_r32_t128;
    return launch_q8_a16_mma_r64_t128;
}

// the MTP block's attention output projection at width 2: the 5120x6144 Columns shard, which halves
// K rather than the rows.
//
// The ladder is N5120K6144's, and that is a derivation rather than a copy: every band in it is
// chosen from (n / kBlockRows) * ceil(T / BlockTokens) against the tuned wave, and that expression
// mentions neither K nor the row count, only the fixed 16-row CTA tile this schedule family uses
// (kBlockRows = 16). This shape has 320 row tiles, so T=1 already presents 320 CTAs
// -- 1.9 waves -- and no band needs a different CTA shape to fill the machine; K only sets
// how many 6-wide K iterations each CTA runs (6 here). The MTP block's hot
// band is T<=4 (draft_tokens 3 gives a four-token verify block), which the first band covers.
using q8_5120_3072_Geometry = Q8N5120K3072;
using q8_5120_3072_Access   = Q8ScaleAccess;
using q8_5120_3072_Stage    = Q8ActivationStage;
using q8_5120_3072_C4 = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, q8_5120_3072_Access::Direct, Cache::ca,
                                                Cache::cg, q8_5120_3072_Stage::RuntimeActive>;
using q8_5120_3072_C8 = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, q8_5120_3072_Access::Shared, Cache::ca,
                                                Cache::cg, q8_5120_3072_Stage::RuntimeActive>;
using q8_5120_3072_C16 =
    Q8A16SlicedKMmaSchedule<16, 8, 1, 2, q8_5120_3072_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_3072_Stage::PaddedZero>;
using q8_5120_3072_C24 =
    Q8A16SlicedKMmaSchedule<24, 8, 1, 2, q8_5120_3072_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_3072_Stage::PaddedZero>;
using q8_5120_3072_C32 =
    Q8A16SlicedKMmaSchedule<32, 8, 1, 2, q8_5120_3072_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_3072_Stage::RuntimeActive>;
using q8_5120_3072_C40 =
    Q8A16SlicedKMmaSchedule<40, 4, 1, 2, q8_5120_3072_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_3072_Stage::PaddedZero>;
using q8_5120_3072_C48 =
    Q8A16SlicedKMmaSchedule<48, 4, 1, 2, q8_5120_3072_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_3072_Stage::PaddedZero>;
using q8_5120_3072_C56 =
    Q8A16SlicedKMmaSchedule<56, 4, 1, 2, q8_5120_3072_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_3072_Stage::PaddedZero>;
using q8_5120_3072_C64 =
    Q8A16SlicedKMmaSchedule<64, 4, 1, 2, q8_5120_3072_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_3072_Stage::PaddedZero>;
inline constexpr LinearShapeBand<Q8Launch> q8_bands_n5120_k3072[] = {
    {8, launch_q8_a16_sliced<q8_5120_3072_Geometry, 8, q8_5120_3072_C8>},
    {16, launch_q8_a16_sliced<q8_5120_3072_Geometry, 16, q8_5120_3072_C16>},
    {24, launch_q8_a16_sliced<q8_5120_3072_Geometry, 24, q8_5120_3072_C24>},
    {32, launch_q8_a16_sliced<q8_5120_3072_Geometry, 32, q8_5120_3072_C32>},
    {40, launch_q8_a16_sliced<q8_5120_3072_Geometry, 40, q8_5120_3072_C40>},
    {48, launch_q8_a16_sliced<q8_5120_3072_Geometry, 48, q8_5120_3072_C48>},
    {56, launch_q8_a16_sliced<q8_5120_3072_Geometry, 56, q8_5120_3072_C56>},
    {64, launch_q8_a16_sliced<q8_5120_3072_Geometry, 64, q8_5120_3072_C64>},
    {128, launch_q8_a16_mma_r32_t128},
    {0, launch_q8_a16_mma_r64_t128},
};

Q8Launch select_q8_n5120_k4608(std::int32_t tokens) {
    if (tokens > 32768) throw std::invalid_argument("q8 linear: column extent exceeds 32768");
    return launch_q8_a16_mma_r64_t128;
}

using q8_5120_6144_Geometry = Q8N5120K6144;
using q8_5120_6144_Access   = Q8ScaleAccess;
using q8_5120_6144_Stage    = Q8ActivationStage;
using q8_5120_6144_C4 = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, q8_5120_6144_Access::Direct, Cache::ca,
                                                Cache::cg, q8_5120_6144_Stage::RuntimeActive>;
using q8_5120_6144_C8 = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, q8_5120_6144_Access::Shared, Cache::ca,
                                                Cache::cg, q8_5120_6144_Stage::RuntimeActive>;
using q8_5120_6144_C16 =
    Q8A16SlicedKMmaSchedule<16, 8, 1, 2, q8_5120_6144_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_6144_Stage::PaddedZero>;
using q8_5120_6144_C24 =
    Q8A16SlicedKMmaSchedule<24, 8, 1, 2, q8_5120_6144_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_6144_Stage::PaddedZero>;
using q8_5120_6144_C32 =
    Q8A16SlicedKMmaSchedule<32, 8, 1, 2, q8_5120_6144_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_6144_Stage::RuntimeActive>;
using q8_5120_6144_C40 =
    Q8A16SlicedKMmaSchedule<40, 4, 1, 2, q8_5120_6144_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_6144_Stage::PaddedZero>;
using q8_5120_6144_C48 =
    Q8A16SlicedKMmaSchedule<48, 4, 1, 2, q8_5120_6144_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_6144_Stage::PaddedZero>;
using q8_5120_6144_C56 =
    Q8A16SlicedKMmaSchedule<56, 4, 1, 2, q8_5120_6144_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_6144_Stage::PaddedZero>;
using q8_5120_6144_C64 =
    Q8A16SlicedKMmaSchedule<64, 4, 1, 2, q8_5120_6144_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_6144_Stage::PaddedZero>;
inline constexpr LinearShapeBand<Q8Launch> q8_bands_n5120_k6144[] = {
    {8, launch_q8_a16_sliced<q8_5120_6144_Geometry, 8, q8_5120_6144_C8>},
    {16, launch_q8_a16_sliced<q8_5120_6144_Geometry, 16, q8_5120_6144_C16>},
    {24, launch_q8_a16_sliced<q8_5120_6144_Geometry, 24, q8_5120_6144_C24>},
    {32, launch_q8_a16_sliced<q8_5120_6144_Geometry, 32, q8_5120_6144_C32>},
    {40, launch_q8_a16_sliced<q8_5120_6144_Geometry, 40, q8_5120_6144_C40>},
    {48, launch_q8_a16_sliced<q8_5120_6144_Geometry, 48, q8_5120_6144_C48>},
    {56, launch_q8_a16_sliced<q8_5120_6144_Geometry, 56, q8_5120_6144_C56>},
    {64, launch_q8_a16_sliced<q8_5120_6144_Geometry, 64, q8_5120_6144_C64>},
    {128, launch_q8_a16_mma_r32_t128},
    {0, launch_q8_a16_mma_r64_t128},
};
// the MTP block's mlp down projection at width 2: the 5120x17408 Columns shard, which halves K.
//
// The ladder is N5120K6144's, and that is a derivation rather than a copy: every band in it is
// chosen from (n / kBlockRows) * ceil(T / BlockTokens) against the tuned wave, and that expression
// mentions neither K nor the row count, only the fixed 16-row CTA tile this schedule family uses
// (kBlockRows = 16). This shape has 320 row tiles, so T=1 already presents 320 CTAs
// -- 1.9 waves -- and no band needs a different CTA shape to fill the machine; K only sets
// how many 17-wide K iterations each CTA runs (17 here). The MTP block's hot
// band is T<=4 (draft_tokens 3 gives a four-token verify block), which the first band covers.
using q8_5120_8704_Geometry = Q8N5120K8704;
using q8_5120_8704_Access   = Q8ScaleAccess;
using q8_5120_8704_Stage    = Q8ActivationStage;
using q8_5120_8704_C4 = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, q8_5120_8704_Access::Direct, Cache::ca,
                                                Cache::cg, q8_5120_8704_Stage::RuntimeActive>;
using q8_5120_8704_C8 = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, q8_5120_8704_Access::Shared, Cache::ca,
                                                Cache::cg, q8_5120_8704_Stage::RuntimeActive>;
using q8_5120_8704_C16 =
    Q8A16SlicedKMmaSchedule<16, 8, 1, 2, q8_5120_8704_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_8704_Stage::PaddedZero>;
using q8_5120_8704_C24 =
    Q8A16SlicedKMmaSchedule<24, 8, 1, 2, q8_5120_8704_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_8704_Stage::PaddedZero>;
using q8_5120_8704_C32 =
    Q8A16SlicedKMmaSchedule<32, 8, 1, 2, q8_5120_8704_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_8704_Stage::RuntimeActive>;
using q8_5120_8704_C40 =
    Q8A16SlicedKMmaSchedule<40, 4, 1, 2, q8_5120_8704_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_8704_Stage::PaddedZero>;
using q8_5120_8704_C48 =
    Q8A16SlicedKMmaSchedule<48, 4, 1, 2, q8_5120_8704_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_8704_Stage::PaddedZero>;
using q8_5120_8704_C56 =
    Q8A16SlicedKMmaSchedule<56, 4, 1, 2, q8_5120_8704_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_8704_Stage::PaddedZero>;
using q8_5120_8704_C64 =
    Q8A16SlicedKMmaSchedule<64, 4, 1, 2, q8_5120_8704_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_8704_Stage::PaddedZero>;
inline constexpr LinearShapeBand<Q8Launch> q8_bands_n5120_k8704[] = {
    {8, launch_q8_a16_sliced<q8_5120_8704_Geometry, 8, q8_5120_8704_C8>},
    {16, launch_q8_a16_sliced<q8_5120_8704_Geometry, 16, q8_5120_8704_C16>},
    {24, launch_q8_a16_sliced<q8_5120_8704_Geometry, 24, q8_5120_8704_C24>},
    {32, launch_q8_a16_sliced<q8_5120_8704_Geometry, 32, q8_5120_8704_C32>},
    {40, launch_q8_a16_sliced<q8_5120_8704_Geometry, 40, q8_5120_8704_C40>},
    {48, launch_q8_a16_sliced<q8_5120_8704_Geometry, 48, q8_5120_8704_C48>},
    {56, launch_q8_a16_sliced<q8_5120_8704_Geometry, 56, q8_5120_8704_C56>},
    {64, launch_q8_a16_sliced<q8_5120_8704_Geometry, 64, q8_5120_8704_C64>},
    {128, launch_q8_a16_mma_r32_t128},
    {0, launch_q8_a16_mma_r64_t128},
};
using q8_5120_10240_Geometry = Q8N5120K10240;
using q8_5120_10240_Access   = Q8ScaleAccess;
using q8_5120_10240_Stage    = Q8ActivationStage;
using q8_5120_10240_C4 =
    Q8A16SlicedKMmaSchedule<8, 8, 1, 2, q8_5120_10240_Access::Direct, Cache::ca, Cache::cg,
                            q8_5120_10240_Stage::RuntimeActive>;
using q8_5120_10240_C8 =
    Q8A16SlicedKMmaSchedule<8, 8, 1, 2, q8_5120_10240_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_10240_Stage::RuntimeActive>;
using q8_5120_10240_C16 =
    Q8A16SlicedKMmaSchedule<16, 8, 1, 2, q8_5120_10240_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_10240_Stage::RuntimeActive>;
using q8_5120_10240_C24 =
    Q8A16SlicedKMmaSchedule<24, 8, 1, 2, q8_5120_10240_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_10240_Stage::RuntimeActive>;
using q8_5120_10240_C32 =
    Q8A16SlicedKMmaSchedule<32, 4, 1, 2, q8_5120_10240_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_10240_Stage::RuntimeActive>;
using q8_5120_10240_C40 =
    Q8A16SlicedKMmaSchedule<40, 4, 1, 2, q8_5120_10240_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_10240_Stage::RuntimeActive>;
using q8_5120_10240_C48 =
    Q8A16SlicedKMmaSchedule<48, 4, 1, 2, q8_5120_10240_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_10240_Stage::RuntimeActive>;
inline constexpr LinearShapeBand<Q8Launch> q8_bands_n5120_k10240[] = {
    {8, launch_q8_a16_sliced<q8_5120_10240_Geometry, 8, q8_5120_10240_C8>},
    {16, launch_q8_a16_sliced<q8_5120_10240_Geometry, 16, q8_5120_10240_C16>},
    {24, launch_q8_a16_sliced<q8_5120_10240_Geometry, 24, q8_5120_10240_C24>},
    {32, launch_q8_a16_sliced<q8_5120_10240_Geometry, 32, q8_5120_10240_C32>},
    {40, launch_q8_a16_sliced<q8_5120_10240_Geometry, 40, q8_5120_10240_C40>},
    {48, launch_q8_a16_sliced<q8_5120_10240_Geometry, 48, q8_5120_10240_C48>},
    {0, launch_q8_a16_mma_r64_t128},
};
using q8_5120_17408_Geometry = Q8N5120K17408;
using q8_5120_17408_Access   = Q8ScaleAccess;
using q8_5120_17408_Stage    = Q8ActivationStage;
using q8_5120_17408_C4 =
    Q8A16SlicedKMmaSchedule<8, 8, 1, 2, q8_5120_17408_Access::Direct, Cache::ca, Cache::cg,
                            q8_5120_17408_Stage::RuntimeActive>;
using q8_5120_17408_C8 =
    Q8A16SlicedKMmaSchedule<8, 8, 1, 2, q8_5120_17408_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_17408_Stage::RuntimeActive>;
using q8_5120_17408_C16 =
    Q8A16SlicedKMmaSchedule<16, 8, 1, 2, q8_5120_17408_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_17408_Stage::ActiveOnly>;
using q8_5120_17408_C24 =
    Q8A16SlicedKMmaSchedule<24, 8, 1, 2, q8_5120_17408_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_17408_Stage::RuntimeActive>;
using q8_5120_17408_C32 =
    Q8A16SlicedKMmaSchedule<32, 8, 1, 2, q8_5120_17408_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_17408_Stage::RuntimeActive>;
using q8_5120_17408_C40 =
    Q8A16SlicedKMmaSchedule<40, 4, 1, 3, q8_5120_17408_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_17408_Stage::RuntimeActive>;
using q8_5120_17408_C48 =
    Q8A16SlicedKMmaSchedule<48, 4, 1, 3, q8_5120_17408_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_17408_Stage::ActiveOnly>;
using q8_5120_17408_C56 =
    Q8A16SlicedKMmaSchedule<56, 4, 1, 3, q8_5120_17408_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_17408_Stage::ActiveOnly>;
using q8_5120_17408_C64 =
    Q8A16SlicedKMmaSchedule<64, 4, 1, 3, q8_5120_17408_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_17408_Stage::ActiveOnly>;
inline constexpr LinearShapeBand<Q8Launch> q8_bands_n5120_k17408[] = {
    {8, launch_q8_a16_sliced<q8_5120_17408_Geometry, 8, q8_5120_17408_C8>},
    {16, launch_q8_a16_sliced<q8_5120_17408_Geometry, 16, q8_5120_17408_C16>},
    {24, launch_q8_a16_sliced<q8_5120_17408_Geometry, 24, q8_5120_17408_C24>},
    {32, launch_q8_a16_sliced<q8_5120_17408_Geometry, 32, q8_5120_17408_C32>},
    {40, launch_q8_a16_sliced<q8_5120_17408_Geometry, 40, q8_5120_17408_C40>},
    {48, launch_q8_a16_sliced<q8_5120_17408_Geometry, 48, q8_5120_17408_C48>},
    {56, launch_q8_a16_sliced<q8_5120_17408_Geometry, 56, q8_5120_17408_C56>},
    {64, launch_q8_a16_sliced<q8_5120_17408_Geometry, 64, q8_5120_17408_C64>},
    {128, launch_q8_a16_mma_r32_t128},
    {0, launch_q8_a16_mma_r64_t128},
};
using q8_5120_25600_Geometry = Q8N5120K25600;
using q8_5120_25600_Access   = Q8ScaleAccess;
using q8_5120_25600_Stage    = Q8ActivationStage;
using q8_5120_25600_C8 =
    Q8A16SlicedKMmaSchedule<8, 8, 1, 2, q8_5120_25600_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_25600_Stage::ActiveOnly>;
using q8_5120_25600_C16 =
    Q8A16SlicedKMmaSchedule<16, 8, 1, 2, q8_5120_25600_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_25600_Stage::ActiveOnly>;
using q8_5120_25600_C24 =
    Q8A16SlicedKMmaSchedule<24, 8, 1, 2, q8_5120_25600_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_25600_Stage::ActiveOnly>;
using q8_5120_25600_C32 =
    Q8A16SlicedKMmaSchedule<32, 8, 1, 2, q8_5120_25600_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_25600_Stage::ActiveOnly>;
using q8_5120_25600_C40 =
    Q8A16SlicedKMmaSchedule<40, 4, 1, 2, q8_5120_25600_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_25600_Stage::ActiveOnly>;
using q8_5120_25600_C48 =
    Q8A16SlicedKMmaSchedule<48, 4, 1, 2, q8_5120_25600_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_25600_Stage::ActiveOnly>;
using q8_5120_25600_C56 =
    Q8A16SlicedKMmaSchedule<56, 4, 1, 2, q8_5120_25600_Access::Shared, Cache::ca, Cache::cg,
                            q8_5120_25600_Stage::ActiveOnly>;

template <int Rows>
void q8_5120_25600_launch_tiled(const Tensor& x, const Weight& weight, Tensor& out,
                                cudaStream_t stream) {
    // Retain the predicated variant on complete tiles: the Full variant regresses T=64.
    using Schedule = Q8A16MmaSchedule<Rows, 64, 128, 16, 16, 1, 1, Q8MmaFragmentPipeline::PingPong,
                                      Cache::cg, Cache::cg, Cache::ca, true>;
    const LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), weight.n};
    launch_q8_a16_mma<Schedule>(q8_linear_operands(x, weight), output, LinearIdentityEpilogue{},
                                stream);
    CUDA_CHECK(cudaGetLastError());
}

inline constexpr LinearShapeBand<Q8Launch> q8_bands_n5120_k25600[] = {
    {8, launch_q8_a16_sliced<q8_5120_25600_Geometry, 8, q8_5120_25600_C8>},
    {16, launch_q8_a16_sliced<q8_5120_25600_Geometry, 16, q8_5120_25600_C16>},
    {24, launch_q8_a16_sliced<q8_5120_25600_Geometry, 24, q8_5120_25600_C24>},
    {32, launch_q8_a16_sliced<q8_5120_25600_Geometry, 32, q8_5120_25600_C32>},
    {40, launch_q8_a16_sliced<q8_5120_25600_Geometry, 40, q8_5120_25600_C40>},
    {48, launch_q8_a16_sliced<q8_5120_25600_Geometry, 48, q8_5120_25600_C48>},
    {56, launch_q8_a16_sliced<q8_5120_25600_Geometry, 56, q8_5120_25600_C56>},
    {64, q8_5120_25600_launch_tiled<16>},
    {128, q8_5120_25600_launch_tiled<32>},
    {0, launch_q8_a16_mma_r64_t128},
};
#if NINFER_TARGET_SPARK
template <class Base>
struct q8_6144_2560_Q8N6144K2560Schedule : Base {};

using q8_6144_2560_Gemv   = Q8A16GemvSchedule<4, 2, 2, 2560, 4>;
using q8_6144_2560_Small8 = Q8A16SlicedKMmaSchedule<8, 8, 2, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                    Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_6144_2560_Small16 =
    Q8A16SlicedKMmaSchedule<16, 8, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::PaddedZero, 2560>;
using q8_6144_2560_Small24 =
    Q8A16SlicedKMmaSchedule<24, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::PaddedZero, 2560>;
using q8_6144_2560_Small40 =
    Q8A16SlicedKMmaSchedule<40, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::PaddedZero, 2560>;
using q8_6144_2560_Hot64   = Q8A16TmaMmaSchedule<64, 64, 64, 16, 3, 8, 2560>;
using q8_6144_2560_Hot96   = Q8A16TmaMmaSchedule<64, 96, 64, 16, 2, 8, 2560>;
using q8_6144_2560_Bulk128 = Q8A16TmaMmaSchedule<64, 128, 64, 16, 2, 8, 2560>;

template <class Schedule>
void q8_6144_2560_gemv(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_gemv<q8_6144_2560_Q8N6144K2560Schedule<Schedule>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_6144_2560_sliced(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_sliced_k_mma<Schedule>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_6144_2560_tma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_tma_mma<q8_6144_2560_Q8N6144K2560Schedule<Schedule>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

Q8Launch select_q8_n6144_k2560(std::int32_t tokens) {
    if (tokens <= 8) return q8_6144_2560_sliced<q8_6144_2560_Small8>;
    if (tokens <= 16) return q8_6144_2560_sliced<q8_6144_2560_Small16>;
    if (tokens <= 24) return q8_6144_2560_sliced<q8_6144_2560_Small24>;
    if (tokens <= 40) return q8_6144_2560_sliced<q8_6144_2560_Small40>;
    if (tokens <= 64) return q8_6144_2560_tma<q8_6144_2560_Hot64>;
    if (tokens <= 96) return q8_6144_2560_tma<q8_6144_2560_Hot96>;
    if (tokens <= 128) return q8_6144_2560_tma<q8_6144_2560_Bulk128>;
    if (tokens <= 192) return q8_6144_2560_tma<q8_6144_2560_Hot96>;
    if (tokens >= 1024 && tokens % 128 == 0) return launch_q8_n6144_k2560_bulk_full;
    return q8_6144_2560_tma<q8_6144_2560_Bulk128>;
}
#else
using q8_6144_2560_S0 = Q8A16GemvSchedule<16, 1, 2, 2560, 4>;
using q8_6144_2560_S1 = Q8A16SlicedKMmaSchedule<16, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_6144_2560_S2 = Q8A16SlicedKMmaSchedule<24, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_6144_2560_S3 =
    Q8A16GroupedSlicedKMmaSchedule<32, 2, 2, 2, 1, 2560, Cache::cg, Cache::ca, true>;
using q8_6144_2560_S4 = Q8A16SlicedKMmaSchedule<40, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_6144_2560_S5 = Q8A16MmaSchedule<32, 32, 128, 16, 16, 2, 3>;
using q8_6144_2560_S6 = Q8A16SlicedKMmaSchedule<40, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_6144_2560_S7 = Q8A16MmaSchedule<32, 64, 64, 32, 16, 2, 3>;
using q8_6144_2560_S8 = Q8A16MmaSchedule<48, 96, 64, 16, 24, 2, 2, Q8MmaFragmentPipeline::PingPong>;
using q8_6144_2560_S9 = Q8A16MmaSchedule<64, 48, 128, 16, 24, 1, 2>;
using q8_6144_2560_S10 = Q8A16MmaSchedule<48, 128, 64, 16, 16, 2, 2, Q8MmaFragmentPipeline::Serial>;
using q8_6144_2560_S11 = Q8A16MmaSchedule<64, 64, 64, 32, 16, 2, 3, Q8MmaFragmentPipeline::Serial,
                                          Cache::cg, Cache::cg, Cache::ca, false, 2560, 20>;
using q8_6144_2560_S12 = Q8A16MmaSchedule<64, 128, 64, 32, 32, 2, 2, Q8MmaFragmentPipeline::Serial,
                                          Cache::cg, Cache::cg, Cache::ca, false, 2560, 20>;

template <class Schedule>
void q8_6144_2560_gemv(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_gemv<Schedule>(q8_linear_operands(x, weight),
                                 LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
                                 LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_6144_2560_grouped(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_grouped_sliced_k_mma<Schedule>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_6144_2560_mma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_mma<Schedule>(q8_linear_operands(x, weight),
                                LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
                                LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_6144_2560_sliced(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_sliced_k_mma<Schedule>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

Q8Launch select_q8_n6144_k2560(std::int32_t tokens) {
    if (tokens <= 16) return q8_6144_2560_sliced<q8_6144_2560_S1>;
    if (tokens <= 24) return q8_6144_2560_sliced<q8_6144_2560_S2>;
    if (tokens <= 32) return q8_6144_2560_grouped<q8_6144_2560_S3>;
    if (tokens <= 40) return q8_6144_2560_sliced<q8_6144_2560_S4>;
    if (tokens <= 64) return q8_6144_2560_mma<q8_6144_2560_S5>;
    if (tokens <= 80) return q8_6144_2560_sliced<q8_6144_2560_S6>;
    if (tokens <= 95) return q8_6144_2560_mma<q8_6144_2560_S7>;
    if (tokens <= 96) return q8_6144_2560_mma<q8_6144_2560_S8>;
    if (tokens <= 112) return q8_6144_2560_mma<q8_6144_2560_S7>;
    if (tokens <= 127) return q8_6144_2560_mma<q8_6144_2560_S9>;
    if (tokens <= 128) return q8_6144_2560_mma<q8_6144_2560_S10>;
    if (tokens <= 512) return q8_6144_2560_mma<q8_6144_2560_S11>;
    return q8_6144_2560_mma<q8_6144_2560_S12>;
}
#endif
using q8_6144_5120_Geometry = Q8N6144K5120;
using q8_6144_5120_Access   = Q8ScaleAccess;
using q8_6144_5120_Stage    = Q8ActivationStage;
using q8_6144_5120_C4 = Q8A16SlicedKMmaSchedule<8, 16, 1, 2, q8_6144_5120_Access::Direct, Cache::ca,
                                                Cache::cg, q8_6144_5120_Stage::RuntimeActive>;
using q8_6144_5120_C8 = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, q8_6144_5120_Access::Shared, Cache::ca,
                                                Cache::cg, q8_6144_5120_Stage::ActiveOnly>;
// Bound registers to allow three resident 256-thread CTAs per SM.
using q8_6144_5120_C16 =
    Q8A16SlicedKMmaSchedule<16, 8, 1, 3, q8_6144_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_6144_5120_Stage::ActiveOnly>;
using q8_6144_5120_C24 =
    Q8A16SlicedKMmaSchedule<24, 4, 1, 2, q8_6144_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_6144_5120_Stage::RuntimeActive>;
using q8_6144_5120_C32 =
    Q8A16SlicedKMmaSchedule<32, 4, 1, 2, q8_6144_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_6144_5120_Stage::ActiveOnly>;
using q8_6144_5120_C40 =
    Q8A16SlicedKMmaSchedule<40, 4, 1, 2, q8_6144_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_6144_5120_Stage::ActiveOnly>;
using q8_6144_5120_C48 =
    Q8A16SlicedKMmaSchedule<48, 4, 1, 2, q8_6144_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_6144_5120_Stage::ActiveOnly>;
using q8_6144_5120_C56 =
    Q8A16SlicedKMmaSchedule<56, 4, 1, 2, q8_6144_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_6144_5120_Stage::ActiveOnly>;
inline constexpr LinearShapeBand<Q8Launch> q8_bands_n6144_k5120[] = {
    {8, launch_q8_a16_sliced<q8_6144_5120_Geometry, 8, q8_6144_5120_C8>},
    {16, launch_q8_a16_sliced<q8_6144_5120_Geometry, 16, q8_6144_5120_C16>},
    {24, launch_q8_a16_sliced<q8_6144_5120_Geometry, 24, q8_6144_5120_C24>},
    {32, launch_q8_a16_sliced<q8_6144_5120_Geometry, 32, q8_6144_5120_C32>},
    {40, launch_q8_a16_sliced<q8_6144_5120_Geometry, 40, q8_6144_5120_C40>},
    {48, launch_q8_a16_sliced<q8_6144_5120_Geometry, 48, q8_6144_5120_C48>},
    {56, launch_q8_a16_sliced<q8_6144_5120_Geometry, 56, q8_6144_5120_C56>},
    {192, launch_q8_a16_mma_r32_t64},
    {0, launch_q8_a16_mma_r64_t128},
};
// the MTP block's attention input projection at tensor-parallel width 2: the 14336-row packed
// query|key|gate|value parent, halved by the Rows shard. This is the shape the lane measured.
//
// The ladder is N14336K5120's, and that is a derivation rather than a copy: every band in it is
// chosen from (n / kBlockRows) * ceil(T / BlockTokens) against the tuned wave, and that expression
// mentions neither K nor the row count, only the fixed 16-row CTA tile this schedule family uses
// (kBlockRows = 16). This shape has 448 row tiles, so T=1 already presents 448 CTAs
// -- 2.6 waves -- and no band needs a different CTA shape to fill the machine; K only sets
// how many 10-wide K iterations each CTA runs (10 here). The MTP block's hot
// band is T<=4 (draft_tokens 3 gives a four-token verify block), which the first band covers.
using q8_7168_5120_Geometry = Q8N7168K5120;
using q8_7168_5120_Access   = Q8ScaleAccess;
using q8_7168_5120_Stage    = Q8ActivationStage;
using q8_7168_5120_C4 = Q8A16SlicedKMmaSchedule<8, 8, 1, 3, q8_7168_5120_Access::Direct, Cache::ca,
                                                Cache::cg, q8_7168_5120_Stage::RuntimeActive>;
using q8_7168_5120_C8 = Q8A16SlicedKMmaSchedule<8, 4, 1, 3, q8_7168_5120_Access::Shared, Cache::ca,
                                                Cache::cg, q8_7168_5120_Stage::ActiveOnly>;
// Bound registers to allow six resident 128-thread CTAs per SM.
using q8_7168_5120_C16 =
    Q8A16SlicedKMmaSchedule<16, 4, 1, 6, q8_7168_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_7168_5120_Stage::RuntimeActive>;
using q8_7168_5120_C24 =
    Q8A16SlicedKMmaSchedule<24, 8, 1, 3, q8_7168_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_7168_5120_Stage::RuntimeActive>;
using q8_7168_5120_C32 =
    Q8A16SlicedKMmaSchedule<32, 4, 1, 3, q8_7168_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_7168_5120_Stage::RuntimeActive>;
using q8_7168_5120_C40 =
    Q8A16SlicedKMmaSchedule<40, 4, 1, 3, q8_7168_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_7168_5120_Stage::RuntimeActive>;
using q8_7168_5120_C48 =
    Q8A16SlicedKMmaSchedule<48, 4, 1, 3, q8_7168_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_7168_5120_Stage::RuntimeActive>;
using q8_7168_5120_C56 =
    Q8A16SlicedKMmaSchedule<56, 4, 1, 3, q8_7168_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_7168_5120_Stage::RuntimeActive>;
inline constexpr LinearShapeBand<Q8Launch> q8_bands_n7168_k5120[] = {
    {8, launch_q8_a16_sliced<q8_7168_5120_Geometry, 8, q8_7168_5120_C8>},
    {16, launch_q8_a16_sliced<q8_7168_5120_Geometry, 16, q8_7168_5120_C16>},
    {24, launch_q8_a16_sliced<q8_7168_5120_Geometry, 24, q8_7168_5120_C24>},
    {32, launch_q8_a16_sliced<q8_7168_5120_Geometry, 32, q8_7168_5120_C32>},
    {40, launch_q8_a16_sliced<q8_7168_5120_Geometry, 40, q8_7168_5120_C40>},
    {48, launch_q8_a16_sliced<q8_7168_5120_Geometry, 48, q8_7168_5120_C48>},
    {56, launch_q8_a16_sliced<q8_7168_5120_Geometry, 56, q8_7168_5120_C56>},
    {64, launch_q8_a16_mma_r32_t64},
    {0, launch_q8_a16_mma_r64_t128},
};
#if NINFER_TARGET_SPARK
template <class Base>
struct q8_8192_2560_Q8N8192K2560Schedule : Base {};

using q8_8192_2560_Gemv   = Q8A16GemvSchedule<4, 2, 2, 2560, 4>;
using q8_8192_2560_Small8 = Q8A16SlicedKMmaSchedule<8, 8, 2, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                    Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_8192_2560_Small16 =
    Q8A16SlicedKMmaSchedule<16, 8, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::PaddedZero, 2560>;
using q8_8192_2560_Small24 =
    Q8A16SlicedKMmaSchedule<24, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::PaddedZero, 2560>;
using q8_8192_2560_Small40 =
    Q8A16SlicedKMmaSchedule<40, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::PaddedZero, 2560>;
using q8_8192_2560_Hot32   = Q8A16TmaMmaSchedule<64, 32, 32, 16, 3, 8, 2560>;
using q8_8192_2560_Hot64   = Q8A16TmaMmaSchedule<64, 64, 64, 16, 3, 8, 2560>;
using q8_8192_2560_Hot96   = Q8A16TmaMmaSchedule<64, 96, 64, 16, 2, 8, 2560>;
using q8_8192_2560_Bulk128 = Q8A16TmaMmaSchedule<64, 128, 64, 16, 2, 8, 2560>;

template <class Schedule>
void q8_8192_2560_gemv(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_gemv<q8_8192_2560_Q8N8192K2560Schedule<Schedule>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_8192_2560_sliced(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_sliced_k_mma<q8_8192_2560_Q8N8192K2560Schedule<Schedule>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_8192_2560_tma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_tma_mma<q8_8192_2560_Q8N8192K2560Schedule<Schedule>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

Q8Launch select_q8_n8192_k2560(std::int32_t tokens) {
    if (tokens <= 8) return q8_8192_2560_sliced<q8_8192_2560_Small8>;
    if (tokens <= 16) return q8_8192_2560_sliced<q8_8192_2560_Small16>;
    if (tokens <= 24) return q8_8192_2560_sliced<q8_8192_2560_Small24>;
    if (tokens <= 40) return q8_8192_2560_sliced<q8_8192_2560_Small40>;
    if (tokens <= 96) return q8_8192_2560_tma<q8_8192_2560_Hot32>;
    if (tokens <= 128) return q8_8192_2560_tma<q8_8192_2560_Hot64>;
    if (tokens <= 192) return q8_8192_2560_tma<q8_8192_2560_Hot96>;
    if (tokens >= 1024 && tokens % 128 == 0) return launch_q8_n8192_k2560_bulk_full;
    return q8_8192_2560_tma<q8_8192_2560_Bulk128>;
}
#endif
// the MTP block's mlp gate/up role at width 2: the 17408-row fused parent halved by the Rows shard.
//
// The ladder is N14336K5120's, and that is a derivation rather than a copy: every band in it is
// chosen from (n / kBlockRows) * ceil(T / BlockTokens) against the tuned wave, and that expression
// mentions neither K nor the row count, only the fixed 16-row CTA tile this schedule family uses
// (kBlockRows = 16). This shape has 544 row tiles, so T=1 already presents 544 CTAs
// -- 3.2 waves -- and no band needs a different CTA shape to fill the machine; K only sets
// how many 10-wide K iterations each CTA runs (10 here). The MTP block's hot
// band is T<=4 (draft_tokens 3 gives a four-token verify block), which the first band covers.
using q8_8704_5120_Geometry = Q8N8704K5120;
using q8_8704_5120_Access   = Q8ScaleAccess;
using q8_8704_5120_Stage    = Q8ActivationStage;
using q8_8704_5120_C4 = Q8A16SlicedKMmaSchedule<8, 8, 1, 3, q8_8704_5120_Access::Direct, Cache::ca,
                                                Cache::cg, q8_8704_5120_Stage::RuntimeActive>;
using q8_8704_5120_C8 = Q8A16SlicedKMmaSchedule<8, 4, 1, 3, q8_8704_5120_Access::Shared, Cache::ca,
                                                Cache::cg, q8_8704_5120_Stage::ActiveOnly>;
// Bound registers to allow six resident 128-thread CTAs per SM.
using q8_8704_5120_C16 =
    Q8A16SlicedKMmaSchedule<16, 4, 1, 6, q8_8704_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_8704_5120_Stage::RuntimeActive>;
using q8_8704_5120_C24 =
    Q8A16SlicedKMmaSchedule<24, 8, 1, 3, q8_8704_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_8704_5120_Stage::RuntimeActive>;
using q8_8704_5120_C32 =
    Q8A16SlicedKMmaSchedule<32, 4, 1, 3, q8_8704_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_8704_5120_Stage::RuntimeActive>;
using q8_8704_5120_C40 =
    Q8A16SlicedKMmaSchedule<40, 4, 1, 3, q8_8704_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_8704_5120_Stage::RuntimeActive>;
using q8_8704_5120_C48 =
    Q8A16SlicedKMmaSchedule<48, 4, 1, 3, q8_8704_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_8704_5120_Stage::RuntimeActive>;
using q8_8704_5120_C56 =
    Q8A16SlicedKMmaSchedule<56, 4, 1, 3, q8_8704_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_8704_5120_Stage::RuntimeActive>;
inline constexpr LinearShapeBand<Q8Launch> q8_bands_n8704_k5120[] = {
    {8, launch_q8_a16_sliced<q8_8704_5120_Geometry, 8, q8_8704_5120_C8>},
    {16, launch_q8_a16_sliced<q8_8704_5120_Geometry, 16, q8_8704_5120_C16>},
    {24, launch_q8_a16_sliced<q8_8704_5120_Geometry, 24, q8_8704_5120_C24>},
    {32, launch_q8_a16_sliced<q8_8704_5120_Geometry, 32, q8_8704_5120_C32>},
    {40, launch_q8_a16_sliced<q8_8704_5120_Geometry, 40, q8_8704_5120_C40>},
    {48, launch_q8_a16_sliced<q8_8704_5120_Geometry, 48, q8_8704_5120_C48>},
    {56, launch_q8_a16_sliced<q8_8704_5120_Geometry, 56, q8_8704_5120_C56>},
    {64, launch_q8_a16_mma_r32_t64},
    {0, launch_q8_a16_mma_r64_t128},
};
inline constexpr LinearShapeBand<Q8Launch> q8_bands_n9216_k2048[] = {
    {13, launch_q8_a16_simt_r8_t4},
    {128, launch_q8_a16_mma_r32_t128},
    {0, launch_q8_a16_mma_r64_t128},
};
using q8_10240_2560_S0 = Q8A16GemvSchedule<4, 1, 2, 2560, 4>;
using q8_10240_2560_S1 = Q8A16SlicedKMmaSchedule<16, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                 Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_10240_2560_S2 = Q8A16SlicedKMmaSchedule<24, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                 Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_10240_2560_S3 = Q8A16SlicedKMmaSchedule<32, 2, 2, 2, Q8ScaleAccess::Shared, Cache::ca,
                                                 Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_10240_2560_S4 = Q8A16SlicedKMmaSchedule<40, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                 Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_10240_2560_S5 = Q8A16SlicedKMmaSchedule<32, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                 Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_10240_2560_S6 = Q8A16MmaSchedule<32, 64, 64, 32, 16, 2, 3>;
using q8_10240_2560_S7 =
    Q8A16MmaSchedule<32, 80, 64, 32, 16, 2, 3, Q8MmaFragmentPipeline::PingPong>;
using q8_10240_2560_S8 = Q8A16MmaSchedule<64, 48, 128, 16, 24, 1, 2>;
using q8_10240_2560_S9 =
    Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2, Q8MmaFragmentPipeline::PingPong, Cache::cg,
                     Cache::cg, Cache::cg>;
using q8_10240_2560_S10 =
    Q8A16MmaSchedule<64, 128, 64, 32, 16, 2, 2, Q8MmaFragmentPipeline::Serial>;
using q8_10240_2560_S11 = Q8A16MmaSchedule<64, 128, 64, 32, 32, 2, 2, Q8MmaFragmentPipeline::Serial,
                                           Cache::cg, Cache::cg, Cache::ca, false, 2560, 20>;

template <class Schedule>
void q8_10240_2560_gemv(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_gemv<Schedule>(q8_linear_operands(x, weight),
                                 LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
                                 LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_10240_2560_mma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_mma<Schedule>(q8_linear_operands(x, weight),
                                LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
                                LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_10240_2560_sliced(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_sliced_k_mma<Schedule>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

inline constexpr LinearShapeBand<Q8Launch> q8_bands_n10240_k2560[] = {
    {16, q8_10240_2560_sliced<q8_10240_2560_S1>}, {24, q8_10240_2560_sliced<q8_10240_2560_S2>},
    {32, q8_10240_2560_sliced<q8_10240_2560_S3>}, {40, q8_10240_2560_sliced<q8_10240_2560_S4>},
    {48, q8_10240_2560_sliced<q8_10240_2560_S5>}, {64, q8_10240_2560_mma<q8_10240_2560_S6>},
    {67, q8_10240_2560_mma<q8_10240_2560_S7>},    {96, q8_10240_2560_mma<q8_10240_2560_S8>},
    {127, q8_10240_2560_mma<q8_10240_2560_S9>},   {128, q8_10240_2560_mma<q8_10240_2560_S10>},
    {0, q8_10240_2560_mma<q8_10240_2560_S11>},
};
inline constexpr LinearShapeBand<Q8Launch> q8_bands_n12288_k2048[] = {
    {16, launch_q8_a16_simt_r8_t4},
    {0, launch_q8_a16_mma_r64_t128},
};
#if NINFER_TARGET_SPARK
using q8_12288_2560_Gemv  = Q8A16GemvSchedule<8, 1, 2, 2560, 1>;
using q8_12288_2560_Small = Q8A16SlicedKMmaSchedule<16, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                    Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_12288_2560_Medium = Q8A16MmaSchedule<32, 32, 128, 16, 16, 2, 3>;
using q8_12288_2560_Group32 =
    Q8A16GroupedSlicedKMmaSchedule<32, 2, 2, 1, 1, 2560, Cache::cg, Cache::ca, true>;
using q8_12288_2560_Mid1 = Q8A16SlicedKMmaSchedule<40, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                   Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_12288_2560_Mid2 = Q8A16SlicedKMmaSchedule<40, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                   Cache::cg, Q8ActivationStage::PaddedZero, 2560>;

template <class Base>
struct q8_12288_2560_Q8N12288K2560Schedule : Base {};

using q8_12288_2560_Hot96   = Q8A16TmaMmaSchedule<64, 96, 64, 16, 2, 8, 2560>;
using q8_12288_2560_Bulk128 = Q8A16TmaMmaSchedule<64, 128, 64, 16, 2, 8, 2560>;

template <class Schedule>
void q8_12288_2560_tma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_tma_mma<q8_12288_2560_Q8N12288K2560Schedule<Schedule>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_12288_2560_gemv(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_gemv<q8_12288_2560_Q8N12288K2560Schedule<Schedule>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_12288_2560_sliced(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_sliced_k_mma<q8_12288_2560_Q8N12288K2560Schedule<Schedule>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_12288_2560_grouped(const Tensor& x, const Weight& weight, Tensor& out,
                           cudaStream_t stream) {
    launch_q8_a16_grouped_sliced_k_mma<q8_12288_2560_Q8N12288K2560Schedule<Schedule>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_12288_2560_mma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_mma<q8_12288_2560_Q8N12288K2560Schedule<Schedule>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

Q8Launch select_q8_n12288_k2560(std::int32_t tokens) {
    if (tokens <= 16) return q8_12288_2560_sliced<q8_12288_2560_Small>;
    if (tokens == 32) return q8_12288_2560_grouped<q8_12288_2560_Group32>;
    if (tokens < 32) return q8_12288_2560_mma<q8_12288_2560_Medium>;
    if (tokens == 34) return q8_12288_2560_sliced<q8_12288_2560_Mid1>;
    if (tokens <= 40) return q8_12288_2560_sliced<q8_12288_2560_Mid2>;
    if (tokens == 64) return q8_12288_2560_mma<q8_instances::MmaR48T64>;
    if (tokens < 64) return q8_12288_2560_mma<q8_instances::MmaR32T64>;
    if (tokens >= 1024 && tokens % 128 == 0) return launch_q8_n12288_k2560_bulk_full;
    if (tokens <= 96 || (tokens > 128 && tokens <= 192))
        return q8_12288_2560_tma<q8_12288_2560_Hot96>;
    return q8_12288_2560_tma<q8_12288_2560_Bulk128>;
}
#else
template <class Schedule>
void q8_12288_2560_packed_gemv(const Tensor& x, const Weight& weight, Tensor& out,
                               cudaStream_t stream) {
    launch_q8_a16_gemv<Schedule>(q8_linear_operands(x, weight),
                                 LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
                                 LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_12288_2560_packed_sliced(const Tensor& x, const Weight& weight, Tensor& out,
                                 cudaStream_t stream) {
    launch_q8_a16_sliced_k_mma<Schedule>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_12288_2560_packed_grouped(const Tensor& x, const Weight& weight, Tensor& out,
                                  cudaStream_t stream) {
    launch_q8_a16_grouped_sliced_k_mma<Schedule>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_12288_2560_packed_mma(const Tensor& x, const Weight& weight, Tensor& out,
                              cudaStream_t stream) {
    launch_q8_a16_mma<Schedule>(q8_linear_operands(x, weight),
                                LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
                                LinearIdentityEpilogue{}, stream);
}

struct q8_12288_2560_Routes {
    template <class S>
    static Q8Launch gemv() {
        return q8_12288_2560_packed_gemv<S>;
    }

    template <class S>
    static Q8Launch sliced() {
        return q8_12288_2560_packed_sliced<S>;
    }

    template <class S>
    static Q8Launch grouped() {
        return q8_12288_2560_packed_grouped<S>;
    }

    template <class S>
    static Q8Launch mma() {
        if constexpr (std::is_same_v<S, q8_instances::MmaR32T64>)
            return launch_q8_a16_mma_r32_t64;
        else if constexpr (std::is_same_v<S, q8_instances::MmaR48T64>)
            return launch_q8_a16_mma_r48_t64;
        else
            return q8_12288_2560_packed_mma<S>;
    }
};

Q8Launch select_q8_n12288_k2560(std::int32_t tokens) {
    return q8_n12288_k2560::select(tokens, q8_12288_2560_Routes{});
}
#endif
#if NINFER_TARGET_SPARK
template <class Base>
struct q8_12288_4096_Q8N12288K4096Schedule : Base {};

using q8_12288_4096_Simt4 = Q8A16SimtSchedule<4, 4, 2, 16, 2, Cache::cg, 2>;
using q8_12288_4096_Simt8 = Q8A16SimtSchedule<8, 8, 1, 32, 2, Cache::cg, 1>;
using q8_12288_4096_Small32 =
    Q8A16SlicedKMmaSchedule<32, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::PaddedZero, 4096>;
using q8_12288_4096_Group16 =
    Q8A16GroupedSlicedKMmaSchedule<16, 2, 2, 2, 1, 4096, Cache::cg, Cache::ca, true>;
using q8_12288_4096_Group32 =
    Q8A16GroupedSlicedKMmaSchedule<32, 2, 2, 1, 1, 4096, Cache::cg, Cache::ca, true>;
using q8_12288_4096_Small40 =
    Q8A16SlicedKMmaSchedule<40, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::PaddedZero, 4096>;
using q8_12288_4096_Hot64   = Q8A16TmaMmaSchedule<64, 64, 64, 16, 3, 8, 4096>;
using q8_12288_4096_Hot96   = Q8A16TmaMmaSchedule<64, 96, 64, 16, 2, 8, 4096>;
using q8_12288_4096_Bulk128 = Q8A16TmaMmaSchedule<64, 128, 64, 16, 2, 8, 4096>;

template <class Schedule>
void q8_12288_4096_simt(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_simt<Schedule>(q8_linear_operands(x, weight),
                                 LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
                                 LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_12288_4096_sliced(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_sliced_k_mma<q8_12288_4096_Q8N12288K4096Schedule<Schedule>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_12288_4096_grouped(const Tensor& x, const Weight& weight, Tensor& out,
                           cudaStream_t stream) {
    launch_q8_a16_grouped_sliced_k_mma<Schedule>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_12288_4096_tma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_tma_mma<q8_12288_4096_Q8N12288K4096Schedule<Schedule>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

Q8Launch select_q8_n12288_k4096(std::int32_t tokens) {
    if (tokens <= 8) return q8_12288_4096_simt<q8_12288_4096_Simt8>;
    if (tokens <= 32) return q8_12288_4096_sliced<q8_12288_4096_Small32>;
    if (tokens <= 40) return q8_12288_4096_sliced<q8_12288_4096_Small40>;
    if (tokens <= 48) return q8_12288_4096_grouped<q8_12288_4096_Group16>;
    if (tokens <= 64) return q8_12288_4096_grouped<q8_12288_4096_Group32>;
    if (tokens <= 96) return q8_12288_4096_tma<q8_12288_4096_Hot64>;
    if (tokens <= 192) return q8_12288_4096_tma<q8_12288_4096_Hot96>;
    if (tokens >= 1024 && tokens % 128 == 0) return launch_q8_n12288_k4096_bulk_full;
    return q8_12288_4096_tma<q8_12288_4096_Bulk128>;
}
#endif
using q8_14336_5120_Geometry = Q8N14336K5120;
using q8_14336_5120_Access   = Q8ScaleAccess;
using q8_14336_5120_Stage    = Q8ActivationStage;
using q8_14336_5120_C4 =
    Q8A16SlicedKMmaSchedule<8, 8, 1, 3, q8_14336_5120_Access::Direct, Cache::ca, Cache::cg,
                            q8_14336_5120_Stage::RuntimeActive>;
using q8_14336_5120_C8 =
    Q8A16SlicedKMmaSchedule<8, 4, 1, 3, q8_14336_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_14336_5120_Stage::ActiveOnly>;
// Bound registers to allow six resident 128-thread CTAs per SM.
using q8_14336_5120_C16 =
    Q8A16SlicedKMmaSchedule<16, 4, 1, 6, q8_14336_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_14336_5120_Stage::RuntimeActive>;
using q8_14336_5120_C24 =
    Q8A16SlicedKMmaSchedule<24, 8, 1, 3, q8_14336_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_14336_5120_Stage::RuntimeActive>;
using q8_14336_5120_C32 =
    Q8A16SlicedKMmaSchedule<32, 4, 1, 3, q8_14336_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_14336_5120_Stage::RuntimeActive>;
using q8_14336_5120_C40 =
    Q8A16SlicedKMmaSchedule<40, 4, 1, 3, q8_14336_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_14336_5120_Stage::RuntimeActive>;
using q8_14336_5120_C48 =
    Q8A16SlicedKMmaSchedule<48, 4, 1, 3, q8_14336_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_14336_5120_Stage::RuntimeActive>;
using q8_14336_5120_C56 =
    Q8A16SlicedKMmaSchedule<56, 4, 1, 3, q8_14336_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_14336_5120_Stage::RuntimeActive>;
inline constexpr LinearShapeBand<Q8Launch> q8_bands_n14336_k5120[] = {
    {8, launch_q8_a16_sliced<q8_14336_5120_Geometry, 8, q8_14336_5120_C8>},
    {16, launch_q8_a16_sliced<q8_14336_5120_Geometry, 16, q8_14336_5120_C16>},
    {24, launch_q8_a16_sliced<q8_14336_5120_Geometry, 24, q8_14336_5120_C24>},
    {32, launch_q8_a16_sliced<q8_14336_5120_Geometry, 32, q8_14336_5120_C32>},
    {40, launch_q8_a16_sliced<q8_14336_5120_Geometry, 40, q8_14336_5120_C40>},
    {48, launch_q8_a16_sliced<q8_14336_5120_Geometry, 48, q8_14336_5120_C48>},
    {56, launch_q8_a16_sliced<q8_14336_5120_Geometry, 56, q8_14336_5120_C56>},
    {64, launch_q8_a16_mma_r32_t64},
    {0, launch_q8_a16_mma_r64_t128},
};
#if NINFER_TARGET_SPARK
template <class Base>
struct q8_16384_2560_Q8N16384K2560Schedule : Base {};

using q8_16384_2560_S0 = Q8A16GemvSchedule<8, 1, 2, 2560, 8>;
using q8_16384_2560_S1 = Q8A16SlicedKMmaSchedule<8, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                 Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_16384_2560_S2 =
    Q8A16GroupedSlicedKMmaSchedule<16, 2, 2, 2, 1, 2560, Cache::cg, Cache::ca, true>;
using q8_16384_2560_S3    = Q8A16SlicedKMmaSchedule<24, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                    Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_16384_2560_S4    = Q8A16SlicedKMmaSchedule<32, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                    Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_16384_2560_S5    = Q8A16SlicedKMmaSchedule<40, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                    Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_16384_2560_S6    = Q8A16MmaSchedule<64, 48, 128, 16, 24, 1, 2>;
using q8_16384_2560_S7    = Q8A16MmaSchedule<32, 64, 64, 32, 16, 2, 3>;
using q8_16384_2560_S8    = Q8A16MmaSchedule<64, 64, 128, 32, 16, 1, 2>;
using q8_16384_2560_Hot96 = Q8A16TmaMmaSchedule<64, 96, 64, 16, 2, 8, 2560>;
using q8_16384_2560_Bulk128 = Q8A16TmaMmaSchedule<64, 128, 64, 16, 2, 8, 2560>;

template <class Schedule>
void q8_16384_2560_gemv(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_gemv<q8_16384_2560_Q8N16384K2560Schedule<Schedule>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_16384_2560_grouped(const Tensor& x, const Weight& weight, Tensor& out,
                           cudaStream_t stream) {
    launch_q8_a16_grouped_sliced_k_mma<q8_16384_2560_Q8N16384K2560Schedule<Schedule>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_16384_2560_mma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_mma<q8_16384_2560_Q8N16384K2560Schedule<Schedule>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_16384_2560_sliced(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_sliced_k_mma<q8_16384_2560_Q8N16384K2560Schedule<Schedule>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_16384_2560_tma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_tma_mma<q8_16384_2560_Q8N16384K2560Schedule<Schedule>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

Q8Launch select_q8_n16384_k2560(std::int32_t tokens) {
    if (tokens <= 8) return q8_16384_2560_sliced<q8_16384_2560_S1>;
    if (tokens <= 16) return q8_16384_2560_grouped<q8_16384_2560_S2>;
    if (tokens <= 24) return q8_16384_2560_sliced<q8_16384_2560_S3>;
    if (tokens <= 32) return q8_16384_2560_sliced<q8_16384_2560_S4>;
    if (tokens <= 40) return q8_16384_2560_sliced<q8_16384_2560_S5>;
    if (tokens <= 48) return q8_16384_2560_mma<q8_16384_2560_S6>;
    if (tokens <= 63) return q8_16384_2560_mma<q8_16384_2560_S7>;
    if (tokens <= 64) return q8_16384_2560_mma<q8_16384_2560_S8>;
    if (tokens <= 96) return q8_16384_2560_tma<q8_16384_2560_Hot96>;
    if (tokens <= 128) return q8_16384_2560_tma<q8_16384_2560_Bulk128>;
    // Avoid doubling the 128-token tile just after the first full tile.
    if (tokens <= 192) return q8_16384_2560_tma<q8_16384_2560_Hot96>;
    if (tokens >= 1024 && tokens % 128 == 0) return launch_q8_n16384_k2560_bulk_full;
    return q8_16384_2560_tma<q8_16384_2560_Bulk128>;
}
#else
using q8_16384_2560_S0 = Q8A16GemvSchedule<8, 1, 2, 2560, 8>;
using q8_16384_2560_S1 = Q8A16SlicedKMmaSchedule<8, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                 Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_16384_2560_S2 =
    Q8A16GroupedSlicedKMmaSchedule<16, 2, 2, 2, 1, 2560, Cache::cg, Cache::ca, true>;
using q8_16384_2560_S3  = Q8A16SlicedKMmaSchedule<24, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                  Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_16384_2560_S4  = Q8A16SlicedKMmaSchedule<32, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                  Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_16384_2560_S5  = Q8A16SlicedKMmaSchedule<40, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca,
                                                  Cache::cg, Q8ActivationStage::PaddedZero, 2560>;
using q8_16384_2560_S6  = Q8A16MmaSchedule<64, 48, 128, 16, 24, 1, 2>;
using q8_16384_2560_S7  = Q8A16MmaSchedule<32, 64, 64, 32, 16, 2, 3>;
using q8_16384_2560_S8  = Q8A16MmaSchedule<64, 64, 128, 32, 16, 1, 2>;
using q8_16384_2560_S9  = Q8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>;
using q8_16384_2560_S10 = Q8A16MmaSchedule<64, 128, 64, 32, 32, 2, 2, Q8MmaFragmentPipeline::Serial,
                                           Cache::cg, Cache::cg, Cache::ca, false, 2560, 20>;
using q8_16384_2560_S11 = Q8A16MmaSchedule<64, 64, 64, 32, 16, 2, 3, Q8MmaFragmentPipeline::Serial,
                                           Cache::cg, Cache::cg, Cache::ca, false, 2560, 20>;

template <class Schedule>
void q8_16384_2560_gemv(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_gemv<Schedule>(q8_linear_operands(x, weight),
                                 LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
                                 LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_16384_2560_grouped(const Tensor& x, const Weight& weight, Tensor& out,
                           cudaStream_t stream) {
    launch_q8_a16_grouped_sliced_k_mma<Schedule>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_16384_2560_mma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_mma<Schedule>(q8_linear_operands(x, weight),
                                LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
                                LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void q8_16384_2560_sliced(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_sliced_k_mma<Schedule>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

Q8Launch select_q8_n16384_k2560(std::int32_t tokens) {
    if (tokens <= 8) return q8_16384_2560_sliced<q8_16384_2560_S1>;
    if (tokens <= 16) return q8_16384_2560_grouped<q8_16384_2560_S2>;
    if (tokens <= 24) return q8_16384_2560_sliced<q8_16384_2560_S3>;
    if (tokens <= 32) return q8_16384_2560_sliced<q8_16384_2560_S4>;
    if (tokens <= 40) return q8_16384_2560_sliced<q8_16384_2560_S5>;
    if (tokens <= 48) return q8_16384_2560_mma<q8_16384_2560_S6>;
    if (tokens <= 63) return q8_16384_2560_mma<q8_16384_2560_S7>;
    if (tokens <= 64) return q8_16384_2560_mma<q8_16384_2560_S8>;
    if (tokens <= 96) return q8_16384_2560_mma<q8_16384_2560_S9>;
    if (tokens <= 128) return q8_16384_2560_mma<q8_16384_2560_S10>;
    if (tokens <= 512) return q8_16384_2560_mma<q8_16384_2560_S11>;
    return q8_16384_2560_mma<q8_16384_2560_S10>;
}
#endif
// The fused mlp gate|up parent's Rows-shard half: 34816 rows halved by the Rows shard at
// tensor-parallel width 2, which is the shape the MTP block's dense MLP presents there (the fused
// parent is 34816 because gate and up are ranges of one object). It sits between the role split's
// 8704 and the width-1 parent's 34816, and the parent is the sibling this ladder comes from.
//
// That is a derivation rather than a copy: every band is chosen from (n / kBlockRows) *
// ceil(T / BlockTokens) against the tuned wave, and this shape presents 1088 row tiles -- 6.4 waves
// at T=1 -- so no band needs a different CTA shape to fill the machine, and K is the parent's 5120,
// so each CTA walks the same ten 512-wide K tiles. What the parent's ladder contributes beyond the
// token bands is its larger-row-block MMA fallbacks (r128_t64 above 64 tokens), which suit a shape
// twice the role split's width better than that sibling's r32_t64.
using q8_17408_5120_Geometry = Q8N17408K5120;
using q8_17408_5120_Access   = Q8ScaleAccess;
using q8_17408_5120_Stage    = Q8ActivationStage;
using q8_17408_5120_C4 =
    Q8A16SlicedKMmaSchedule<8, 4, 1, 2, q8_17408_5120_Access::Direct, Cache::ca, Cache::cg,
                            q8_17408_5120_Stage::PaddedZero>;
using q8_17408_5120_C8 =
    Q8A16SlicedKMmaSchedule<8, 4, 1, 2, q8_17408_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_17408_5120_Stage::ActiveOnly>;
using q8_17408_5120_C16 =
    Q8A16SlicedKMmaSchedule<16, 4, 1, 2, q8_17408_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_17408_5120_Stage::ActiveOnly>;
using q8_17408_5120_C24 =
    Q8A16SlicedKMmaSchedule<24, 8, 1, 2, q8_17408_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_17408_5120_Stage::ActiveOnly>;
using q8_17408_5120_C32 =
    Q8A16SlicedKMmaSchedule<32, 4, 1, 2, q8_17408_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_17408_5120_Stage::RuntimeActive>;
using q8_17408_5120_C40 =
    Q8A16SlicedKMmaSchedule<40, 4, 1, 2, q8_17408_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_17408_5120_Stage::RuntimeActive>;
using q8_17408_5120_C56 =
    Q8A16SlicedKMmaSchedule<56, 4, 1, 2, q8_17408_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_17408_5120_Stage::ActiveOnly>;
inline constexpr LinearShapeBand<Q8Launch> q8_bands_n17408_k5120[] = {
    {8, launch_q8_a16_sliced<q8_17408_5120_Geometry, 8, q8_17408_5120_C8>},
    {16, launch_q8_a16_sliced<q8_17408_5120_Geometry, 16, q8_17408_5120_C16>},
    {24, launch_q8_a16_sliced<q8_17408_5120_Geometry, 24, q8_17408_5120_C24>},
    {32, launch_q8_a16_sliced<q8_17408_5120_Geometry, 32, q8_17408_5120_C32>},
    {40, launch_q8_a16_sliced<q8_17408_5120_Geometry, 40, q8_17408_5120_C40>},
    {48, launch_q8_a16_mma_r64x16_t48_k128_a1},
    {56, launch_q8_a16_sliced<q8_17408_5120_Geometry, 56, q8_17408_5120_C56>},
    {64, launch_q8_a16_mma_r128_t64},
    {0, launch_q8_a16_mma_r64_t128},
};
using q8_34816_5120_Geometry = Q8N34816K5120;
using q8_34816_5120_Access   = Q8ScaleAccess;
using q8_34816_5120_Stage    = Q8ActivationStage;
using q8_34816_5120_C4 =
    Q8A16SlicedKMmaSchedule<8, 4, 1, 2, q8_34816_5120_Access::Direct, Cache::ca, Cache::cg,
                            q8_34816_5120_Stage::PaddedZero>;
using q8_34816_5120_C8 =
    Q8A16SlicedKMmaSchedule<8, 4, 1, 2, q8_34816_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_34816_5120_Stage::ActiveOnly>;
using q8_34816_5120_C16 =
    Q8A16SlicedKMmaSchedule<16, 4, 1, 2, q8_34816_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_34816_5120_Stage::ActiveOnly>;
using q8_34816_5120_C24 =
    Q8A16SlicedKMmaSchedule<24, 8, 1, 2, q8_34816_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_34816_5120_Stage::ActiveOnly>;
using q8_34816_5120_C32 =
    Q8A16SlicedKMmaSchedule<32, 4, 1, 2, q8_34816_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_34816_5120_Stage::RuntimeActive>;
using q8_34816_5120_C40 =
    Q8A16SlicedKMmaSchedule<40, 4, 1, 2, q8_34816_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_34816_5120_Stage::RuntimeActive>;
using q8_34816_5120_C56 =
    Q8A16SlicedKMmaSchedule<56, 4, 1, 2, q8_34816_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_34816_5120_Stage::ActiveOnly>;
inline constexpr LinearShapeBand<Q8Launch> q8_bands_n34816_k5120[] = {
    {8, launch_q8_a16_sliced<q8_34816_5120_Geometry, 8, q8_34816_5120_C8>},
    {16, launch_q8_a16_sliced<q8_34816_5120_Geometry, 16, q8_34816_5120_C16>},
    {24, launch_q8_a16_sliced<q8_34816_5120_Geometry, 24, q8_34816_5120_C24>},
    {32, launch_q8_a16_sliced<q8_34816_5120_Geometry, 32, q8_34816_5120_C32>},
    {40, launch_q8_a16_sliced<q8_34816_5120_Geometry, 40, q8_34816_5120_C40>},
    {48, launch_q8_a16_mma_r64x16_t48_k128_a1},
    {56, launch_q8_a16_sliced<q8_34816_5120_Geometry, 56, q8_34816_5120_C56>},
    {64, launch_q8_a16_mma_r128_t64},
    {0, launch_q8_a16_mma_r64_t128},
};
// the MTP block's output_head at width 2: the 248320-row vocabulary halved by the Rows shard, the
// same geometry text/output_head presents.
//
// The ladder is N14336K5120's, and that is a derivation rather than a copy: every band in it is
// chosen from (n / kBlockRows) * ceil(T / BlockTokens) against the tuned wave, and that expression
// mentions neither K nor the row count, only the fixed 16-row CTA tile this schedule family uses
// (kBlockRows = 16). This shape has 7760 row tiles, so T=1 already presents 7760 CTAs
// -- 46 waves -- and no band needs a different CTA shape to fill the machine; K only sets
// how many 10-wide K iterations each CTA runs (10 here). The MTP block's hot
// band is T<=4 (draft_tokens 3 gives a four-token verify block), which the first band covers.
using q8_124160_5120_Geometry = Q8N124160K5120;
using q8_124160_5120_Access   = Q8ScaleAccess;
using q8_124160_5120_Stage    = Q8ActivationStage;
using q8_124160_5120_C4 =
    Q8A16SlicedKMmaSchedule<8, 8, 1, 3, q8_124160_5120_Access::Direct, Cache::ca, Cache::cg,
                            q8_124160_5120_Stage::RuntimeActive>;
using q8_124160_5120_C8 =
    Q8A16SlicedKMmaSchedule<8, 4, 1, 3, q8_124160_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_124160_5120_Stage::ActiveOnly>;
// Bound registers to allow six resident 128-thread CTAs per SM.
using q8_124160_5120_C16 =
    Q8A16SlicedKMmaSchedule<16, 4, 1, 6, q8_124160_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_124160_5120_Stage::RuntimeActive>;
using q8_124160_5120_C24 =
    Q8A16SlicedKMmaSchedule<24, 8, 1, 3, q8_124160_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_124160_5120_Stage::RuntimeActive>;
using q8_124160_5120_C32 =
    Q8A16SlicedKMmaSchedule<32, 4, 1, 3, q8_124160_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_124160_5120_Stage::RuntimeActive>;
using q8_124160_5120_C40 =
    Q8A16SlicedKMmaSchedule<40, 4, 1, 3, q8_124160_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_124160_5120_Stage::RuntimeActive>;
using q8_124160_5120_C48 =
    Q8A16SlicedKMmaSchedule<48, 4, 1, 3, q8_124160_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_124160_5120_Stage::RuntimeActive>;
using q8_124160_5120_C56 =
    Q8A16SlicedKMmaSchedule<56, 4, 1, 3, q8_124160_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_124160_5120_Stage::RuntimeActive>;
inline constexpr LinearShapeBand<Q8Launch> q8_bands_n124160_k5120[] = {
    {8, launch_q8_a16_sliced<q8_124160_5120_Geometry, 8, q8_124160_5120_C8>},
    {16, launch_q8_a16_sliced<q8_124160_5120_Geometry, 16, q8_124160_5120_C16>},
    {24, launch_q8_a16_sliced<q8_124160_5120_Geometry, 24, q8_124160_5120_C24>},
    {32, launch_q8_a16_sliced<q8_124160_5120_Geometry, 32, q8_124160_5120_C32>},
    {40, launch_q8_a16_sliced<q8_124160_5120_Geometry, 40, q8_124160_5120_C40>},
    {48, launch_q8_a16_sliced<q8_124160_5120_Geometry, 48, q8_124160_5120_C48>},
    {56, launch_q8_a16_sliced<q8_124160_5120_Geometry, 56, q8_124160_5120_C56>},
    {64, launch_q8_a16_mma_r32_t64},
    {0, launch_q8_a16_mma_r64_t128},
};
using q8_248320_5120_Geometry = Q8N248320K5120;
using q8_248320_5120_Access   = Q8ScaleAccess;
using q8_248320_5120_Stage    = Q8ActivationStage;
using q8_248320_5120_C8 =
    Q8A16SlicedKMmaSchedule<8, 8, 1, 2, q8_248320_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_248320_5120_Stage::ActiveOnly>;
using q8_248320_5120_C16 =
    Q8A16SlicedKMmaSchedule<16, 8, 1, 2, q8_248320_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_248320_5120_Stage::ActiveOnly>;
using q8_248320_5120_C24 =
    Q8A16SlicedKMmaSchedule<24, 8, 1, 2, q8_248320_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_248320_5120_Stage::ActiveOnly>;
using q8_248320_5120_C32 =
    Q8A16SlicedKMmaSchedule<32, 8, 1, 2, q8_248320_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_248320_5120_Stage::ActiveOnly>;
using q8_248320_5120_C40 =
    Q8A16SlicedKMmaSchedule<40, 4, 1, 2, q8_248320_5120_Access::Shared, Cache::ca, Cache::cg,
                            q8_248320_5120_Stage::ActiveOnly>;
inline constexpr LinearShapeBand<Q8Launch> q8_bands_n248320_k5120[] = {
    {8, launch_q8_a16_sliced<q8_248320_5120_Geometry, 8, q8_248320_5120_C8>},
    {16, launch_q8_a16_sliced<q8_248320_5120_Geometry, 16, q8_248320_5120_C16>},
    {24, launch_q8_a16_sliced<q8_248320_5120_Geometry, 24, q8_248320_5120_C24>},
    {32, launch_q8_a16_sliced<q8_248320_5120_Geometry, 32, q8_248320_5120_C32>},
    {33, launch_q8_a16_sliced<q8_248320_5120_Geometry, 40, q8_248320_5120_C40>},
    {48, launch_q8_a16_mma_r64x16_t48_k128_a1},
    {64, launch_q8_a16_mma_r64x32_t64_k128_a1},
    {96, launch_q8_a16_mma_r64_t96},
    {0, launch_q8_a16_mma_r64_t128},
};
constexpr LinearShapeRow<Q8LaunchSelector> kShapeRows[] = {
#if NINFER_TARGET_SPARK
    {4096, 4096, select_q8_n4096_k4096},
    {12288, 4096, select_q8_n12288_k4096},
    {2560, 3072, select_q8_n2560_k3072},
    {8192, 2560, select_q8_n8192_k2560},
#endif
    {1024, 2048, select_linear_band<Q8Launch, &q8_bands_n1024_k2048[0]>},
    {1024, 5120, select_linear_band<Q8Launch, &q8_bands_n1024_k5120[0]>},
    {2048, 4096, select_q8_n2048_k4096},
    {2048, 4608, select_q8_n2048_k4608},
    {2048, 16384, select_linear_band<Q8Launch, &q8_bands_n2048_k16384[0]>},
    {2560, 6144, select_q8_n2560_k6144},
    {4608, 4608, select_q8_n4608_k4608},
    {2560, 4608, select_q8_n2560_k4608},
    {2560, 4096, select_q8_n2560_k4096},
    {2560, 7680, select_q8_n2560_k7680},
    {5120, 4608, select_q8_n5120_k4608},
    {5120, 6144, select_linear_band<Q8Launch, &q8_bands_n5120_k6144[0]>},
    {5120, 10240, select_linear_band<Q8Launch, &q8_bands_n5120_k10240[0]>},
    {5120, 17408, select_linear_band<Q8Launch, &q8_bands_n5120_k17408[0]>},
    {5120, 25600, select_linear_band<Q8Launch, &q8_bands_n5120_k25600[0]>},
    {6144, 2560, select_q8_n6144_k2560},
    {6144, 5120, select_linear_band<Q8Launch, &q8_bands_n6144_k5120[0]>},
    {9216, 2048, select_linear_band<Q8Launch, &q8_bands_n9216_k2048[0]>},
    {10240, 2560, select_linear_band<Q8Launch, &q8_bands_n10240_k2560[0]>},
    {12288, 2048, select_linear_band<Q8Launch, &q8_bands_n12288_k2048[0]>},
    // The 35B DFlash2 draft's Q8 projections.
    {2048, 10240, select_linear_band<Q8Launch, &q8_bands_n2048_k10240[0]>},
    {2560, 2048, select_linear_band<Q8Launch, &q8_bands_n2560_k2048[0]>},
    {256, 2048, select_linear_band<Q8Launch, &q8_bands_n256_k2048[0]>},
    {12288, 2560, select_q8_n12288_k2560},
    {14336, 5120, select_linear_band<Q8Launch, &q8_bands_n14336_k5120[0]>},
    {16384, 2560, select_q8_n16384_k2560},
    {34816, 5120, select_linear_band<Q8Launch, &q8_bands_n34816_k5120[0]>},
    {248320, 5120, select_linear_band<Q8Launch, &q8_bands_n248320_k5120[0]>},
    // The width-2 MTP geometries. Appended, never reordered: the lookup is linear first-match, so
    // every entry above resolves exactly as it did.
    {7168, 5120, select_linear_band<Q8Launch, &q8_bands_n7168_k5120[0]>},
    {8704, 5120, select_linear_band<Q8Launch, &q8_bands_n8704_k5120[0]>},
    {124160, 5120, select_linear_band<Q8Launch, &q8_bands_n124160_k5120[0]>},
    {5120, 3072, select_linear_band<Q8Launch, &q8_bands_n5120_k3072[0]>},
    {5120, 8704, select_linear_band<Q8Launch, &q8_bands_n5120_k8704[0]>},
    // The fused mlp gate|up parent's Rows-shard half: 34816 halves to 17408 at width 2.
    {17408, 5120, select_linear_band<Q8Launch, &q8_bands_n17408_k5120[0]>},
};
constexpr LinearShapeTable<Q8LaunchSelector> kShapes{kShapeRows};

std::span<const LinearShapeRow<Q8LaunchSelector>> q8_shape_rows() { return kShapes.rows(); }
} // namespace ninfer::ops::detail
