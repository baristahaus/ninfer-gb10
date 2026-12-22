// bf16 projection shape table: one row per geometry, target variants selected by
// NINFER_TARGET_SPARK.
#include "core/platform.h"
#include "ops/linear/common/shape_table.h"
#include "ops/linear/projection/bf16/bf16_dispatch.h"
#include "ops/linear/bf16/flash_next/bf16_dispatch.h"
#include "ops/linear/kernels/bf16/bf16_mma_epilogue.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/linear/projection/bf16/bf16_launch.cuh"
#include <stdexcept>
#include "ops/linear/projection/bf16/shapes/contiguous_routes.cuh"
#include "ops/linear/projection/bf16/rtx5090/shapes/n13952_k2560.cuh"
#include "ops/linear/projection/bf16/rtx5090/shapes/n1664_k2560.cuh"
#include "ops/linear/kernels/bf16/bf16_instances.cuh"

namespace ninfer::ops::detail {
#if NINFER_TARGET_SPARK
using bf16_48_2560_S0 = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<4, 2, 1, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    2560>;
using bf16_48_2560_S1 = Bf16ScheduleInstance<
    Bf16A16SimtSchedule<4, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>,
    2560>;
using bf16_48_2560_S2 =
    Bf16A16SimtSchedule<4, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>;
using bf16_48_2560_S3 =
    Bf16A16SimtSchedule<8, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>;
using bf16_48_2560_Short =
    Bf16ScheduleInstance<Bf16KTailSchedule<Bf16A16SlicedKMmaSchedule<16, 8, 16, 64, 2>>, 2560>;
using bf16_48_2560_Hot    = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 8, 64, 2>, 2560>;
using bf16_48_2560_Medium = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 16, 8, 64, 2>, 2560>;
using bf16_48_2560_Bulk =
    Bf16ScheduleInstance<Bf16KTailSchedule<Bf16A16SlicedKMmaSchedule<16, 32, 4, 64, 2>>, 2560>;
using bf16_48_2560_Large = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 32, 8, 64, 2>, 2560>;
inline constexpr LinearShapeBand<Bf16Launch> bf16_bands_n48_k2560[] = {
    {8, launch_bf16_simt<bf16_48_2560_S1>},
    {12, launch_bf16_simt<bf16_48_2560_S2>},
    {16, launch_bf16_simt<bf16_48_2560_S3>},
    {64, launch_bf16_sliced_k_mma<bf16_48_2560_Short>},
    {128, launch_bf16_sliced_k_mma<bf16_48_2560_Hot>},
    {256, launch_bf16_sliced_k_mma<bf16_48_2560_Medium>},
    {1024, launch_bf16_sliced_k_mma<bf16_48_2560_Bulk>},
    {0, launch_bf16_sliced_k_mma<bf16_48_2560_Large>},
};
#else
using bf16_48_2560_S0 = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<4, 2, 1, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    2560>;
using bf16_48_2560_S1 = Bf16ScheduleInstance<
    Bf16A16SimtSchedule<4, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>,
    2560>;
using bf16_48_2560_S2 =
    Bf16A16SimtSchedule<4, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>;
using bf16_48_2560_S3 =
    Bf16A16SimtSchedule<8, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>;
using bf16_48_2560_S4 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 8, 64, 2>, 2560>;
using bf16_48_2560_S5 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 32, 8, 64, 2>, 2560>;
inline constexpr LinearShapeBand<Bf16Launch> bf16_bands_n48_k2560[] = {
    {8, launch_bf16_simt<bf16_48_2560_S1>},
    {12, launch_bf16_simt<bf16_48_2560_S2>},
    {16, launch_bf16_simt<bf16_48_2560_S3>},
    {128, launch_bf16_sliced_k_mma<bf16_48_2560_S4>},
    {0, launch_bf16_sliced_k_mma<bf16_48_2560_S5>},
};
#endif
#if NINFER_TARGET_SPARK
// This geometry owns its CUDA entries even when its constants match another shape.
template <class Base>
struct bf16_96_2560_Bf16N96K2560Schedule : Base {};

using bf16_96_2560_S0 = bf16_96_2560_Bf16N96K2560Schedule<Bf16ScheduleInstance<
    Bf16A16GemvSchedule<4, 2, 1, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    2560>>;
using bf16_96_2560_S1 = bf16_96_2560_Bf16N96K2560Schedule<Bf16ScheduleInstance<
    Bf16A16SimtSchedule<4, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>,
    2560>>;
using bf16_96_2560_S2 = bf16_96_2560_Bf16N96K2560Schedule<
    Bf16A16SimtSchedule<8, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>>;
using bf16_96_2560_S3 = bf16_96_2560_Bf16N96K2560Schedule<
    Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 8, 64, 2>, 2560>>;
using bf16_96_2560_S4 = bf16_96_2560_Bf16N96K2560Schedule<
    Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 32, 8, 64, 2>, 2560>>;
using bf16_96_2560_S5 = bf16_96_2560_Bf16N96K2560Schedule<Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 32, 256, 16, 8, 3, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::RowFast>,
    2560>>;

template <class S>
void bf16_96_2560_launch_warp(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    static_assert(!bf16_predicated_rows<S>);
    launch_bf16_a16_mma<S>(bf16_a16_operands(x, w),
                           LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                           Bf16MmaWarpStoreEpilogue{}, stream);
}

inline constexpr LinearShapeBand<Bf16Launch> bf16_bands_n96_k2560[] = {
    {16, launch_bf16_simt<bf16_96_2560_S2>},
    {128, launch_bf16_sliced_k_mma<bf16_96_2560_S3>},
    {512, launch_bf16_sliced_k_mma<bf16_96_2560_S4>},
    {0, bf16_96_2560_launch_warp<bf16_96_2560_S5>},
};
#else
using bf16_96_2560_S0 = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<4, 2, 1, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    2560>;
using bf16_96_2560_S1 = Bf16ScheduleInstance<
    Bf16A16SimtSchedule<4, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>,
    2560>;
using bf16_96_2560_S2 =
    Bf16A16SimtSchedule<8, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>;
using bf16_96_2560_S3 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 8, 64, 2>, 2560>;
using bf16_96_2560_S4 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 32, 8, 64, 2>, 2560>;
using bf16_96_2560_S5 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 32, 256, 16, 8, 3, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    2560>;
inline constexpr LinearShapeBand<Bf16Launch> bf16_bands_n96_k2560[] = {
    {16, launch_bf16_simt<bf16_96_2560_S2>},
    {128, launch_bf16_sliced_k_mma<bf16_96_2560_S3>},
    {512, launch_bf16_sliced_k_mma<bf16_96_2560_S4>},
    {0, launch_bf16_mma<bf16_96_2560_S5>},
};
#endif
inline constexpr LinearShapeBand<Bf16Launch> bf16_bands_n256_k5120[] = {
    {76,
     launch_bf16_sliced_k_mma<Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 16>, 5120>>},
    {160,
     launch_bf16_sliced_k_mma<Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 16, 8>, 5120>>},
    {640, launch_bf16_mma<Bf16ScheduleInstance<Bf16A16MmaR32T32K256S3, 5120>>},
    {1024, launch_bf16_mma<Bf16ScheduleInstance<Bf16A16MmaR32T32K128S3, 5120>>},
    {1280, launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T32K64S3, 5120>>},
    {0, launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T64K128S2, 5120>>},
};
#if NINFER_TARGET_SPARK
template <class Schedule>
using bf16_288_4096_Static = Bf16ScheduleInstance<Schedule, 4096>;
template <class Schedule>
using bf16_288_4096_Tail = bf16_288_4096_Static<Bf16KTailSchedule<Schedule>>;
using bf16_288_4096_Gemv = bf16_288_4096_Tail<
    Bf16A16GemvSchedule<4, 4, 1, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>>;
using bf16_288_4096_Short      = bf16_288_4096_Tail<Bf16A16SlicedKMmaSchedule<16, 8, 16, 64, 2>>;
using bf16_288_4096_Hot        = bf16_288_4096_Tail<Bf16A16SlicedKMmaSchedule<16, 16, 8, 64, 2>>;
using bf16_288_4096_Transition = bf16_288_4096_Tail<Bf16A16SlicedKMmaSchedule<16, 16, 4, 64, 2>>;
using bf16_288_4096_Medium     = bf16_288_4096_Tail<Bf16A16SlicedKMmaSchedule<16, 32, 4, 64, 2>>;
using bf16_288_4096_Mma16      = bf16_288_4096_Static<
    Bf16A16MmaSchedule<48, 16, 128, 16, 8, 3, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>>;
using bf16_288_4096_Mma32 = bf16_288_4096_Static<
    Bf16A16MmaSchedule<48, 32, 256, 16, 8, 2, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>>;
using bf16_288_4096_Tma32 =
    bf16_288_4096_Static<Bf16A16TmaMmaSchedule<48, 32, 128, 16, 16, 2, 2, Bf16MmaRaster::RowFast>>;
using bf16_288_4096_Tma64 =
    bf16_288_4096_Static<Bf16A16TmaMmaSchedule<48, 64, 64, 16, 32, 2, 2, Bf16MmaRaster::RowFast>>;
inline constexpr LinearShapeBand<Bf16Launch> bf16_bands_n288_k4096[] = {
    {16, launch_bf16_sliced_k_mma<bf16_288_4096_Short>},
    {32, launch_bf16_sliced_k_mma<bf16_288_4096_Hot>},
    {40, launch_bf16_sliced_k_mma<bf16_288_4096_Transition>},
    {64, launch_bf16_sliced_k_mma<bf16_288_4096_Medium>},
    {128, launch_bf16_mma<bf16_288_4096_Mma16>},
    {256, launch_bf16_mma<bf16_288_4096_Mma32>},
    {512, launch_bf16_tma_mma<bf16_288_4096_Tma32>},
    {0, launch_bf16_tma_mma<bf16_288_4096_Tma64>},
};
#endif
#if NINFER_TARGET_SPARK
template <class Base>
struct bf16_320_10240_Bf16HcFinalDownSchedule : Base {};
template <class S>
using bf16_320_10240_Native =
    bf16_320_10240_Bf16HcFinalDownSchedule<Bf16ScheduleInstance<S, 10240>>;
template <class S>
using bf16_320_10240_Tail =
    bf16_320_10240_Bf16HcFinalDownSchedule<Bf16RowTailSchedule<Bf16ScheduleInstance<S, 10240>>>;
using bf16_320_10240_Gemv = bf16_320_10240_Native<
    Bf16A16GemvSchedule<2, 2, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>>;
using bf16_320_10240_Simt = bf16_320_10240_Native<
    Bf16A16SimtSchedule<2, 2, 1, 16, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 1, 1, 2, 2>>;
using bf16_320_10240_Hot8   = bf16_320_10240_Native<Bf16A16SlicedKMmaSchedule<16, 8, 4, 128, 3>>;
using bf16_320_10240_Hot16  = bf16_320_10240_Native<Bf16A16SlicedKMmaSchedule<16, 16, 4, 128, 3>>;
using bf16_320_10240_Hot32  = bf16_320_10240_Native<Bf16A16SlicedKMmaSchedule<16, 32, 8, 64, 2>>;
using bf16_320_10240_Late32 = bf16_320_10240_Native<Bf16A16SlicedKMmaSchedule<16, 32, 4, 64, 2>>;
using bf16_320_10240_Rows64Deep = bf16_320_10240_Native<
    Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 6, 1, Bf16MmaRaster::RowFast, 1>>;
using bf16_320_10240_Rows64Two = bf16_320_10240_Native<
    Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 3, 1, Bf16MmaRaster::RowFast, 1>>;
using bf16_320_10240_Rows128Deep = bf16_320_10240_Tail<
    Bf16A16TmaMmaSchedule<128, 64, 64, 64, 16, 4, 1, Bf16MmaRaster::RowFast, 1>>;
using bf16_320_10240_Rows128Two = bf16_320_10240_Tail<
    Bf16A16TmaMmaSchedule<128, 64, 64, 64, 16, 2, 1, Bf16MmaRaster::RowFast, 1>>;

template <class S>
void bf16_320_10240_launch_warp(const Tensor& x, const Weight& w, Tensor& out,
                                cudaStream_t stream) {
    static_assert(!bf16_predicated_rows<S>);
    launch_bf16_a16_tma_mma<S>(bf16_a16_operands(x, w),
                               LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                               Bf16MmaWarpStoreEpilogue{}, stream);
}

template <class S>
void bf16_320_10240_launch_hot_warp(const Tensor& x, const Weight& w, Tensor& out,
                                    cudaStream_t stream) {
    static_assert(!bf16_predicated_rows<S>);
    launch_bf16_a16_sliced_k_mma<S>(bf16_a16_operands(x, w),
                                    LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                                    Bf16MmaWarpStoreEpilogue{}, stream);
}

Bf16Launch select_bf16_n320_k10240(std::int32_t tokens) {
    if (tokens <= 16) return launch_bf16_sliced_k_mma<bf16_320_10240_Hot8>;
    if (tokens <= 32) return launch_bf16_sliced_k_mma<bf16_320_10240_Hot16>;
    if (tokens <= 64) return bf16_320_10240_launch_hot_warp<bf16_320_10240_Hot32>;
    if (tokens <= 128) return launch_bf16_sliced_k_mma<bf16_320_10240_Late32>;
    if (tokens <= 576) return launch_bf16_tma_mma<bf16_320_10240_Rows64Deep>;
    if (tokens <= 768) return launch_bf16_tma_mma<bf16_320_10240_Rows128Deep>;
    if (tokens <= 1216) return bf16_320_10240_launch_warp<bf16_320_10240_Rows64Two>;
    const std::int64_t token_tiles = (static_cast<std::int64_t>(tokens) + 63) / 64;
    const auto work64              = ((5 * token_tiles + 47) / 48) * 64 * 64;
    const auto work128_deep        = ((3 * token_tiles + 47) / 48) * 128 * 64;
    const auto work128_two         = ((3 * token_tiles + 95) / 96) * 2 * 128 * 64;
    // Prefer a complete single-CTA wave when two residents round up more work.
    if (work128_deep < work128_two && work128_deep <= work64)
        return launch_bf16_tma_mma<bf16_320_10240_Rows128Deep>;
    // Predicating 384 physical rows adds work for N320; retain the stricter wave guard.
    if (work128_two <= work64) return launch_bf16_tma_mma<bf16_320_10240_Rows128Two>;
    return launch_bf16_tma_mma<bf16_320_10240_Rows64Deep>;
}
#else
using bf16_320_10240_S0 = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<2, 1, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    10240>;
using bf16_320_10240_S1 = Bf16ScheduleInstance<
    Bf16A16SimtSchedule<8, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>,
    10240>;
using bf16_320_10240_S2 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 4, 128, 3>, 10240>;
using bf16_320_10240_S3 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 16, 4, 128, 3>, 10240>;
using bf16_320_10240_S4 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 16, 4, 64, 3>, 10240>;
using bf16_320_10240_S5 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<32, 64, 64, 16, 8, 4, 1>, 10240>;
using bf16_320_10240_S6 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<32, 80, 64, 16, 8, 5, 1>, 10240>;

Bf16Launch select_bf16_n320_k10240(std::int32_t tokens) {
    if (tokens <= 8) return launch_bf16_simt<bf16_320_10240_S1>;
    if (tokens <= 48) return launch_bf16_sliced_k_mma<bf16_320_10240_S2>;
    if (tokens <= 96) return launch_bf16_sliced_k_mma<bf16_320_10240_S3>;
    if (tokens <= 128) return launch_bf16_sliced_k_mma<bf16_320_10240_S4>;
    if (tokens <= 512) return launch_bf16_tma_mma<bf16_320_10240_S5>;
    return launch_bf16_tma_mma<bf16_320_10240_S6>;
}
#endif
#if NINFER_TARGET_SPARK
template <class Base>
struct bf16_324_10240_Bf16HcDownInjectSchedule : Base {};
template <class S>
using bf16_324_10240_Native =
    bf16_324_10240_Bf16HcDownInjectSchedule<Bf16ScheduleInstance<S, 10240>>;
template <class S>
using bf16_324_10240_Tail =
    bf16_324_10240_Bf16HcDownInjectSchedule<Bf16RowTailSchedule<Bf16ScheduleInstance<S, 10240>>>;
using bf16_324_10240_Gemv = bf16_324_10240_Native<
    Bf16A16GemvSchedule<2, 2, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>>;
using bf16_324_10240_SimtTwo = bf16_324_10240_Native<
    Bf16A16SimtSchedule<8, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>>;
using bf16_324_10240_Simt = bf16_324_10240_Native<
    Bf16A16SimtSchedule<2, 2, 1, 16, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 1, 1, 2, 2>>;
using bf16_324_10240_Hot8   = bf16_324_10240_Tail<Bf16A16SlicedKMmaSchedule<16, 8, 4, 128, 3>>;
using bf16_324_10240_Hot16  = bf16_324_10240_Tail<Bf16A16SlicedKMmaSchedule<16, 16, 4, 128, 3>>;
using bf16_324_10240_Hot32  = bf16_324_10240_Tail<Bf16A16SlicedKMmaSchedule<16, 32, 8, 64, 2>>;
using bf16_324_10240_Late32 = bf16_324_10240_Tail<Bf16A16SlicedKMmaSchedule<16, 32, 4, 64, 2>>;
using bf16_324_10240_HotTma = bf16_324_10240_Tail<Bf16A16TmaMmaSchedule<16, 32, 128, 16, 8, 3, 1>>;
using bf16_324_10240_Rows64Deep =
    bf16_324_10240_Tail<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 6, 1, Bf16MmaRaster::RowFast, 1>>;
using bf16_324_10240_Rows128Deep = bf16_324_10240_Tail<
    Bf16A16TmaMmaSchedule<128, 64, 64, 64, 16, 4, 1, Bf16MmaRaster::RowFast, 1>>;
using bf16_324_10240_Rows128Two = bf16_324_10240_Tail<
    Bf16A16TmaMmaSchedule<128, 64, 64, 64, 16, 2, 1, Bf16MmaRaster::RowFast, 1>>;

Bf16Launch select_bf16_n324_k10240(std::int32_t tokens) {
    if (tokens <= 16) return launch_bf16_sliced_k_mma<bf16_324_10240_Hot8>;
    if (tokens <= 32) return launch_bf16_sliced_k_mma<bf16_324_10240_Hot16>;
    if (tokens <= 64) return launch_bf16_sliced_k_mma<bf16_324_10240_Hot32>;
    if (tokens <= 96) return launch_bf16_sliced_k_mma<bf16_324_10240_Late32>;
    if (tokens <= 128) return launch_bf16_tma_mma<bf16_324_10240_HotTma>;
    if (tokens <= 512) return launch_bf16_tma_mma<bf16_324_10240_Rows64Deep>;
    if (tokens <= 1024) return launch_bf16_tma_mma<bf16_324_10240_Rows128Deep>;
    const std::int64_t token_tiles = (static_cast<std::int64_t>(tokens) + 63) / 64;
    const auto work64              = ((6 * token_tiles + 47) / 48) * 64 * 64;
    const auto work128_deep        = ((3 * token_tiles + 47) / 48) * 128 * 64;
    const auto work128_two         = ((3 * token_tiles + 95) / 96) * 2 * 128 * 64;
    // Prefer a complete single-CTA wave when two residents round up more work.
    if (work128_deep < work128_two && work128_deep <= work64)
        return launch_bf16_tma_mma<bf16_324_10240_Rows128Deep>;
    // Matched traffic controls show about 25% fewer L2 sectors for the wider tile.
    // Keep its wave penalty within that measured reuse benefit; public curves cover seams.
    if (3 * work128_two <= 4 * work64) return launch_bf16_tma_mma<bf16_324_10240_Rows128Two>;
    return launch_bf16_tma_mma<bf16_324_10240_Rows64Deep>;
}
#else
using bf16_324_10240_S0 = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<2, 1, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    10240>;
using bf16_324_10240_S1 = Bf16ScheduleInstance<
    Bf16A16SimtSchedule<8, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>,
    10240>;
using bf16_324_10240_S2 =
    Bf16RowTailSchedule<Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 4, 128, 3>, 10240>>;
using bf16_324_10240_S3 =
    Bf16RowTailSchedule<Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 16, 4, 128, 3>, 10240>>;
using bf16_324_10240_S4 =
    Bf16RowTailSchedule<Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 16, 4, 64, 6>, 10240>>;
using bf16_324_10240_S5 = Bf16RowTailSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<32, 64, 64, 16, 8, 4, 1>, 10240>>;
using bf16_324_10240_S6 = Bf16RowTailSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 48, 64, 16, 8, 4, 1>, 10240>>;

Bf16Launch select_bf16_n324_k10240(std::int32_t tokens) {
    if (tokens <= 8) return launch_bf16_simt<bf16_324_10240_S1>;
    if (tokens <= 48) return launch_bf16_sliced_k_mma<bf16_324_10240_S2>;
    if (tokens <= 96) return launch_bf16_sliced_k_mma<bf16_324_10240_S3>;
    if (tokens <= 128) return launch_bf16_sliced_k_mma<bf16_324_10240_S4>;
    if (tokens <= 512) return launch_bf16_tma_mma<bf16_324_10240_S5>;
    return launch_bf16_tma_mma<bf16_324_10240_S6>;
}
#endif
#if NINFER_TARGET_SPARK
template <class Base>
struct bf16_640_2560_N640K2560 : Bf16ScheduleInstance<Base, 2560> {};

using bf16_640_2560_Vector = bf16_640_2560_N640K2560<
    Bf16A16GemvSchedule<4, 2, 1, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>>;
template <int Tokens>
using bf16_640_2560_Sliced =
    bf16_640_2560_N640K2560<Bf16A16SlicedKMmaSchedule<16, Tokens, 4, 64, 2>>;
using bf16_640_2560_Small = bf16_640_2560_N640K2560<
    Bf16A16MmaSchedule<32, 16, 64, 16, 8, 3, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>>;
using bf16_640_2560_Medium =
    bf16_640_2560_N640K2560<Bf16A16TmaMmaSchedule<64, 32, 64, 16, 16, 3, 2>>;
using bf16_640_2560_Bulk = bf16_640_2560_N640K2560<
    Bf16A16TmaMmaSchedule<128, 64, 64, 32, 32, 2, 2, Bf16MmaRaster::RowFast>>;

template <class S>
void bf16_640_2560_warp_store(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_bf16_a16_tma_mma<S>(bf16_a16_operands(x, w),
                               LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                               Bf16MmaWarpStoreEpilogue{}, stream);
}

inline constexpr LinearShapeBand<Bf16Launch> bf16_bands_n640_k2560[] = {
    {8, launch_bf16_sliced_k_mma<bf16_640_2560_Sliced<8>>},
    {32, launch_bf16_sliced_k_mma<bf16_640_2560_Sliced<16>>},
    {64, launch_bf16_sliced_k_mma<bf16_640_2560_Sliced<32>>},
    {128, launch_bf16_mma<bf16_640_2560_Small>},
    {256, bf16_640_2560_warp_store<bf16_640_2560_Medium>},
    {0, bf16_640_2560_warp_store<bf16_640_2560_Bulk>},
};
#endif
#if NINFER_TARGET_SPARK
template <class Base>
struct bf16_1152_1152_Bf16VisionOutputSchedule : Base {};
template <class Base>
using bf16_1152_1152_Output =
    bf16_1152_1152_Bf16VisionOutputSchedule<Bf16ScheduleInstance<Base, 1152>>;
using bf16_1152_1152_Tiny  = bf16_1152_1152_Output<Bf16A16SlicedKMmaSchedule<16, 8, 3, 128, 2>>;
using bf16_1152_1152_Small = bf16_1152_1152_Bf16VisionOutputSchedule<
    Bf16KTailSchedule<Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 4, 64, 2>, 1152>>>;
using bf16_1152_1152_Middle = bf16_1152_1152_Output<
    Bf16A16MmaSchedule<32, 16, 128, 16, 8, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>>;
using bf16_1152_1152_Hot = bf16_1152_1152_Output<
    Bf16A16MmaSchedule<32, 32, 64, 16, 8, 3, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>>;
using bf16_1152_1152_Narrow =
    bf16_1152_1152_Output<Bf16A16TmaMmaSchedule<64, 32, 64, 16, 16, 3, 2>>;
using bf16_1152_1152_Medium =
    bf16_1152_1152_Output<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 3, 2>>;
using bf16_1152_1152_Wide96 =
    bf16_1152_1152_Output<Bf16A16TmaMmaSchedule<96, 128, 64, 32, 32, 3, 1>>;
using bf16_1152_1152_Wide128 = bf16_1152_1152_Output<
    Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1, Bf16MmaRaster::RowFast>>;
using bf16_1152_1152_Wide192 = bf16_1152_1152_Output<
    Bf16A16TmaMmaSchedule<192, 128, 64, 64, 32, 2, 1, Bf16MmaRaster::RowFast>>;

template <class Schedule>
void bf16_1152_1152_launch_vector(const Tensor& x, const Weight& w, Tensor& out,
                                  cudaStream_t stream) {
    launch_bf16_a16_tma_mma<Schedule>(bf16_a16_operands(x, w),
                                      LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                                      Bf16TmaVectorEpilogue{}, stream);
}

template <class S>
void bf16_1152_1152_launch_warp_projection(const Tensor& x, const Weight& w, Tensor& out,
                                           cudaStream_t stream) {
    launch_bf16_a16_tma_mma<S>(bf16_a16_operands(x, w),
                               LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                               Bf16MmaWarpStoreEpilogue{}, stream);
}

Bf16Launch select_bf16_n1152_k1152(std::int32_t tokens) {
    if (tokens > 131072 || tokens % 4 != 0)
        throw std::invalid_argument("bf16 linear: P must be a multiple of 4 in [4,131072]");
    if (tokens <= 8) return launch_bf16_sliced_k_mma<bf16_1152_1152_Tiny>;
    if (tokens <= 16) return launch_bf16_sliced_k_mma<bf16_1152_1152_Small>;
    if (tokens <= 64) return launch_bf16_mma<bf16_1152_1152_Middle>;
    if (tokens <= 128) return launch_bf16_mma<bf16_1152_1152_Hot>;
    if (tokens <= 192) return bf16_1152_1152_launch_warp_projection<bf16_1152_1152_Narrow>;
    if (tokens <= 320) return bf16_1152_1152_launch_warp_projection<bf16_1152_1152_Medium>;
    if (tokens > 4096) return bf16_1152_1152_launch_warp_projection<bf16_1152_1152_Wide128>;
    const auto tiles   = (static_cast<std::int64_t>(tokens) + 127) / 128;
    const auto work96  = 96 * ((12 * tiles + 47) / 48);
    const auto work128 = 128 * ((9 * tiles + 47) / 48);
    const auto work192 = 192 * ((6 * tiles + 47) / 48);
    if (work192 <= work96 && work192 <= work128)
        return bf16_1152_1152_launch_vector<bf16_1152_1152_Wide192>;
    if (work128 < work96) return bf16_1152_1152_launch_warp_projection<bf16_1152_1152_Wide128>;
    return bf16_1152_1152_launch_warp_projection<bf16_1152_1152_Wide96>;
}
#else
using bf16_1152_1152_S0 = Bf16KTailSchedule<Bf16ScheduleInstance<
    Bf16A16SimtSchedule<8, 4, 1, 8, 4, 4, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 4>,
    1152>>;
using bf16_1152_1152_S1 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 3, 128, 2>, 1152>;
using bf16_1152_1152_S2 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<32, 8, 3, 128, 2>, 1152>;
using bf16_1152_1152_S3 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<32, 16, 3, 128, 2>, 1152>;
using bf16_1152_1152_S4 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<32, 32, 3, 64, 2>, 1152>;
using bf16_1152_1152_S5 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 32, 64, 16, 8, 3, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    1152>;
using bf16_1152_1152_S6 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<32, 64, 64, 16, 8, 3, 1>, 1152>;
using bf16_1152_1152_S7 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 3, 2>, 1152>;
using bf16_1152_1152_S8 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 3, 1>, 1152>;
using bf16_1152_1152_S9 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, 1152>;

Bf16Launch select_bf16_n1152_k1152(std::int32_t tokens) {
    if (tokens > 131072 || tokens % 4 != 0)
        throw std::invalid_argument("bf16 linear: P must be a multiple of 4 in [4,131072]");
    if (tokens <= 16) return launch_bf16_sliced_k_mma<bf16_1152_1152_S1>;
    if (tokens <= 32) return launch_bf16_sliced_k_mma<bf16_1152_1152_S2>;
    if (tokens <= 40) return launch_bf16_sliced_k_mma<bf16_1152_1152_S3>;
    if (tokens <= 64) return launch_bf16_sliced_k_mma<bf16_1152_1152_S4>;
    if (tokens <= 128) return launch_bf16_mma<bf16_1152_1152_S5>;
    if (tokens <= 256) return launch_bf16_tma_mma<bf16_1152_1152_S6>;
    if (tokens <= 512) return launch_bf16_tma_mma<bf16_1152_1152_S7>;
    if (tokens <= 1024) return launch_bf16_tma_mma<bf16_1152_1152_S8>;
    if (tokens <= 2048) return launch_bf16_tma_mma<bf16_1152_1152_S9>;
    return launch_bf16_tma_mma<bf16_1152_1152_S7>;
}
#endif
#if NINFER_TARGET_SPARK
template <class Base>
struct bf16_1152_1536_Bf16VisionPatchSchedule : Base {};
template <class Base>
using bf16_1152_1536_Patch =
    bf16_1152_1536_Bf16VisionPatchSchedule<Bf16ScheduleInstance<Base, 1536>>;
using bf16_1152_1536_Tiny    = bf16_1152_1536_Bf16VisionPatchSchedule<Bf16ScheduleInstance<
    Bf16A16SimtSchedule<4, 1, 2, 16, 4, 2, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 1, 1, 2>,
    1536, 4, true>>;
using bf16_1152_1536_Small8  = bf16_1152_1536_Patch<Bf16A16SlicedKMmaSchedule<16, 8, 4, 64, 2>>;
using bf16_1152_1536_Small16 = bf16_1152_1536_Patch<Bf16A16SlicedKMmaSchedule<32, 8, 4, 64, 2>>;
using bf16_1152_1536_Middle  = bf16_1152_1536_Patch<
    Bf16A16MmaSchedule<32, 16, 128, 16, 8, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>>;
using bf16_1152_1536_Hot    = bf16_1152_1536_Patch<Bf16A16TmaMmaSchedule<32, 32, 64, 16, 8, 3, 2>>;
using bf16_1152_1536_Narrow = bf16_1152_1536_Patch<Bf16A16TmaMmaSchedule<64, 32, 64, 16, 16, 3, 2>>;
using bf16_1152_1536_Medium = bf16_1152_1536_Patch<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 3, 2>>;
using bf16_1152_1536_Wide128 =
    bf16_1152_1536_Patch<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1, Bf16MmaRaster::RowFast>>;
using bf16_1152_1536_Wide192 =
    bf16_1152_1536_Patch<Bf16A16TmaMmaSchedule<192, 128, 64, 64, 32, 2, 1, Bf16MmaRaster::RowFast>>;

template <class Schedule>
void bf16_1152_1536_launch_vector(const Tensor& x, const Weight& w, Tensor& out,
                                  cudaStream_t stream) {
    launch_bf16_a16_tma_mma<Schedule>(bf16_a16_operands(x, w),
                                      LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                                      Bf16TmaVectorEpilogue{}, stream);
}

template <class S>
void bf16_1152_1536_launch_warp_projection(const Tensor& x, const Weight& w, Tensor& out,
                                           cudaStream_t stream) {
    launch_bf16_a16_tma_mma<S>(bf16_a16_operands(x, w),
                               LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                               Bf16MmaWarpStoreEpilogue{}, stream);
}

Bf16Launch select_bf16_n1152_k1536(std::int32_t tokens) {
    if (tokens > 131072 || tokens % 4 != 0)
        throw std::invalid_argument("bf16 linear: P must be a multiple of 4 in [4,131072]");
    if (tokens <= 8) return launch_bf16_sliced_k_mma<bf16_1152_1536_Small8>;
    if (tokens <= 16) return launch_bf16_sliced_k_mma<bf16_1152_1536_Small16>;
    if (tokens <= 64) return launch_bf16_mma<bf16_1152_1536_Middle>;
    if (tokens <= 128) return launch_bf16_tma_mma<bf16_1152_1536_Hot>;
    if (tokens <= 192) return launch_bf16_tma_mma<bf16_1152_1536_Narrow>;
    if (tokens <= 320) return bf16_1152_1536_launch_warp_projection<bf16_1152_1536_Medium>;
    // The native weight fits L2; row-fast traversal retains it while sharing each X tile.
    if (tokens > 4096) return bf16_1152_1536_launch_vector<bf16_1152_1536_Wide128>;
    const auto tiles    = (static_cast<std::int64_t>(tokens) + 127) / 128;
    const auto waves128 = (9 * tiles + 47) / 48;
    const auto waves192 = (6 * tiles + 47) / 48;
    if (192 * waves192 <= 128 * waves128)
        return bf16_1152_1536_launch_warp_projection<bf16_1152_1536_Wide192>;
    return bf16_1152_1536_launch_vector<bf16_1152_1536_Wide128>;
}
#else
using bf16_1152_1536_S0 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 4, 64, 2>, 1536>;
using bf16_1152_1536_S1 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<32, 8, 4, 64, 2>, 1536>;
using bf16_1152_1536_S2 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<32, 8, 3, 128, 2>, 1536>;
using bf16_1152_1536_S3 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 16, 256, 16, 8, 3, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    1536>;
using bf16_1152_1536_S4 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 32, 256, 16, 16, 3, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    1536>;
using bf16_1152_1536_S5 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 32, 64, 16, 16, 3, 2>, 1536>;
using bf16_1152_1536_S6 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 3, 2>, 1536>;
using bf16_1152_1536_S7 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 3, 1>, 1536>;
using bf16_1152_1536_S8 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, 1536>;

Bf16Launch select_bf16_n1152_k1536(std::int32_t tokens) {
    if (tokens > 131072 || tokens % 4 != 0)
        throw std::invalid_argument("bf16 linear: P must be a multiple of 4 in [4,131072]");
    if (tokens <= 8) return launch_bf16_sliced_k_mma<bf16_1152_1536_S0>;
    if (tokens <= 16) return launch_bf16_sliced_k_mma<bf16_1152_1536_S1>;
    if (tokens <= 32) return launch_bf16_sliced_k_mma<bf16_1152_1536_S2>;
    if (tokens <= 64) return launch_bf16_mma<bf16_1152_1536_S3>;
    if (tokens <= 128) return launch_bf16_mma<bf16_1152_1536_S4>;
    if (tokens <= 256) return launch_bf16_tma_mma<bf16_1152_1536_S5>;
    if (tokens <= 512) return launch_bf16_tma_mma<bf16_1152_1536_S6>;
    if (tokens <= 1024) return launch_bf16_tma_mma<bf16_1152_1536_S7>;
    if (tokens <= 2048) return launch_bf16_tma_mma<bf16_1152_1536_S8>;
    return launch_bf16_tma_mma<bf16_1152_1536_S6>;
}
#endif
#if NINFER_TARGET_SPARK
template <class Base>
struct bf16_1152_2560_N1152K2560 : Base {};
template <class Base>
using bf16_1152_2560_Schedule = bf16_1152_2560_N1152K2560<Bf16ScheduleInstance<Base, 2560>>;
using bf16_1152_2560_Vector   = bf16_1152_2560_Schedule<
    Bf16A16GemvSchedule<4, 2, 1, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>>;
using bf16_1152_2560_Sliced = bf16_1152_2560_Schedule<Bf16A16SlicedKMmaSchedule<16, 8, 4, 128, 2>>;
template <int Stages>
using bf16_1152_2560_Small = bf16_1152_2560_Schedule<
    Bf16A16MmaSchedule<32, 32, 128, 16, 8, Stages, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>>;
using bf16_1152_2560_Medium =
    bf16_1152_2560_Schedule<Bf16A16TmaMmaSchedule<128, 80, 64, 32, 16, 3>>;
using bf16_1152_2560_Bulk = bf16_1152_2560_Schedule<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3>>;
using bf16_1152_2560_BulkRows = bf16_1152_2560_Schedule<
    Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1, Bf16MmaRaster::RowFast>>;
using bf16_1152_2560_Wide = bf16_1152_2560_Schedule<
    Bf16A16TmaMmaSchedule<128, 256, 64, 64, 64, 2, 1, Bf16MmaRaster::RowFast>>;
using bf16_1152_2560_Tall = bf16_1152_2560_Schedule<Bf16A16TmaMmaSchedule<192, 128, 64, 64, 32, 2>>;

template <class S>
void bf16_1152_2560_warp_store(const Tensor& x, const Weight& weight, Tensor& out,
                               cudaStream_t stream) {
    launch_bf16_a16_tma_mma<S>(bf16_a16_operands(x, weight),
                               LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n},
                               Bf16MmaWarpStoreEpilogue{}, stream);
}

inline constexpr LinearShapeBand<Bf16Launch> bf16_bands_n1152_k2560[] = {
    {8, launch_bf16_sliced_k_mma<bf16_1152_2560_Sliced>},
    {64, launch_bf16_mma<bf16_1152_2560_Small<3>>},
    {128, launch_bf16_mma<bf16_1152_2560_Small<2>>},
    {256, bf16_1152_2560_warp_store<bf16_1152_2560_Medium>},
    {512, bf16_1152_2560_warp_store<bf16_1152_2560_Bulk>},
    {1024, launch_bf16_tma_mma<bf16_1152_2560_Tall>},
    {2048, bf16_1152_2560_warp_store<bf16_1152_2560_BulkRows>},
    {0, bf16_1152_2560_warp_store<bf16_1152_2560_Wide>},
};
#endif
#if NINFER_TARGET_SPARK
template <class S, int Tag>
struct bf16_1152_4304_Bf16VisionFc2Schedule : S {};
template <class S, int Tag>
using bf16_1152_4304_Fc2 =
    bf16_1152_4304_Bf16VisionFc2Schedule<Bf16KTailSchedule<Bf16ScheduleInstance<S, 4304>>, Tag>;
using bf16_1152_4304_Tiny4 = bf16_1152_4304_Fc2<
    Bf16A16SimtSchedule<4, 1, 2, 16, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 1, 1, 2, 4>,
    20>;
using bf16_1152_4304_Tiny8 = bf16_1152_4304_Bf16VisionFc2Schedule<
    Bf16KTailSchedule<Bf16ScheduleInstance<
        Bf16A16SimtSchedule<4, 1, 2, 8, 4, 2, Bf16SimtActivationAccess::WarpPacked,
                            Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 1, 1, 2, 8>,
        4304, 8>>,
    21>;
using bf16_1152_4304_Slice = bf16_1152_4304_Fc2<Bf16A16SlicedKMmaSchedule<16, 8, 4, 64, 2>, 22>;
using bf16_1152_4304_Small = bf16_1152_4304_Fc2<
    Bf16A16MmaSchedule<32, 16, 128, 16, 8, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    23>;
using bf16_1152_4304_OriginalHot =
    bf16_1152_4304_Fc2<Bf16A16MmaSchedule<32, 32, 256, 16, 8, 3, 1, Cache::cg, Cache::cg,
                                          Bf16MmaFragmentPipeline::PingPong,
                                          Bf16MmaRaster::TokenFast, Bf16MmaSwizzle::Xor64, 1>,
                       4>;
using bf16_1152_4304_Hot = bf16_1152_4304_Fc2<Bf16A16TmaMmaSchedule<32, 32, 64, 16, 8, 3, 2>, 24>;
using bf16_1152_4304_Narrow =
    bf16_1152_4304_Fc2<Bf16A16TmaMmaSchedule<64, 32, 64, 16, 16, 3, 2>, 25>;
using bf16_1152_4304_Medium =
    bf16_1152_4304_Fc2<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 3, 2>, 26>;
using bf16_1152_4304_Wide96 =
    bf16_1152_4304_Fc2<Bf16A16TmaMmaSchedule<96, 128, 64, 32, 32, 3, 1>, 27>;
using bf16_1152_4304_Wide128 =
    bf16_1152_4304_Fc2<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, 28>;
using bf16_1152_4304_Wide192 =
    bf16_1152_4304_Fc2<Bf16A16TmaMmaSchedule<192, 128, 64, 64, 32, 2, 1>, 29>;
using bf16_1152_4304_Row96 =
    bf16_1152_4304_Fc2<Bf16A16TmaMmaSchedule<96, 128, 64, 32, 32, 3, 1, Bf16MmaRaster::RowFast>,
                       30>;
using bf16_1152_4304_Row128 =
    bf16_1152_4304_Fc2<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1, Bf16MmaRaster::RowFast>,
                       31>;
using bf16_1152_4304_Row192 =
    bf16_1152_4304_Fc2<Bf16A16TmaMmaSchedule<192, 128, 64, 64, 32, 2, 1, Bf16MmaRaster::RowFast>,
                       32>;

template <class S>
void bf16_1152_4304_launch_vector_projection(const Tensor& x, const Weight& w, Tensor& out,
                                             cudaStream_t stream) {
    launch_bf16_a16_tma_mma<S>(bf16_a16_operands(x, w),
                               LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                               Bf16TmaVectorEpilogue{}, stream);
}

template <class S>
void bf16_1152_4304_launch_warp_projection(const Tensor& x, const Weight& w, Tensor& out,
                                           cudaStream_t stream) {
    launch_bf16_a16_tma_mma<S>(bf16_a16_operands(x, w),
                               LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                               Bf16MmaWarpStoreEpilogue{}, stream);
}

Bf16Launch select_bf16_n1152_k4304(std::int32_t tokens) {
    if (tokens > 131072 || tokens % 4 != 0)
        throw std::invalid_argument("bf16 linear: P must be a multiple of 4 in [4,131072]");
    if (tokens <= 8) return launch_bf16_simt<bf16_1152_4304_Tiny8>;
    if (tokens <= 16) return launch_bf16_sliced_k_mma<bf16_1152_4304_Slice>;
    if (tokens <= 80) return launch_bf16_mma<bf16_1152_4304_Small>;
    if (tokens <= 96) return bf16_1152_4304_launch_warp_projection<bf16_1152_4304_Hot>;
    if (tokens > 96 && tokens <= 116) return launch_bf16_mma<bf16_1152_4304_OriginalHot>;
    if (tokens <= 128) return launch_bf16_tma_mma<bf16_1152_4304_Hot>;
    if (tokens <= 160) return launch_bf16_tma_mma<bf16_1152_4304_Narrow>;
    if (tokens <= 384) return launch_bf16_tma_mma<bf16_1152_4304_Medium>;
    if (tokens > 4096) return bf16_1152_4304_launch_vector_projection<bf16_1152_4304_Row128>;
    const auto tiles   = (static_cast<std::int64_t>(tokens) + 127) / 128;
    const auto work96  = 96 * ((12 * tiles + 47) / 48);
    const auto work128 = 128 * ((9 * tiles + 47) / 48);
    const auto work192 = 192 * ((6 * tiles + 47) / 48);
    if (tokens <= 1024) {
        if (work192 <= work96 && work192 <= work128)
            return launch_bf16_tma_mma<bf16_1152_4304_Wide192>;
        if (work128 < work96) return bf16_1152_4304_launch_warp_projection<bf16_1152_4304_Wide128>;
        return bf16_1152_4304_launch_warp_projection<bf16_1152_4304_Wide96>;
    }
    if (work128 <= work96 && work128 <= work192)
        return bf16_1152_4304_launch_warp_projection<bf16_1152_4304_Row128>;
    if (work192 <= work96) return bf16_1152_4304_launch_warp_projection<bf16_1152_4304_Row192>;
    return bf16_1152_4304_launch_warp_projection<bf16_1152_4304_Row96>;
}
#else
using bf16_1152_4304_S0 =
    Bf16KTailSchedule<Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 6, 128, 2>, 4304>>;
using bf16_1152_4304_S1 =
    Bf16KTailSchedule<Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 16, 8, 64, 2>, 4304>>;
using bf16_1152_4304_S2 =
    Bf16KTailSchedule<Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<32, 16, 8, 64, 2>, 4304>>;
using bf16_1152_4304_S3 = Bf16KTailSchedule<
    Bf16ScheduleInstance<Bf16A16MmaSchedule<32, 16, 256, 16, 8, 3, 1, Cache::cg, Cache::cg,
                                            Bf16MmaFragmentPipeline::PingPong,
                                            Bf16MmaRaster::TokenFast, Bf16MmaSwizzle::Xor64, 1>,
                         4304>>;
using bf16_1152_4304_S4 = Bf16KTailSchedule<
    Bf16ScheduleInstance<Bf16A16MmaSchedule<32, 32, 256, 16, 8, 3, 1, Cache::cg, Cache::cg,
                                            Bf16MmaFragmentPipeline::PingPong,
                                            Bf16MmaRaster::TokenFast, Bf16MmaSwizzle::Xor64, 1>,
                         4304>>;
using bf16_1152_4304_S5 = Bf16KTailSchedule<Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<32, 32, 64, 16, 8, 4, 1, Bf16MmaRaster::TokenFast, 1, 1>, 4304>>;
using bf16_1152_4304_S6 = Bf16KTailSchedule<
    Bf16A16TmaMmaSchedule<64, 40, 64, 16, 8, 5, 1, Bf16MmaRaster::TokenFast, 1, 1>>;
using bf16_1152_4304_S7 = Bf16KTailSchedule<Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 4, 1, Bf16MmaRaster::RowFast, 1, 1>, 4304>>;
using bf16_1152_4304_S8 = Bf16KTailSchedule<Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 3, 1, Bf16MmaRaster::Grouped, 4, 1>, 4304>>;
using bf16_1152_4304_S9 = Bf16KTailSchedule<
    Bf16A16TmaMmaSchedule<128, 128, 64, 32, 32, 3, 1, Bf16MmaRaster::TokenFast, 1, 1>>;
using bf16_1152_4304_S10 = Bf16KTailSchedule<Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<128, 112, 64, 32, 16, 2, 1, Bf16MmaRaster::TokenFast, 1, 1>, 4304>>;

Bf16Launch select_bf16_n1152_k4304(std::int32_t tokens) {
    if (tokens > 131072 || tokens % 4 != 0)
        throw std::invalid_argument("bf16 linear: P must be a multiple of 4 in [4,131072]");
    if (tokens <= 16) return launch_bf16_sliced_k_mma<bf16_1152_4304_S0>;
    if (tokens <= 32) return launch_bf16_sliced_k_mma<bf16_1152_4304_S1>;
    if (tokens <= 40) return launch_bf16_sliced_k_mma<bf16_1152_4304_S2>;
    if (tokens <= 64) return launch_bf16_mma<bf16_1152_4304_S3>;
    if (tokens <= 116) return launch_bf16_mma<bf16_1152_4304_S4>;
    if (tokens <= 128) return launch_bf16_tma_mma<bf16_1152_4304_S5>;
    if (tokens <= 256) return launch_bf16_tma_mma<bf16_1152_4304_S6>;
    if (tokens <= 512) return launch_bf16_tma_mma<bf16_1152_4304_S7>;
    if (tokens <= 1024) return launch_bf16_tma_mma<bf16_1152_4304_S8>;
    if (tokens <= 2048) return launch_bf16_tma_mma<bf16_1152_4304_S9>;
    return launch_bf16_tma_mma<bf16_1152_4304_S10>;
}
#endif
#if NINFER_TARGET_SPARK
// The geometry owns its CUDA entries, even where constants match another Op.
template <class Base>
struct bf16_1664_2560_Bf16N1664K2560Schedule : Base {};

using bf16_1664_2560_Gemv = bf16_1664_2560_Bf16N1664K2560Schedule<Bf16ScheduleInstance<
    Bf16A16GemvSchedule<4, 2, 1, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    2560>>;
template <int Stages>
using bf16_1664_2560_Hot32  = bf16_1664_2560_Bf16N1664K2560Schedule<Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 32, 128, 16, 8, Stages, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    2560>>;
using bf16_1664_2560_HotTma = bf16_1664_2560_Bf16N1664K2560Schedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 32, 64, 16, 16, 3, 2>, 2560>>;
using bf16_1664_2560_Mid48 = bf16_1664_2560_Bf16N1664K2560Schedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 48, 64, 32, 16, 2>, 2560>>;
using bf16_1664_2560_Bulk64 = bf16_1664_2560_Bf16N1664K2560Schedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 64, 64, 32, 32, 2>, 2560>>;
using bf16_1664_2560_Bulk80 = bf16_1664_2560_Bf16N1664K2560Schedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 80, 64, 32, 16, 3>, 2560>>;
template <Bf16MmaRaster Raster>
using bf16_1664_2560_Bulk96 = bf16_1664_2560_Bf16N1664K2560Schedule<Bf16ScheduleInstance<
    Bf16RowTailSchedule<Bf16A16TmaMmaSchedule<96, 128, 64, 32, 32, 3, 1, Raster>>, 2560>>;
template <Bf16MmaRaster Raster>
using bf16_1664_2560_Bulk192 = bf16_1664_2560_Bf16N1664K2560Schedule<Bf16ScheduleInstance<
    Bf16RowTailSchedule<Bf16A16TmaMmaSchedule<192, 128, 64, 64, 32, 2, 1, Raster>>, 2560>>;

template <class S>
void bf16_1664_2560_launch_warp_projection(const Tensor& x, const Weight& w, Tensor& out,
                                           cudaStream_t stream) {
    launch_bf16_a16_tma_mma<S>(bf16_a16_operands(x, w),
                               LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                               Bf16MmaWarpStoreEpilogue{}, stream);
}

Bf16Launch select_bf16_n1664_k2560(std::int32_t tokens) {
    if (tokens <= 32) return launch_bf16_mma<bf16_1664_2560_Hot32<3>>;
    if (tokens <= 64) return launch_bf16_mma<bf16_1664_2560_Hot32<2>>;
    if (tokens <= 96) return launch_bf16_mma<bf16_1664_2560_Hot32<3>>;
    if (tokens <= 128) return launch_bf16_tma_mma<bf16_1664_2560_HotTma>;
    if (tokens <= 160) return bf16_1664_2560_launch_warp_projection<bf16_1664_2560_Bulk80>;
    if (tokens <= 256) return launch_bf16_tma_mma<bf16_1664_2560_Bulk96<Bf16MmaRaster::TokenFast>>;
    if (tokens <= 336) return bf16_1664_2560_launch_warp_projection<bf16_1664_2560_Mid48>;
    if (tokens <= 448) return bf16_1664_2560_launch_warp_projection<bf16_1664_2560_Bulk64>;
    if (tokens <= 560) return bf16_1664_2560_launch_warp_projection<bf16_1664_2560_Bulk80>;
    // Keep the measured 80-token trough before its next CTA wave at 1441.
    if (tokens > 1408 && tokens <= 1440)
        return bf16_1664_2560_launch_warp_projection<bf16_1664_2560_Bulk80>;
    const std::int64_t t = tokens;
    const auto waves96   = (18 * ((t + 127) / 128) + 47) / 48;
    const auto waves192  = (9 * ((t + 127) / 128) + 47) / 48;
    const auto cost96    = waves96 * 96 * 128;
    const auto cost192   = waves192 * 192 * 128;
    if (tokens <= 2048) {
        const auto waves64 = (13 * ((t + 63) / 64) + 95) / 96;
        const auto cost64  = waves64 * 2 * 128 * 64;
        // Keep wider fragment reuse only when complete CTA waves add no work.
        if (cost192 <= cost96 && (cost192 < cost64 || (tokens > 1152 && cost192 == cost64)))
            return launch_bf16_tma_mma<bf16_1664_2560_Bulk192<Bf16MmaRaster::TokenFast>>;
        if (cost96 < cost64)
            return launch_bf16_tma_mma<bf16_1664_2560_Bulk96<Bf16MmaRaster::TokenFast>>;
        return bf16_1664_2560_launch_warp_projection<bf16_1664_2560_Bulk64>;
    }
    if (cost192 <= cost96)
        return launch_bf16_tma_mma<bf16_1664_2560_Bulk192<Bf16MmaRaster::RowFast>>;
    return launch_bf16_tma_mma<bf16_1664_2560_Bulk96<Bf16MmaRaster::RowFast>>;
}
#else
Bf16Launch select_bf16_n1664_k2560(std::int32_t tokens) {
    return bf16_n1664_k2560::select(tokens, Bf16ContiguousRoutes{});
}
#endif
#if NINFER_TARGET_SPARK
template <class Schedule>
using bf16_2048_4096_Static = Bf16ScheduleInstance<Schedule, 4096>;
using bf16_2048_4096_Gemv   = bf16_2048_4096_Static<
    Bf16A16GemvSchedule<4, 2, 1, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>>;
using bf16_2048_4096_Short  = bf16_2048_4096_Static<Bf16A16SlicedKMmaSchedule<16, 8, 8, 64, 2>>;
using bf16_2048_4096_Small  = bf16_2048_4096_Static<Bf16A16SlicedKMmaSchedule<16, 16, 4, 64, 2>>;
using bf16_2048_4096_Narrow = bf16_2048_4096_Static<
    Bf16A16MmaSchedule<32, 32, 128, 16, 8, 3, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>>;
using bf16_2048_4096_Medium = bf16_2048_4096_Static<
    Bf16A16MmaSchedule<64, 32, 64, 16, 16, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>>;
using bf16_2048_4096_Large =
    bf16_2048_4096_Static<Bf16A16TmaMmaSchedule<128, 64, 64, 32, 32, 2, 1>>;
using bf16_2048_4096_Bulk =
    bf16_2048_4096_Static<Bf16A16TmaMmaSchedule<128, 128, 64, 32, 32, 2, 1>>;
using bf16_2048_4096_Streaming = bf16_2048_4096_Static<
    Bf16A16TmaMmaSchedule<128, 128, 64, 32, 32, 2, 1, Bf16MmaRaster::RowFast>>;
inline constexpr LinearShapeBand<Bf16Launch> bf16_bands_n2048_k4096[] = {
    {8, launch_bf16_sliced_k_mma<bf16_2048_4096_Short>},
    {16, launch_bf16_sliced_k_mma<bf16_2048_4096_Small>},
    {32, launch_bf16_mma<bf16_2048_4096_Narrow>},
    {128, launch_bf16_mma<bf16_2048_4096_Medium>},
    {512, launch_bf16_tma_mma<bf16_2048_4096_Large>},
    {2048, launch_bf16_tma_mma<bf16_2048_4096_Bulk>},
    {0, launch_bf16_tma_mma<bf16_2048_4096_Streaming>},
};
#endif
#if NINFER_TARGET_SPARK
template <class Base>
struct bf16_2560_320_N2560K320 : Bf16ScheduleInstance<Base, 320> {};

using bf16_2560_320_Small = bf16_2560_320_N2560K320<
    Bf16A16MmaSchedule<64, 16, 64, 16, 8, 3, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>>;
using bf16_2560_320_Medium =
    bf16_2560_320_N2560K320<Bf16A16TmaMmaSchedule<64, 32, 64, 16, 16, 3, 2>>;
using bf16_2560_320_Wide =
    bf16_2560_320_N2560K320<Bf16A16TmaMmaSchedule<128, 64, 64, 32, 32, 2, 2>>;
using bf16_2560_320_Bulk =
    bf16_2560_320_N2560K320<Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 2, 2>>;
using bf16_2560_320_BulkRows = bf16_2560_320_N2560K320<
    Bf16A16TmaMmaSchedule<128, 64, 64, 32, 32, 2, 2, Bf16MmaRaster::RowFast>>;

template <class S>
void bf16_2560_320_warp_store(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_bf16_a16_tma_mma<S>(bf16_a16_operands(x, w),
                               LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                               Bf16MmaWarpStoreEpilogue{}, stream);
}

inline constexpr LinearShapeBand<Bf16Launch> bf16_bands_n2560_k320[] = {
    {32, launch_bf16_mma<bf16_2560_320_Small>},
    {64, bf16_2560_320_warp_store<bf16_2560_320_Medium>},
    {128, bf16_2560_320_warp_store<bf16_2560_320_Wide>},
    {2048, bf16_2560_320_warp_store<bf16_2560_320_Bulk>},
    {0, bf16_2560_320_warp_store<bf16_2560_320_BulkRows>},
};
#endif
#if NINFER_TARGET_SPARK
template <class Base>
struct bf16_2560_2560_Bf16N2560K2560Schedule : Base {};

using bf16_2560_2560_Gemv   = bf16_2560_2560_Bf16N2560K2560Schedule<Bf16ScheduleInstance<
    Bf16A16GemvSchedule<4, 1, 2, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    2560>>;
using bf16_2560_2560_Sliced = bf16_2560_2560_Bf16N2560K2560Schedule<
    Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 4, 64, 3>, 2560>>;
using bf16_2560_2560_Hot64      = bf16_2560_2560_Bf16N2560K2560Schedule<Bf16ScheduleInstance<
    Bf16A16MmaSchedule<64, 32, 128, 32, 16, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    2560>>;
using bf16_2560_2560_Prefill64  = bf16_2560_2560_Bf16N2560K2560Schedule<Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<128, 64, 64, 32, 32, 2, 2, Bf16MmaRaster::TokenFast, 1>, 2560>>;
using bf16_2560_2560_Prefill128 = bf16_2560_2560_Bf16N2560K2560Schedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, 2560>>;
// Reuse input fragments across rows with different pipeline depths in the hot bands.
using bf16_2560_2560_HotTwoStage   = bf16_2560_2560_Bf16N2560K2560Schedule<Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 32, 128, 16, 8, 2, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    2560>>;
using bf16_2560_2560_HotThreeStage = bf16_2560_2560_Bf16N2560K2560Schedule<Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 32, 128, 16, 8, 3, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    2560>>;
using bf16_2560_2560_Prefill192    = bf16_2560_2560_Bf16N2560K2560Schedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<160, 192, 64, 80, 48, 2, 1>, 2560>>;
using bf16_2560_2560_LargeGrouped = bf16_2560_2560_Bf16N2560K2560Schedule<Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<256, 128, 64, 128, 32, 2, 1, Bf16MmaRaster::Grouped, 6, 3>, 2560>>;

template <class S>
void bf16_2560_2560_launch_warp_projection(const Tensor& x, const Weight& w, Tensor& out,
                                           cudaStream_t stream) {
    launch_bf16_a16_tma_mma<S>(bf16_a16_operands(x, w),
                               LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                               Bf16MmaWarpStoreEpilogue{}, stream);
}

Bf16Launch select_bf16_n2560_k2560(std::int32_t tokens) {
    if (tokens <= 8) return launch_bf16_sliced_k_mma<bf16_2560_2560_Sliced>;
    if (tokens <= 64) return launch_bf16_mma<bf16_2560_2560_HotThreeStage>;
    if (tokens <= 96) return launch_bf16_mma<bf16_2560_2560_HotTwoStage>;
    if (tokens <= 128) return launch_bf16_mma<bf16_2560_2560_Hot64>;
    if (tokens <= 256) return bf16_2560_2560_launch_warp_projection<bf16_2560_2560_Prefill64>;
    // 160x192 fits one CTA wave through T576. Its next wave is slower;
    // the measured second favorable band starts after T896.
    if (tokens <= 576 || (tokens > 896 && tokens <= 1152))
        return bf16_2560_2560_launch_warp_projection<bf16_2560_2560_Prefill192>;
    if (tokens <= 2048) return bf16_2560_2560_launch_warp_projection<bf16_2560_2560_Prefill128>;
    return bf16_2560_2560_launch_warp_projection<bf16_2560_2560_LargeGrouped>;
}
#else
using bf16_2560_2560_S0 = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<4, 1, 2, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    2560>;
using bf16_2560_2560_S1 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 4, 64, 3>, 2560>;
using bf16_2560_2560_S2 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<32, 8, 4, 64, 2>, 2560>;
using bf16_2560_2560_S3 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<32, 24, 4, 64, 2>, 2560>;
using bf16_2560_2560_S4 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 32, 256, 16, 16, 3, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    2560>;
using bf16_2560_2560_S5 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 32, 64, 16, 8, 3, 1>, 2560>;
using bf16_2560_2560_S6 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<64, 32, 128, 32, 16, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    2560>;
using bf16_2560_2560_S7 = Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<128, 64, 64, 32, 32, 2, 2, Bf16MmaRaster::TokenFast, 1>, 2560>;
using bf16_2560_2560_S8 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, 2560>;
using bf16_2560_2560_S9 = Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<128, 64, 64, 64, 32, 2, 2, Bf16MmaRaster::RowFast, 1>, 2560>;

Bf16Launch select_bf16_n2560_k2560(std::int32_t tokens) {
    if (tokens <= 8) return launch_bf16_sliced_k_mma<bf16_2560_2560_S1>;
    if (tokens <= 32) return launch_bf16_sliced_k_mma<bf16_2560_2560_S2>;
    if (tokens <= 48) return launch_bf16_sliced_k_mma<bf16_2560_2560_S3>;
    if (tokens <= 64) return launch_bf16_mma<bf16_2560_2560_S4>;
    if (tokens <= 96) return launch_bf16_tma_mma<bf16_2560_2560_S5>;
    if (tokens <= 128) return launch_bf16_mma<bf16_2560_2560_S6>;
    if (tokens <= 512) return launch_bf16_tma_mma<bf16_2560_2560_S7>;
    if (tokens <= 2048) return launch_bf16_tma_mma<bf16_2560_2560_S8>;
    return launch_bf16_tma_mma<bf16_2560_2560_S9>;
}
#endif
#if NINFER_TARGET_SPARK
using bf16_2560_3072_Gemv =
    Bf16ScheduleInstance<Bf16KTailSchedule<Bf16A16GemvSchedule<
                             8, 4, 1, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                             Bf16PhaseOrder::Sequential, 1, 1, 4, 2>>,
                         3072>;
using bf16_2560_3072_Sliced =
    Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 16, 8, 64, 2>, 3072>;
using bf16_2560_3072_Medium =
    Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 32, 4, 64, 2>, 3072>;
using bf16_2560_3072_Hot128 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 32, 128, 16, 8, 3, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    3072>;
using bf16_2560_3072_HotTma =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 3, 2>, 3072>;
using bf16_2560_3072_Bulk = Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1, Bf16MmaRaster::Grouped, 12, 3>, 3072>;
using bf16_2560_3072_Wide = Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<160, 192, 64, 80, 48, 2, 1, Bf16MmaRaster::Grouped, 8>, 3072>;
using bf16_2560_3072_Large = Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<256, 128, 64, 128, 32, 2, 1, Bf16MmaRaster::Grouped, 6, 1>, 3072>;

void bf16_2560_3072_vector_store(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    launch_bf16_a16_tma_mma<bf16_2560_3072_Bulk>(
        bf16_a16_operands(x, w), LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), w.n},
        Bf16TmaVectorEpilogue{}, stream);
}

template <class Schedule>
void bf16_2560_3072_warp_store(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    launch_bf16_a16_tma_mma<Schedule>(bf16_a16_operands(x, w),
                                      LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), w.n},
                                      Bf16MmaWarpStoreEpilogue{}, stream);
}

Bf16Launch select_bf16_n2560_k3072(std::int32_t tokens) {
    if (tokens <= 16) return launch_bf16_sliced_k_mma<bf16_2560_3072_Sliced>;
    if (tokens <= 32) return launch_bf16_sliced_k_mma<bf16_2560_3072_Medium>;
    if (tokens <= 64) return launch_bf16_mma<bf16_2560_3072_Hot128>;
    if (tokens <= 128) return launch_bf16_tma_mma<bf16_2560_3072_HotTma>;
    if (tokens >= 4096) return bf16_2560_3072_warp_store<bf16_2560_3072_Large>;
    if ((tokens > 256 && tokens <= 576) || (tokens > 896 && tokens <= 1152))
        return bf16_2560_3072_warp_store<bf16_2560_3072_Wide>;
    return bf16_2560_3072_vector_store;
}
#endif
#if NINFER_TARGET_SPARK
template <class S, int Tag>
struct bf16_2560_4608_Bf16VisionMergerFc2Schedule : S {};

using bf16_2560_4608_Original0 = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<8, 1, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Streaming,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    4608>;
using bf16_2560_4608_Original1 = Bf16ScheduleInstance<
    Bf16A16SimtSchedule<1, 1, 1, 8, 4, 2, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>,
    4608>;
using bf16_2560_4608_Original2 =
    Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 4, 128, 3>, 4608>;
using bf16_2560_4608_Original4 = Bf16RowTailSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<48, 32, 192, 16, 16, 3, 1>, 4608>>;
using bf16_2560_4608_Original5 = Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<64, 32, 128, 16, 16, 3, 1, Bf16MmaRaster::TokenFast, 1, 18>, 4608>;
using bf16_2560_4608_S0 = bf16_2560_4608_Bf16VisionMergerFc2Schedule<bf16_2560_4608_Original0, 0>;
using bf16_2560_4608_S1 = bf16_2560_4608_Bf16VisionMergerFc2Schedule<bf16_2560_4608_Original1, 1>;
using bf16_2560_4608_S2 = bf16_2560_4608_Bf16VisionMergerFc2Schedule<bf16_2560_4608_Original2, 2>;
using bf16_2560_4608_S4 = bf16_2560_4608_Bf16VisionMergerFc2Schedule<bf16_2560_4608_Original4, 4>;
using bf16_2560_4608_S5 = bf16_2560_4608_Bf16VisionMergerFc2Schedule<bf16_2560_4608_Original5, 5>;
using bf16_2560_4608_Small = bf16_2560_4608_Bf16VisionMergerFc2Schedule<
    Bf16ScheduleInstance<
        Bf16A16MmaSchedule<32, 16, 128, 16, 8, 2, 2, Cache::cg, Cache::cg,
                           Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
        4608>,
    20>;
using bf16_2560_4608_Medium = bf16_2560_4608_Bf16VisionMergerFc2Schedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 3, 2>, 4608>, 21>;
using bf16_2560_4608_Transition = bf16_2560_4608_Bf16VisionMergerFc2Schedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 2, 2>, 4608>, 22>;
using bf16_2560_4608_Wide = bf16_2560_4608_Bf16VisionMergerFc2Schedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, 4608>, 23>;
using bf16_2560_4608_Large = bf16_2560_4608_Bf16VisionMergerFc2Schedule<
    Bf16ScheduleInstance<
        Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1, Bf16MmaRaster::Grouped, 12, 1>, 4608>,
    24>;
using bf16_2560_4608_Narrow = bf16_2560_4608_Bf16VisionMergerFc2Schedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 64, 64, 32, 32, 3, 1>, 4608>, 25>;
using bf16_2560_4608_ScalarWindow = bf16_2560_4608_Bf16VisionMergerFc2Schedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, 4608>, 9>;

template <class S>
void bf16_2560_4608_launch_vector_projection(const Tensor& x, const Weight& w, Tensor& out,
                                             cudaStream_t stream) {
    launch_bf16_a16_tma_mma<S>(bf16_a16_operands(x, w),
                               LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                               Bf16TmaVectorEpilogue{}, stream);
}

template <class S>
void bf16_2560_4608_launch_warp_projection(const Tensor& x, const Weight& w, Tensor& out,
                                           cudaStream_t stream) {
    launch_bf16_a16_tma_mma<S>(bf16_a16_operands(x, w),
                               LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                               Bf16MmaWarpStoreEpilogue{}, stream);
}

Bf16Launch select_bf16_n2560_k4608(std::int32_t tokens) {
    if (tokens > 32768) throw std::invalid_argument("bf16 linear: V must be in [1,32768]");
    if (tokens <= 8) return launch_bf16_sliced_k_mma<bf16_2560_4608_S2>;
    if (tokens <= 32) return launch_bf16_mma<bf16_2560_4608_Small>;
    if (tokens <= 64) return launch_bf16_tma_mma<bf16_2560_4608_S4>;
    if (tokens <= 96) return launch_bf16_tma_mma<bf16_2560_4608_S5>;
    if (tokens <= 128) return launch_bf16_tma_mma<bf16_2560_4608_Medium>;
    if (tokens <= 192) return bf16_2560_4608_launch_warp_projection<bf16_2560_4608_Transition>;
    // Keep the original two-token-tile interval: its matched warp-store control
    // did not show a stable gain across independent boundary measurements.
    if (tokens <= 256) return bf16_2560_4608_launch_vector_projection<bf16_2560_4608_Wide>;
    if (tokens > 256 && tokens <= 384)
        return bf16_2560_4608_launch_vector_projection<bf16_2560_4608_Narrow>;
    if (tokens > 2048 && tokens < 2112) return launch_bf16_tma_mma<bf16_2560_4608_ScalarWindow>;
    if ((tokens > 1984 && tokens <= 2048) || tokens >= 2112)
        return bf16_2560_4608_launch_warp_projection<bf16_2560_4608_Large>;
    return bf16_2560_4608_launch_warp_projection<bf16_2560_4608_Wide>;
}
#else
using bf16_2560_4608_S0 = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<8, 1, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Streaming,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    4608>;
using bf16_2560_4608_S1 = Bf16ScheduleInstance<
    Bf16A16SimtSchedule<1, 1, 1, 8, 4, 2, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>,
    4608>;
using bf16_2560_4608_S2 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 4, 128, 3>, 4608>;
using bf16_2560_4608_S3 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<64, 8, 4, 64, 2>, 4608>;
using bf16_2560_4608_S4 = Bf16RowTailSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<48, 32, 192, 16, 16, 3, 1>, 4608>>;
using bf16_2560_4608_S5 = Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<64, 32, 128, 16, 16, 3, 1, Bf16MmaRaster::TokenFast, 1, 18>, 4608>;
using bf16_2560_4608_S6 = Bf16RowTailSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<48, 64, 128, 16, 16, 3, 1>, 4608>>;
using bf16_2560_4608_S7 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 4, 1, Bf16MmaRaster::Grouped, 4>,
                         4608>;
using bf16_2560_4608_S8 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 64, 64, 32, 32, 3, 1>, 4608>;
using bf16_2560_4608_S9 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, 4608>;

Bf16Launch select_bf16_n2560_k4608(std::int32_t tokens) {
    if (tokens > 32768) throw std::invalid_argument("bf16 linear: V must be in [1,32768]");
    if (tokens <= 8) return launch_bf16_sliced_k_mma<bf16_2560_4608_S2>;
    if (tokens <= 24) return launch_bf16_sliced_k_mma<bf16_2560_4608_S3>;
    if (tokens <= 64) return launch_bf16_tma_mma<bf16_2560_4608_S4>;
    if (tokens <= 96) return launch_bf16_tma_mma<bf16_2560_4608_S5>;
    if (tokens <= 128) return launch_bf16_tma_mma<bf16_2560_4608_S6>;
    if (tokens <= 256) return launch_bf16_tma_mma<bf16_2560_4608_S7>;
    if (tokens <= 512) return launch_bf16_tma_mma<bf16_2560_4608_S8>;
    return launch_bf16_tma_mma<bf16_2560_4608_S9>;
}
#endif
#if NINFER_TARGET_SPARK
using bf16_2560_6144_Gemv = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<2, 1, 1, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    6144>;
using bf16_2560_6144_Sliced =
    Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 16, 8, 64, 2>, 6144>;
using bf16_2560_6144_HotMma = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 32, 256, 16, 8, 3, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    6144>;
using bf16_2560_6144_HotTma =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 32, 128, 16, 16, 2, 2>, 6144>;
using bf16_2560_6144_Prefill128 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, 6144>;
using bf16_2560_6144_Prefill192 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<160, 192, 64, 80, 48, 2, 1>, 6144>;
using bf16_2560_6144_Large128 = Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1, Bf16MmaRaster::Grouped, 12, 3>, 6144>;
using bf16_2560_6144_Large192 = Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<160, 192, 64, 80, 48, 2, 1, Bf16MmaRaster::Grouped, 8>, 6144>;

template <class S>
void bf16_2560_6144_launch_warp_projection(const Tensor& x, const Weight& w, Tensor& out,
                                           cudaStream_t stream) {
    launch_bf16_a16_tma_mma<S>(bf16_a16_operands(x, w),
                               LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                               Bf16MmaWarpStoreEpilogue{}, stream);
}

void bf16_2560_6144_launch_vector_projection(const Tensor& x, const Weight& w, Tensor& out,
                                             cudaStream_t stream) {
    launch_bf16_a16_tma_mma<bf16_2560_6144_Large128>(
        bf16_a16_operands(x, w), LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
        Bf16TmaVectorEpilogue{}, stream);
}

Bf16Launch select_bf16_n2560_k6144(std::int32_t tokens) {
    if (tokens <= 16) return launch_bf16_sliced_k_mma<bf16_2560_6144_Sliced>;
    if (tokens <= 96) return launch_bf16_mma<bf16_2560_6144_HotMma>;
    if (tokens <= 128) return launch_bf16_tma_mma<bf16_2560_6144_HotTma>;
    // Both prefill tiles reside at one CTA/SM on this 48-SM GB10. Include the
    // last partial CTA wave when comparing padded work; use 64-bit host arithmetic
    // throughout the positive token domain. The measured midrange favors the
    // larger tile, while grouped traversal bounds the large-T cache working set.
    const auto t        = static_cast<std::int64_t>(tokens);
    const auto waves128 = (20 * ((t + 127) / 128) + 47) / 48;
    const auto waves192 = (16 * ((t + 191) / 192) + 47) / 48;
    const bool wide =
        waves192 * (160 * 192) < waves128 * (128 * 128) || (tokens > 1344 && tokens <= 1920);
    if (wide)
        return tokens <= 2112 ? bf16_2560_6144_launch_warp_projection<bf16_2560_6144_Prefill192>
                              : bf16_2560_6144_launch_warp_projection<bf16_2560_6144_Large192>;
    return tokens <= 1920 ? bf16_2560_6144_launch_warp_projection<bf16_2560_6144_Prefill128>
                          : bf16_2560_6144_launch_vector_projection;
}
#else
using bf16_2560_6144_S0 = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<2, 1, 1, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    6144>;
using bf16_2560_6144_S1 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 16, 8, 64, 2>, 6144>;
using bf16_2560_6144_S2 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<32, 8, 8, 64, 2>, 6144>;
using bf16_2560_6144_S3 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<32, 16, 4, 64, 2>, 6144>;
using bf16_2560_6144_S4 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 32, 256, 16, 8, 3, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    6144>;
using bf16_2560_6144_S5 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 32, 128, 32, 16, 2, 2>, 6144>;
using bf16_2560_6144_S6 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 32, 128, 16, 16, 2, 2>, 6144>;
using bf16_2560_6144_S7 = Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<128, 64, 64, 32, 32, 2, 1, Bf16MmaRaster::Grouped, 4>, 6144>;
using bf16_2560_6144_S8 = Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>;

Bf16Launch select_bf16_n2560_k6144(std::int32_t tokens) {
    if (tokens <= 8) return launch_bf16_sliced_k_mma<bf16_2560_6144_S1>;
    if (tokens <= 16) return launch_bf16_sliced_k_mma<bf16_2560_6144_S2>;
    if (tokens <= 32) return launch_bf16_sliced_k_mma<bf16_2560_6144_S3>;
    if (tokens <= 64) return launch_bf16_mma<bf16_2560_6144_S4>;
    if (tokens <= 96) return launch_bf16_tma_mma<bf16_2560_6144_S5>;
    if (tokens <= 128) return launch_bf16_tma_mma<bf16_2560_6144_S6>;
    if (tokens <= 512) return launch_bf16_tma_mma<bf16_2560_6144_S7>;
    return launch_bf16_tma_mma<bf16_2560_6144_S8>;
}
#endif
#if NINFER_TARGET_SPARK
template <class Base>
struct bf16_3456_1152_Bf16VisionQkvSchedule : Base {};
template <class Base>
using bf16_3456_1152_Qkv   = bf16_3456_1152_Bf16VisionQkvSchedule<Bf16ScheduleInstance<Base, 1152>>;
using bf16_3456_1152_Tiny  = bf16_3456_1152_Qkv<Bf16A16SlicedKMmaSchedule<16, 8, 6, 64, 2>>;
using bf16_3456_1152_Small = bf16_3456_1152_Qkv<
    Bf16A16MmaSchedule<32, 16, 128, 16, 8, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>>;
using bf16_3456_1152_Hot    = bf16_3456_1152_Qkv<Bf16A16TmaMmaSchedule<64, 32, 64, 16, 16, 3, 2>>;
using bf16_3456_1152_Wide96 = bf16_3456_1152_Qkv<Bf16A16TmaMmaSchedule<96, 128, 64, 32, 32, 3, 1>>;
using bf16_3456_1152_Wide144 =
    bf16_3456_1152_Qkv<Bf16A16TmaMmaSchedule<144, 128, 64, 48, 32, 2, 1>>;
using bf16_3456_1152_Wide192 =
    bf16_3456_1152_Qkv<Bf16A16TmaMmaSchedule<192, 128, 64, 64, 32, 2, 1>>;
using bf16_3456_1152_Large =
    bf16_3456_1152_Qkv<Bf16A16TmaMmaSchedule<192, 128, 64, 64, 32, 2, 1, Bf16MmaRaster::RowFast>>;

template <class Schedule>
void bf16_3456_1152_launch_vector(const Tensor& x, const Weight& w, Tensor& out,
                                  cudaStream_t stream) {
    launch_bf16_a16_tma_mma<Schedule>(bf16_a16_operands(x, w),
                                      LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                                      Bf16TmaVectorEpilogue{}, stream);
}

template <class S>
void bf16_3456_1152_launch_warp_projection(const Tensor& x, const Weight& w, Tensor& out,
                                           cudaStream_t stream) {
    launch_bf16_a16_tma_mma<S>(bf16_a16_operands(x, w),
                               LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                               Bf16MmaWarpStoreEpilogue{}, stream);
}

Bf16Launch select_bf16_n3456_k1152(std::int32_t tokens) {
    if (tokens > 131072 || tokens % 4 != 0)
        throw std::invalid_argument("bf16 linear: P must be a multiple of 4 in [4,131072]");
    if (tokens <= 64) return launch_bf16_mma<bf16_3456_1152_Small>;
    if (tokens <= 96) return launch_bf16_tma_mma<bf16_3456_1152_Hot>;
    if (tokens <= 128) return bf16_3456_1152_launch_vector<bf16_3456_1152_Wide96>;
    if (tokens > 4096) return bf16_3456_1152_launch_warp_projection<bf16_3456_1152_Large>;
    // Compare full 48-SM waves; retain the deeper R96 pipeline when it ties R144.
    const auto tiles   = (static_cast<std::int64_t>(tokens) + 127) / 128;
    const auto work96  = 96 * ((36 * tiles + 47) / 48);
    const auto work144 = 144 * ((24 * tiles + 47) / 48);
    const auto work192 = 192 * ((18 * tiles + 47) / 48);
    if (work192 <= work96 && work192 <= work144)
        return bf16_3456_1152_launch_vector<bf16_3456_1152_Wide192>;
    if (work144 < work96) return bf16_3456_1152_launch_warp_projection<bf16_3456_1152_Wide144>;
    // The fragment store also covers the former scalar window after T128.
    return bf16_3456_1152_launch_warp_projection<bf16_3456_1152_Wide96>;
}
#else
using bf16_3456_1152_S0 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 6, 64, 2>, 1152>;
using bf16_3456_1152_S1 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 16, 128, 16, 8, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    1152>;
using bf16_3456_1152_S2 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 32, 64, 16, 16, 3, 2>, 1152>;
using bf16_3456_1152_S3 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 3, 2>, 1152>;
using bf16_3456_1152_S4 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<96, 64, 64, 48, 32, 2, 2>, 1152>;
using bf16_3456_1152_S5 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<96, 128, 64, 32, 32, 3, 1>, 1152>;
using bf16_3456_1152_S6 = Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 2, 2, Bf16MmaRaster::TokenFast, 1, 6>, 1152>;

Bf16Launch select_bf16_n3456_k1152(std::int32_t tokens) {
    if (tokens > 131072 || tokens % 4 != 0)
        throw std::invalid_argument("bf16 linear: P must be a multiple of 4 in [4,131072]");
    if (tokens <= 16) return launch_bf16_mma<bf16_3456_1152_S1>;
    if (tokens <= 96) return launch_bf16_tma_mma<bf16_3456_1152_S2>;
    if (tokens <= 128) return launch_bf16_tma_mma<bf16_3456_1152_S3>;
    if (tokens <= 256) return launch_bf16_tma_mma<bf16_3456_1152_S4>;
    if (tokens <= 512) return launch_bf16_tma_mma<bf16_3456_1152_S5>;
    if (tokens <= 1024) return launch_bf16_tma_mma<bf16_3456_1152_S6>;
    return launch_bf16_tma_mma<bf16_3456_1152_S4>;
}
#endif
#if NINFER_TARGET_SPARK
template <class Base>
struct bf16_4096_128_Bf16N4096K128Schedule : Base {};
template <class Schedule>
using bf16_4096_128_Static = Bf16ScheduleInstance<Schedule, 128>;
using bf16_4096_128_Small  = bf16_4096_128_Static<
    Bf16A16MmaSchedule<64, 32, 64, 16, 16, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>>;
using bf16_4096_128_Medium = bf16_4096_128_Bf16N4096K128Schedule<
    bf16_4096_128_Static<Bf16A16TmaMmaSchedule<128, 64, 64, 32, 32, 2, 2>>>;
using bf16_4096_128_Bulk = bf16_4096_128_Bf16N4096K128Schedule<bf16_4096_128_Static<
    Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 2, 2, Bf16MmaRaster::Grouped, 8, 3>>>;

template <class Schedule>
void bf16_4096_128_vector_store(const Tensor& x, const Weight& weight, Tensor& out,
                                cudaStream_t stream) {
    launch_bf16_a16_tma_mma<Schedule>(
        bf16_a16_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, Bf16TmaVectorEpilogue{},
        stream);
}

Bf16Launch select_bf16_n4096_k128(std::int32_t tokens) {
    if (tokens <= 128) return launch_bf16_mma<bf16_4096_128_Small>;
    if (tokens < 4096) return bf16_4096_128_vector_store<bf16_4096_128_Medium>;
    return bf16_4096_128_vector_store<bf16_4096_128_Bulk>;
}
#endif
#if NINFER_TARGET_SPARK
template <class Schedule>
using bf16_4096_1024_Static = Bf16ScheduleInstance<Schedule, 1024>;
using bf16_4096_1024_Gemv   = bf16_4096_1024_Static<
    Bf16A16GemvSchedule<4, 1, 1, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>>;
using bf16_4096_1024_Short  = bf16_4096_1024_Static<Bf16A16SlicedKMmaSchedule<16, 8, 4, 64, 2>>;
using bf16_4096_1024_Small  = bf16_4096_1024_Static<Bf16A16SlicedKMmaSchedule<16, 16, 4, 64, 2>>;
using bf16_4096_1024_Medium = bf16_4096_1024_Static<
    Bf16A16MmaSchedule<64, 32, 64, 16, 16, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>>;
using bf16_4096_1024_Large =
    bf16_4096_1024_Static<Bf16A16TmaMmaSchedule<128, 64, 64, 32, 32, 2, 1>>;
using bf16_4096_1024_Bulk =
    bf16_4096_1024_Static<Bf16A16TmaMmaSchedule<128, 128, 64, 32, 32, 3, 1>>;
inline constexpr LinearShapeBand<Bf16Launch> bf16_bands_n4096_k1024[] = {
    {8, launch_bf16_sliced_k_mma<bf16_4096_1024_Short>},
    {16, launch_bf16_sliced_k_mma<bf16_4096_1024_Small>},
    {128, launch_bf16_mma<bf16_4096_1024_Medium>},
    {256, launch_bf16_tma_mma<bf16_4096_1024_Large>},
    {0, launch_bf16_tma_mma<bf16_4096_1024_Bulk>},
};
#endif
#if NINFER_TARGET_SPARK
template <class S, int Tag>
struct bf16_4304_1152_Bf16VisionFc1Schedule : S {};
template <class S, int Tag>
using bf16_4304_1152_Fc1 =
    bf16_4304_1152_Bf16VisionFc1Schedule<Bf16RowTailSchedule<Bf16ScheduleInstance<S, 1152>>, Tag>;
using bf16_4304_1152_Small = bf16_4304_1152_Fc1<
    Bf16A16MmaSchedule<32, 16, 128, 16, 8, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    0>;
using bf16_4304_1152_Hot = bf16_4304_1152_Fc1<Bf16A16TmaMmaSchedule<64, 32, 64, 32, 16, 3, 2>, 1>;
using bf16_4304_1152_Medium =
    bf16_4304_1152_Fc1<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 3, 2>, 2>;
using bf16_4304_1152_QuarterTail =
    bf16_4304_1152_Fc1<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, 4>;
using bf16_4304_1152_Wide128 =
    bf16_4304_1152_Fc1<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, 10>;
using bf16_4304_1152_Wide192 =
    bf16_4304_1152_Fc1<Bf16A16TmaMmaSchedule<192, 128, 64, 64, 32, 2, 1>, 11>;
using bf16_4304_1152_Large192 =
    bf16_4304_1152_Fc1<Bf16A16TmaMmaSchedule<192, 128, 64, 64, 32, 2, 1, Bf16MmaRaster::RowFast>,
                       12>;

template <class Schedule>
void bf16_4304_1152_launch_vector(const Tensor& x, const Weight& w, Tensor& out,
                                  cudaStream_t stream) {
    launch_bf16_a16_tma_mma<Schedule>(bf16_a16_operands(x, w),
                                      LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                                      Bf16TmaRowVectorEpilogue{}, stream);
}

Bf16Launch select_bf16_n4304_k1152(std::int32_t tokens) {
    if (tokens > 131072 || tokens % 4 != 0)
        throw std::invalid_argument("bf16 linear: P must be a multiple of 4 in [4,131072]");
    if (tokens <= 64) return launch_bf16_mma<bf16_4304_1152_Small>;
    if (tokens <= 128) return launch_bf16_tma_mma<bf16_4304_1152_Hot>;
    if (tokens <= 256) return launch_bf16_tma_mma<bf16_4304_1152_Medium>;
    if (tokens <= 320) return launch_bf16_tma_mma<bf16_4304_1152_QuarterTail>;
    if (tokens <= 384) return bf16_4304_1152_launch_vector<bf16_4304_1152_Wide128>;
    if (tokens > 4096) return bf16_4304_1152_launch_vector<bf16_4304_1152_Large192>;
    const auto tiles   = (static_cast<std::int64_t>(tokens) + 127) / 128;
    const auto work128 = 128 * ((34 * tiles + 47) / 48);
    const auto work192 = 192 * ((23 * tiles + 47) / 48);
    if (work192 <= work128) return bf16_4304_1152_launch_vector<bf16_4304_1152_Wide192>;
    return bf16_4304_1152_launch_vector<bf16_4304_1152_Wide128>;
}
#else
using bf16_4304_1152_S0 = Bf16RowTailSchedule<Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 16, 128, 16, 8, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    1152>>;
using bf16_4304_1152_S1 = Bf16RowTailSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 32, 64, 32, 16, 3, 2>, 1152>>;
using bf16_4304_1152_S2 = Bf16RowTailSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 3, 2>, 1152>>;
using bf16_4304_1152_S3 = Bf16RowTailSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 2, 2>, 1152>>;
using bf16_4304_1152_S4 = Bf16RowTailSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, 1152>>;
using bf16_4304_1152_S5 = Bf16RowTailSchedule<Bf16A16TmaMmaSchedule<96, 64, 64, 48, 32, 2, 2>>;
using bf16_4304_1152_S6 = Bf16RowTailSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 128, 64, 64, 32, 2, 2>, 1152>>;

Bf16Launch select_bf16_n4304_k1152(std::int32_t tokens) {
    if (tokens > 131072 || tokens % 4 != 0)
        throw std::invalid_argument("bf16 linear: P must be a multiple of 4 in [4,131072]");
    if (tokens <= 32) return launch_bf16_mma<bf16_4304_1152_S0>;
    if (tokens <= 96) return launch_bf16_tma_mma<bf16_4304_1152_S1>;
    if (tokens <= 128) return launch_bf16_tma_mma<bf16_4304_1152_S2>;
    if (tokens <= 256) return launch_bf16_tma_mma<bf16_4304_1152_S3>;
    if (tokens <= 512) return launch_bf16_tma_mma<bf16_4304_1152_S4>;
    if (tokens <= 1024) return launch_bf16_tma_mma<bf16_4304_1152_S2>;
    if (tokens <= 2048) return launch_bf16_tma_mma<bf16_4304_1152_S5>;
    return launch_bf16_tma_mma<bf16_4304_1152_S6>;
}
#endif
#if NINFER_TARGET_SPARK
template <class S, int Tag>
struct bf16_4608_4608_Bf16VisionMergerFc1Schedule : S {};

using bf16_4608_4608_Original0 = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<1, 1, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    4608>;
using bf16_4608_4608_Original1 = Bf16KTailSchedule<Bf16ScheduleInstance<
    Bf16A16SimtSchedule<8, 1, 2, 8, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>,
    4608>>;
using bf16_4608_4608_Original2 =
    Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 4, 64, 2>, 4608>;
using bf16_4608_4608_Original3 =
    Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 4, 128, 2>, 4608>;
using bf16_4608_4608_Original4 =
    Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<32, 8, 4, 64, 2>, 4608>;
using bf16_4608_4608_Original5 =
    Bf16A16MmaSchedule<32, 16, 256, 16, 8, 3, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>;
using bf16_4608_4608_Original6 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 32, 128, 16, 16, 3, 1>, 4608>;
using bf16_4608_4608_Original7 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<96, 32, 128, 16, 16, 3, 1>, 4608>;
using bf16_4608_4608_Original8 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 64, 128, 32, 16, 3, 1>, 4608>;
using bf16_4608_4608_S0 = bf16_4608_4608_Bf16VisionMergerFc1Schedule<bf16_4608_4608_Original0, 0>;
using bf16_4608_4608_S1 = bf16_4608_4608_Bf16VisionMergerFc1Schedule<bf16_4608_4608_Original1, 1>;
using bf16_4608_4608_S2 = bf16_4608_4608_Bf16VisionMergerFc1Schedule<bf16_4608_4608_Original2, 2>;
using bf16_4608_4608_S3 = bf16_4608_4608_Bf16VisionMergerFc1Schedule<bf16_4608_4608_Original3, 3>;
using bf16_4608_4608_S4 = bf16_4608_4608_Bf16VisionMergerFc1Schedule<bf16_4608_4608_Original4, 4>;
using bf16_4608_4608_S5 = bf16_4608_4608_Bf16VisionMergerFc1Schedule<bf16_4608_4608_Original5, 5>;
using bf16_4608_4608_S6 = bf16_4608_4608_Bf16VisionMergerFc1Schedule<bf16_4608_4608_Original6, 6>;
using bf16_4608_4608_S7 = bf16_4608_4608_Bf16VisionMergerFc1Schedule<bf16_4608_4608_Original7, 7>;
using bf16_4608_4608_S8 = bf16_4608_4608_Bf16VisionMergerFc1Schedule<bf16_4608_4608_Original8, 8>;
using bf16_4608_4608_Small = bf16_4608_4608_Bf16VisionMergerFc1Schedule<
    Bf16ScheduleInstance<
        Bf16A16MmaSchedule<32, 16, 128, 16, 8, 2, 2, Cache::cg, Cache::cg,
                           Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
        4608>,
    20>;
using bf16_4608_4608_Medium = bf16_4608_4608_Bf16VisionMergerFc1Schedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<192, 128, 64, 64, 32, 2, 1>, 4608>, 21>;
using bf16_4608_4608_Wide = bf16_4608_4608_Bf16VisionMergerFc1Schedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, 4608>, 22>;
using bf16_4608_4608_Large = bf16_4608_4608_Bf16VisionMergerFc1Schedule<
    Bf16ScheduleInstance<
        Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1, Bf16MmaRaster::Grouped, 8, 3>, 4608>,
    23>;

template <class S>
void bf16_4608_4608_launch_vector_projection(const Tensor& x, const Weight& w, Tensor& out,
                                             cudaStream_t stream) {
    launch_bf16_a16_tma_mma<S>(bf16_a16_operands(x, w),
                               LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                               Bf16TmaVectorEpilogue{}, stream);
}

Bf16Launch select_bf16_n4608_k4608(std::int32_t tokens) {
    if (tokens > 32768) throw std::invalid_argument("bf16 linear: V must be in [1,32768]");
    if (tokens <= 8) return launch_bf16_sliced_k_mma<bf16_4608_4608_S4>;
    if (tokens <= 16) return launch_bf16_mma<bf16_4608_4608_Small>;
    if (tokens <= 32) return launch_bf16_mma<bf16_4608_4608_S5>;
    if (tokens <= 64) return launch_bf16_tma_mma<bf16_4608_4608_S6>;
    if (tokens <= 96) return launch_bf16_tma_mma<bf16_4608_4608_S7>;
    if (tokens <= 128) return launch_bf16_tma_mma<bf16_4608_4608_S8>;
    if (tokens <= 256) return bf16_4608_4608_launch_vector_projection<bf16_4608_4608_Medium>;
    if (tokens <= 2112) return bf16_4608_4608_launch_vector_projection<bf16_4608_4608_Wide>;
    return bf16_4608_4608_launch_vector_projection<bf16_4608_4608_Large>;
}
#else
using bf16_4608_4608_S0 = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<1, 1, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    4608>;
using bf16_4608_4608_S1 = Bf16KTailSchedule<Bf16ScheduleInstance<
    Bf16A16SimtSchedule<8, 1, 2, 8, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>,
    4608>>;
using bf16_4608_4608_S2 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 4, 64, 2>, 4608>;
using bf16_4608_4608_S3 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 4, 128, 2>, 4608>;
using bf16_4608_4608_S4 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<32, 8, 4, 64, 2>, 4608>;
using bf16_4608_4608_S5 =
    Bf16A16MmaSchedule<32, 16, 256, 16, 8, 3, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>;
using bf16_4608_4608_S6 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 32, 128, 16, 16, 3, 1>, 4608>;
using bf16_4608_4608_S7 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<96, 32, 128, 16, 16, 3, 1>, 4608>;
using bf16_4608_4608_S8 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 64, 128, 32, 16, 3, 1>, 4608>;
using bf16_4608_4608_S9 = Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<128, 64, 64, 32, 32, 4, 1, Bf16MmaRaster::Grouped, 4>, 4608>;
using bf16_4608_4608_S10 = Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>;
using bf16_4608_4608_S11 = Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<96, 64, 64, 48, 32, 2, 2, Bf16MmaRaster::TokenFast, 1, 9>, 4608>;

Bf16Launch select_bf16_n4608_k4608(std::int32_t tokens) {
    if (tokens > 32768) throw std::invalid_argument("bf16 linear: V must be in [1,32768]");
    if (tokens <= 16) return launch_bf16_sliced_k_mma<bf16_4608_4608_S4>;
    if (tokens <= 32) return launch_bf16_mma<bf16_4608_4608_S5>;
    if (tokens <= 64) return launch_bf16_tma_mma<bf16_4608_4608_S6>;
    if (tokens <= 96) return launch_bf16_tma_mma<bf16_4608_4608_S7>;
    if (tokens <= 128) return launch_bf16_tma_mma<bf16_4608_4608_S8>;
    if (tokens <= 256) return launch_bf16_tma_mma<bf16_4608_4608_S9>;
    if (tokens <= 512) return launch_bf16_tma_mma<bf16_4608_4608_S10>;
    return launch_bf16_tma_mma<bf16_4608_4608_S11>;
}
#endif
using bf16_5120_6144_Gemv =
    Bf16A16GemvSchedule<8, 2, 2, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::RowSwizzled, 1, 2, 1, 1>;
using bf16_5120_6144_C2 =
    Bf16A16SimtSchedule<4, 1, 4, 8, 1, 4, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 2, 1, 2>;
using bf16_5120_6144_C4 =
    Bf16A16SimtSchedule<4, 1, 2, 8, 1, 4, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 2, 1, 2>;
inline constexpr LinearShapeBand<Bf16Launch> bf16_bands_n5120_k6144[] = {
    {32, launch_bf16_sliced_k_mma<Bf16ScheduleInstance<Bf16A16SlicedR32T16W4, 6144>>},
    {64, launch_bf16_mma<Bf16ScheduleInstance<Bf16A16MmaR32T32K192S2, 6144>>},
    {128, launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T64K128S2, 6144>>},
    {192, launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T64K64S3, 6144>>},
    {0, launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T128K64S2, 6144>>},
};
#if NINFER_TARGET_SPARK
template <class Base>
struct bf16_7296_2560_N7296K2560 : Base {};
template <class Base>
using bf16_7296_2560_Schedule = bf16_7296_2560_N7296K2560<Bf16ScheduleInstance<Base, 2560>>;
using bf16_7296_2560_Vector   = bf16_7296_2560_Schedule<
    Bf16A16GemvSchedule<4, 2, 1, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>>;
using bf16_7296_2560_Sliced = bf16_7296_2560_Schedule<Bf16A16SlicedKMmaSchedule<16, 8, 4, 128, 2>>;
template <int Stages>
using bf16_7296_2560_Small = bf16_7296_2560_Schedule<
    Bf16A16MmaSchedule<32, 32, 128, 16, 8, Stages, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>>;
using bf16_7296_2560_Bulk = bf16_7296_2560_Schedule<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3>>;
using bf16_7296_2560_Wide = bf16_7296_2560_Schedule<Bf16A16TmaMmaSchedule<128, 256, 64, 64, 64, 2>>;

template <class S>
void bf16_7296_2560_warp_store(const Tensor& x, const Weight& weight, Tensor& out,
                               cudaStream_t stream) {
    launch_bf16_a16_tma_mma<S>(bf16_a16_operands(x, weight),
                               LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n},
                               Bf16MmaWarpStoreEpilogue{}, stream);
}

inline constexpr LinearShapeBand<Bf16Launch> bf16_bands_n7296_k2560[] = {
    {8, launch_bf16_sliced_k_mma<bf16_7296_2560_Sliced>},
    {64, launch_bf16_mma<bf16_7296_2560_Small<3>>},
    {96, launch_bf16_mma<bf16_7296_2560_Small<2>>},
    {128, launch_bf16_mma<bf16_7296_2560_Small<3>>},
    {512, bf16_7296_2560_warp_store<bf16_7296_2560_Bulk>},
    {1024, bf16_7296_2560_warp_store<bf16_7296_2560_Wide>},
    {0, bf16_7296_2560_warp_store<bf16_7296_2560_Bulk>},
};
#endif
#if NINFER_TARGET_SPARK
// Keep each original schedule and K-tail policy local to this shape.
template <class Base>
struct bf16_10240_320_Bf16HcUpSchedule : Base {};

using bf16_10240_320_Original0 = Bf16KTailSchedule<Bf16ScheduleInstance<
    Bf16A16GemvSchedule<2, 1, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    320>>;
using bf16_10240_320_Original1 =
    Bf16A16MmaSchedule<32, 8, 64, 16, 8, 3, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>;
using bf16_10240_320_Original2 =
    Bf16A16MmaSchedule<64, 16, 64, 16, 8, 3, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>;
using bf16_10240_320_Original3 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 32, 64, 16, 16, 3, 2>, 320>;
using bf16_10240_320_S0  = bf16_10240_320_Bf16HcUpSchedule<bf16_10240_320_Original0>;
using bf16_10240_320_S1  = bf16_10240_320_Bf16HcUpSchedule<bf16_10240_320_Original1>;
using bf16_10240_320_S2  = bf16_10240_320_Bf16HcUpSchedule<bf16_10240_320_Original2>;
using bf16_10240_320_S3  = bf16_10240_320_Bf16HcUpSchedule<bf16_10240_320_Original3>;
using bf16_10240_320_Hot = bf16_10240_320_Bf16HcUpSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 32, 64, 16, 16, 2, 2>, 320>>;
using bf16_10240_320_Prefill64 = bf16_10240_320_Bf16HcUpSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 64, 64, 32, 32, 2, 2>, 320>>;
using bf16_10240_320_Prefill128 = bf16_10240_320_Bf16HcUpSchedule<Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 2, 2, Bf16MmaRaster::Grouped, 8, 3>, 320>>;

template <class Schedule>
void bf16_10240_320_launch_vector(const Tensor& x, const Weight& w, Tensor& out,
                                  cudaStream_t stream) {
    launch_bf16_a16_tma_mma<Schedule>(bf16_a16_operands(x, w),
                                      LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                                      Bf16TmaVectorEpilogue{}, stream);
}

template <class S>
void bf16_10240_320_launch_hot_warp(const Tensor& x, const Weight& w, Tensor& out,
                                    cudaStream_t stream) {
    static_assert(!bf16_predicated_rows<S>);
    launch_bf16_a16_tma_mma<S>(bf16_a16_operands(x, w),
                               LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                               Bf16MmaWarpStoreEpilogue{}, stream);
}

Bf16Launch select_bf16_n10240_k320(std::int32_t tokens) {
    if (tokens <= 16) return launch_bf16_mma<bf16_10240_320_S1>;
    if (tokens <= 48) return launch_bf16_mma<bf16_10240_320_S2>;
    if (tokens <= 64) return bf16_10240_320_launch_hot_warp<bf16_10240_320_S3>;
    if (tokens <= 128) return bf16_10240_320_launch_hot_warp<bf16_10240_320_Hot>;
    // The wider token tile loses on odd 64-token tails in the measured low-T band.
    const auto token_tiles64 = (static_cast<std::int64_t>(tokens) + 63) / 64;
    if (tokens <= 448 || (tokens <= 896 && token_tiles64 % 2 != 0))
        return bf16_10240_320_launch_vector<bf16_10240_320_Prefill64>;
    return bf16_10240_320_launch_vector<bf16_10240_320_Prefill128>;
}
#else
using bf16_10240_320_S0 = Bf16KTailSchedule<Bf16ScheduleInstance<
    Bf16A16GemvSchedule<2, 1, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    320>>;
using bf16_10240_320_S1 =
    Bf16A16MmaSchedule<32, 8, 64, 16, 8, 3, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>;
using bf16_10240_320_S2 =
    Bf16A16MmaSchedule<64, 16, 64, 16, 8, 3, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>;
using bf16_10240_320_S3 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 32, 64, 16, 16, 3, 2>, 320>;
using bf16_10240_320_S4 =
    Bf16A16MmaSchedule<64, 64, 64, 16, 16, 3, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>;
using bf16_10240_320_S5 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 2, 3, Bf16MmaRaster::Grouped, 8>,
                         320>;

Bf16Launch select_bf16_n10240_k320(std::int32_t tokens) {
    if (tokens <= 16) return launch_bf16_mma<bf16_10240_320_S1>;
    if (tokens <= 48) return launch_bf16_mma<bf16_10240_320_S2>;
    if (tokens <= 64) return launch_bf16_tma_mma<bf16_10240_320_S3>;
    if (tokens <= 128) return launch_bf16_mma<bf16_10240_320_S4>;
    return launch_bf16_tma_mma<bf16_10240_320_S5>;
}
#endif
#if NINFER_TARGET_SPARK
template <class Base>
struct bf16_12800_2560_Bf16PleKvSchedule : Base {};

using bf16_12800_2560_S0 = bf16_12800_2560_Bf16PleKvSchedule<Bf16ScheduleInstance<
    Bf16A16GemvSchedule<2, 1, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    2560>>;
using bf16_12800_2560_S1 = bf16_12800_2560_Bf16PleKvSchedule<Bf16ScheduleInstance<
    Bf16A16MmaSchedule<64, 8, 128, 16, 8, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    2560>>;
using bf16_12800_2560_S2 = bf16_12800_2560_Bf16PleKvSchedule<Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 16, 128, 16, 8, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    2560>>;
using bf16_12800_2560_S3 = bf16_12800_2560_Bf16PleKvSchedule<Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 32, 128, 16, 16, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    2560>>;
using bf16_12800_2560_S4 = bf16_12800_2560_Bf16PleKvSchedule<
    Bf16A16MmaSchedule<64, 16, 128, 16, 8, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>>;
using bf16_12800_2560_S5 = bf16_12800_2560_Bf16PleKvSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 64, 128, 32, 32, 2, 1>, 2560>>;
using bf16_12800_2560_S6 = bf16_12800_2560_Bf16PleKvSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 32, 64, 32, 16, 3, 1>, 2560>>;
using bf16_12800_2560_S8 = bf16_12800_2560_Bf16PleKvSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 64, 64, 32, 32, 3, 1>, 2560>>;
using bf16_12800_2560_S9 = bf16_12800_2560_Bf16PleKvSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, 2560>>;
using bf16_12800_2560_Hot = bf16_12800_2560_Bf16PleKvSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 32, 64, 16, 16, 3, 1>, 2560>>;
using bf16_12800_2560_PrefillVector = bf16_12800_2560_Bf16PleKvSchedule<Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1, Bf16MmaRaster::TokenFast, 1, 3>, 2560>>;
using bf16_12800_2560_WarpLarge     = bf16_12800_2560_Bf16PleKvSchedule<Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<256, 128, 64, 128, 32, 2, 1, Bf16MmaRaster::Grouped, 5, 1>, 2560>>;

void bf16_12800_2560_launch_prefill_vector(const Tensor& x, const Weight& w, Tensor& out,
                                           cudaStream_t stream) {
    launch_bf16_a16_tma_mma<bf16_12800_2560_PrefillVector>(
        bf16_a16_operands(x, w), LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
        Bf16TmaVectorEpilogue{}, stream);
}

void bf16_12800_2560_launch_warp_large(const Tensor& x, const Weight& w, Tensor& out,
                                       cudaStream_t stream) {
    launch_bf16_a16_tma_mma<bf16_12800_2560_WarpLarge>(
        bf16_a16_operands(x, w), LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
        Bf16MmaWarpStoreEpilogue{}, stream);
}

inline constexpr LinearShapeBand<Bf16Launch> bf16_bands_n12800_k2560[] = {
    // Late wave/cache controls favor the old identity path through T4032.
    {8, launch_bf16_mma<bf16_12800_2560_S1>},        {16, launch_bf16_mma<bf16_12800_2560_S2>},
    {32, launch_bf16_mma<bf16_12800_2560_S3>},       {48, launch_bf16_mma<bf16_12800_2560_S4>},
    {64, launch_bf16_tma_mma<bf16_12800_2560_S5>},   {96, launch_bf16_tma_mma<bf16_12800_2560_S6>},
    {128, launch_bf16_tma_mma<bf16_12800_2560_Hot>}, {384, launch_bf16_tma_mma<bf16_12800_2560_S8>},
    {512, launch_bf16_tma_mma<bf16_12800_2560_S9>},  {3840, bf16_12800_2560_launch_prefill_vector},
    {4032, launch_bf16_tma_mma<bf16_12800_2560_S9>}, {0, bf16_12800_2560_launch_warp_large},
};
#else
using bf16_12800_2560_S0 = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<2, 1, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    2560>;
using bf16_12800_2560_S1 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<64, 8, 128, 16, 8, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    2560>;
using bf16_12800_2560_S2 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 16, 128, 16, 8, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    2560>;
using bf16_12800_2560_S3 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 32, 128, 16, 16, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    2560>;
using bf16_12800_2560_S4 =
    Bf16A16MmaSchedule<64, 16, 128, 16, 8, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>;
using bf16_12800_2560_S5 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 64, 128, 32, 32, 2, 1>, 2560>;
using bf16_12800_2560_S6 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 32, 64, 32, 16, 3, 1>, 2560>;
using bf16_12800_2560_S7 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 48, 64, 32, 16, 2, 1>, 2560>;
using bf16_12800_2560_S8 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 64, 64, 32, 32, 3, 1>, 2560>;
using bf16_12800_2560_S9 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, 2560>;
inline constexpr LinearShapeBand<Bf16Launch> bf16_bands_n12800_k2560[] = {
    {8, launch_bf16_mma<bf16_12800_2560_S1>},       {16, launch_bf16_mma<bf16_12800_2560_S2>},
    {32, launch_bf16_mma<bf16_12800_2560_S3>},      {48, launch_bf16_mma<bf16_12800_2560_S4>},
    {64, launch_bf16_tma_mma<bf16_12800_2560_S5>},  {96, launch_bf16_tma_mma<bf16_12800_2560_S6>},
    {128, launch_bf16_tma_mma<bf16_12800_2560_S7>}, {512, launch_bf16_tma_mma<bf16_12800_2560_S8>},
    {0, launch_bf16_tma_mma<bf16_12800_2560_S9>},
};
#endif
#if NINFER_TARGET_SPARK
using bf16_13952_2560_S0 = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<4, 1, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    2560>;
using bf16_13952_2560_S1 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 4, 128, 2>, 2560>;
using bf16_13952_2560_S2 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 16, 128, 16, 16, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    2560>;
using bf16_13952_2560_S3 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 32, 128, 16, 8, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    2560>;
using bf16_13952_2560_S4 =
    Bf16A16MmaSchedule<64, 16, 128, 16, 8, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>;
using bf16_13952_2560_S5 = Bf16A16TmaMmaSchedule<128, 64, 128, 32, 32, 2, 1>;
using bf16_13952_2560_S6 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 32, 128, 16, 16, 2, 1>, 2560>;
using bf16_13952_2560_S7 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 48, 64, 32, 16, 2, 1>, 2560>;
using bf16_13952_2560_S8   = Bf16A16TmaMmaSchedule<64, 64, 64, 32, 32, 3, 2>;
using bf16_13952_2560_Wide = Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1, Bf16MmaRaster::TokenFast, 1, 3>, 2560>;
using bf16_13952_2560_WarpLarge = Bf16ScheduleInstance<
    Bf16A16TmaMmaSchedule<128, 256, 64, 64, 64, 2, 1, Bf16MmaRaster::Grouped, 8, 2>, 2560>;

template <class Base>
struct bf16_13952_2560_Bf16N13952K2560Schedule : Base {};

template <class Base>
void bf16_13952_2560_vector_projection(const Tensor& x, const Weight& w, Tensor& out,
                                       cudaStream_t stream) {
    launch_bf16_a16_tma_mma<bf16_13952_2560_Bf16N13952K2560Schedule<Base>>(
        bf16_a16_operands(x, w), LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
        Bf16TmaVectorEpilogue{}, stream);
}

void bf16_13952_2560_warp_large(const Tensor& x, const Weight& w, Tensor& out,
                                cudaStream_t stream) {
    launch_bf16_a16_tma_mma<bf16_13952_2560_Bf16N13952K2560Schedule<bf16_13952_2560_WarpLarge>>(
        bf16_a16_operands(x, w), LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
        Bf16MmaWarpStoreEpilogue{}, stream);
}

Bf16Launch select_bf16_n13952_k2560(std::int32_t tokens) {
    if (tokens <= 8)
        return launch_bf16_sliced_k_mma<
            bf16_13952_2560_Bf16N13952K2560Schedule<bf16_13952_2560_S1>>;
    if (tokens <= 16)
        return launch_bf16_mma<bf16_13952_2560_Bf16N13952K2560Schedule<bf16_13952_2560_S2>>;
    if (tokens <= 32)
        return launch_bf16_mma<bf16_13952_2560_Bf16N13952K2560Schedule<bf16_13952_2560_S3>>;
    if (tokens <= 48)
        return launch_bf16_mma<bf16_13952_2560_Bf16N13952K2560Schedule<bf16_13952_2560_S4>>;
    if (tokens <= 64)
        return launch_bf16_tma_mma<bf16_13952_2560_Bf16N13952K2560Schedule<bf16_13952_2560_S5>>;
    if (tokens <= 96)
        return launch_bf16_tma_mma<bf16_13952_2560_Bf16N13952K2560Schedule<bf16_13952_2560_S6>>;
    if (tokens <= 128)
        return launch_bf16_tma_mma<bf16_13952_2560_Bf16N13952K2560Schedule<bf16_13952_2560_S7>>;
    if (tokens <= 256)
        return launch_bf16_tma_mma<bf16_13952_2560_Bf16N13952K2560Schedule<bf16_13952_2560_S8>>;
    if (tokens > 3840) return bf16_13952_2560_warp_large;
    if (tokens > 384 && tokens <= 512)
        return launch_bf16_tma_mma<bf16_13952_2560_Bf16N13952K2560Schedule<bf16_13952_2560_Wide>>;
    return bf16_13952_2560_vector_projection<bf16_13952_2560_Wide>;
}
#else
Bf16Launch select_bf16_n13952_k2560(std::int32_t tokens) {
    return bf16_n13952_k2560::select(tokens, Bf16ContiguousRoutes{});
}
#endif
using bf16_14336_5120_Gemv =
    Bf16A16GemvSchedule<4, 1, 8, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::RowSwizzled, 1, 1, 1, 2>;
using bf16_14336_5120_C2 =
    Bf16A16SimtSchedule<4, 1, 8, 8, 1, 4, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 1, 1, 2>;
using bf16_14336_5120_C4 =
    Bf16A16SimtSchedule<4, 1, 8, 8, 1, 4, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 2, 1, 2>;
inline constexpr LinearShapeBand<Bf16Launch> bf16_bands_n14336_k5120[] = {
    {16, launch_bf16_sliced_k_mma<Bf16ScheduleInstance<Bf16A16SlicedR32T16W4, 5120>>},
    {32, launch_bf16_mma<Bf16ScheduleInstance<Bf16A16MmaR32T32K128S3, 5120>>},
    {64, launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T64K64S3, 5120>>},
    {96, launch_bf16_mma<Bf16ScheduleInstance<Bf16A16MmaR64T32K64S3, 5120>>},
    {128, launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T128K64S2, 5120>>},
    {192, launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T64K64S3, 5120>>},
    {0, launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T128K64S2, 5120>>},
};
#if NINFER_TARGET_SPARK
using bf16_77440_4096_Gemv = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<16, 16, 1, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    4096>;
using bf16_77440_4096_Small = Bf16ScheduleInstance<
    Bf16A16SimtSchedule<8, 8, 1, 8, 4, 2, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 8>,
    4096>;
using bf16_77440_4096_Sliced =
    Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 16, 8, 64, 2>, 4096>;
using bf16_77440_4096_Hot256 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 32, 256, 16, 8, 3, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    4096>;
using bf16_77440_4096_Medium =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 3, 2>, 4096>;
using bf16_77440_4096_Mid128 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 2, 2>, 4096>;
using bf16_77440_4096_Bulk =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, 4096>;
using bf16_77440_4096_Window =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<160, 192, 64, 80, 48, 2, 1>, 4096>;
using bf16_77440_4096_Prefill =
    Bf16ScheduleInstance<Bf16RowTailSchedule<Bf16A16TmaMmaSchedule<256, 128, 64, 128, 32, 2, 1>>,
                         4096>;
using bf16_77440_4096_Wide =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 256, 64, 64, 64, 2, 1>, 4096>;

template <class Schedule, class Epilogue = Bf16MmaWarpStoreEpilogue>
void bf16_77440_4096_warp_store(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    launch_bf16_a16_tma_mma<Schedule>(bf16_a16_operands(x, w),
                                      LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), w.n},
                                      Epilogue{}, stream);
}

void bf16_77440_4096_streaming(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    const auto input   = bf16_a16_operands(x, w);
    constexpr int slab = 2048;
    for (std::int64_t offset = 0; offset < input.tokens;) {
        const int remaining = input.tokens - offset;
        // Keep a short final tile with its preceding slab instead of rereading the complete
        // weight bank for a separate one-column call at, for example, T=4097.
        const int count = remaining < slab + bf16_77440_4096_Wide::kBlockTokens ? remaining : slab;
        auto part       = input;
        part.x += offset * input.k;
        part.tokens = count;
        launch_bf16_a16_tma_mma<bf16_77440_4096_Wide>(
            part, LinearBf16Output{static_cast<__nv_bfloat16*>(y.data) + offset * w.n, w.n},
            Bf16MmaStreamingWarpStoreEpilogue{}, stream);
        offset += count;
    }
}

Bf16Launch select_bf16_n77440_k4096(std::int32_t tokens) {
    if (tokens <= 8) return launch_bf16_simt<bf16_77440_4096_Small>;
    if (tokens <= 16) return launch_bf16_sliced_k_mma<bf16_77440_4096_Sliced>;
    if (tokens <= 128) return launch_bf16_mma<bf16_77440_4096_Hot256>;
    if (tokens <= 384) return launch_bf16_tma_mma<bf16_77440_4096_Medium>;
    if (tokens <= 512) return launch_bf16_tma_mma<bf16_77440_4096_Mid128>;
    if (tokens >= 2432) return bf16_77440_4096_streaming;
    if ((tokens > 1024 && tokens <= 1152) || tokens > 2176)
        return launch_bf16_tma_mma<bf16_77440_4096_Window>;
    if (tokens <= 640 || (tokens > 768 && tokens <= 896))
        return launch_bf16_tma_mma<bf16_77440_4096_Bulk>;
    const int tail = tokens % 256;
    if (tail == 0 || tail > 128) {
        if (tokens >= 2048)
            return bf16_77440_4096_warp_store<bf16_77440_4096_Wide,
                                              Bf16MmaStreamingWarpStoreEpilogue>;
        return bf16_77440_4096_warp_store<bf16_77440_4096_Wide>;
    }
    return launch_bf16_tma_mma<bf16_77440_4096_Prefill>;
}
#endif
#if NINFER_TARGET_SPARK
using bf16_124160_2560_Small = Bf16ScheduleInstance<
    Bf16A16SimtSchedule<4, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 8>,
    2560>;
using bf16_124160_2560_Sliced =
    Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 16, 8, 64, 2>, 2560>;
using bf16_124160_2560_Hot256 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 32, 256, 16, 8, 3, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    2560>;
using bf16_124160_2560_Hot128 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 32, 128, 16, 8, 3, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    2560>;
using bf16_124160_2560_Medium =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 3, 2>, 2560>;
using bf16_124160_2560_Bulk =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, 2560>;
using bf16_124160_2560_Window =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<160, 192, 64, 80, 48, 2, 1>, 2560>;
using bf16_124160_2560_Prefill =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<256, 128, 64, 128, 32, 2, 1>, 2560>;
using bf16_124160_2560_Wide =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 256, 64, 64, 64, 2, 1>, 2560>;

template <class Schedule, class Epilogue = Bf16MmaWarpStoreEpilogue>
void bf16_124160_2560_warp_store(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    launch_bf16_a16_tma_mma<Schedule>(bf16_a16_operands(x, w),
                                      LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), w.n},
                                      Epilogue{}, stream);
}

void bf16_124160_2560_streaming(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    const auto operands = bf16_a16_operands(x, w);
    for (int offset = 0; offset < operands.tokens;) {
        const int remaining = operands.tokens - offset;
        // Merge a short tail instead of rereading the complete weight for it.
        const int count = remaining < 2304 ? remaining : 2048;
        auto slice      = operands;
        slice.x += static_cast<std::int64_t>(offset) * w.k;
        slice.tokens = count;
        const LinearBf16Output output{
            static_cast<__nv_bfloat16*>(y.data) + static_cast<std::int64_t>(offset) * w.n, w.n};
        launch_bf16_a16_tma_mma<bf16_124160_2560_Wide>(slice, output,
                                                       Bf16MmaStreamingWarpStoreEpilogue{}, stream);
        offset += count;
    }
}

Bf16Launch select_bf16_n124160_k2560(std::int32_t tokens) {
    if (tokens <= 8) return launch_bf16_simt<bf16_124160_2560_Small>;
    if (tokens <= 16) return launch_bf16_sliced_k_mma<bf16_124160_2560_Sliced>;
    if (tokens <= 96) return launch_bf16_mma<bf16_124160_2560_Hot256>;
    if (tokens <= 128) return launch_bf16_mma<bf16_124160_2560_Hot128>;
    if (tokens <= 256) return launch_bf16_tma_mma<bf16_124160_2560_Medium>;
    if (tokens >= 2432) return bf16_124160_2560_streaming;
    if ((tokens > 512 && tokens <= 576) || (tokens > 1024 && tokens <= 1152))
        return launch_bf16_tma_mma<bf16_124160_2560_Window>;
    const int tail = tokens % 256;
    if (tokens >= 385 && (tail == 0 || tail > 128)) {
        if (tokens >= 2048)
            return bf16_124160_2560_warp_store<bf16_124160_2560_Wide,
                                               Bf16MmaStreamingWarpStoreEpilogue>;
        return bf16_124160_2560_warp_store<bf16_124160_2560_Wide>;
    }
    if (tokens < 512) return launch_bf16_tma_mma<bf16_124160_2560_Bulk>;
    return launch_bf16_tma_mma<bf16_124160_2560_Prefill>;
}
#endif
#if NINFER_TARGET_SPARK
template <class S, int Tag>
struct bf16_248320_2560_Bf16LmHeadSchedule : S {};

using bf16_248320_2560_Original2 =
    Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<32, 24, 4, 64, 2>, 2560>;
using bf16_248320_2560_Original3 =
    Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 32, 4, 64, 2>, 2560>;
using bf16_248320_2560_Original4 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 32, 128, 32, 16, 2, 1>, 2560>;
using bf16_248320_2560_Original5 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 48, 128, 32, 16, 2, 1>, 2560>;
using bf16_248320_2560_Original6 = Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>;
using bf16_248320_2560_S2    = bf16_248320_2560_Bf16LmHeadSchedule<bf16_248320_2560_Original2, 2>;
using bf16_248320_2560_S3    = bf16_248320_2560_Bf16LmHeadSchedule<bf16_248320_2560_Original3, 3>;
using bf16_248320_2560_S4    = bf16_248320_2560_Bf16LmHeadSchedule<bf16_248320_2560_Original4, 4>;
using bf16_248320_2560_S5    = bf16_248320_2560_Bf16LmHeadSchedule<bf16_248320_2560_Original5, 5>;
using bf16_248320_2560_S6    = bf16_248320_2560_Bf16LmHeadSchedule<bf16_248320_2560_Original6, 6>;
using bf16_248320_2560_Small = bf16_248320_2560_Bf16LmHeadSchedule<
    Bf16KTailSchedule<Bf16ScheduleInstance<
        Bf16A16SimtSchedule<2, 2, 1, 16, 4, 2, Bf16SimtActivationAccess::DirectStream,
                            Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 1, 1, 2, 8>,
        2560>>,
    10>;
using bf16_248320_2560_Medium = bf16_248320_2560_Bf16LmHeadSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 3, 2>, 2560>, 12>;
using bf16_248320_2560_Window = bf16_248320_2560_Bf16LmHeadSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 192, 64, 64, 32, 2, 1>, 2560>, 13>;
using bf16_248320_2560_Prefill = bf16_248320_2560_Bf16LmHeadSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<256, 128, 64, 128, 32, 2, 1>, 2560>, 14>;
using bf16_248320_2560_WideFull = bf16_248320_2560_Bf16LmHeadSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 256, 64, 64, 64, 2, 1>, 2560>, 16>;
using bf16_248320_2560_WarpWide = bf16_248320_2560_Bf16LmHeadSchedule<
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 256, 64, 64, 64, 2, 1>, 2560>, 18>;
using bf16_248320_2560_WarpLarge = bf16_248320_2560_Bf16LmHeadSchedule<
    Bf16ScheduleInstance<
        Bf16A16TmaMmaSchedule<256, 128, 64, 128, 32, 2, 1, Bf16MmaRaster::Grouped, 6, 1>, 2560>,
    19>;

template <class Schedule>
void bf16_248320_2560_launch_warp_store(const Tensor& x, const Weight& w, Tensor& y,
                                        cudaStream_t stream) {
    launch_bf16_a16_tma_mma<Schedule>(bf16_a16_operands(x, w),
                                      LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), w.n},
                                      Bf16MmaWarpStoreEpilogue{}, stream);
}

void bf16_248320_2560_launch_window(const Tensor& x, const Weight& w, Tensor& y,
                                    cudaStream_t stream) {
    launch_bf16_a16_tma_mma<bf16_248320_2560_Window>(
        bf16_a16_operands(x, w), LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), w.n},
        Bf16TmaVectorEpilogue{}, stream);
}

Bf16Launch select_bf16_n248320_k2560(std::int32_t tokens) {
    if (tokens <= 8) return launch_bf16_simt<bf16_248320_2560_Small>;
    if (tokens <= 16) return launch_bf16_sliced_k_mma<bf16_248320_2560_S2>;
    if (tokens <= 32) return launch_bf16_sliced_k_mma<bf16_248320_2560_S3>;
    if (tokens <= 64) return launch_bf16_tma_mma<bf16_248320_2560_S4>;
    if (tokens <= 96) return launch_bf16_tma_mma<bf16_248320_2560_S5>;
    // The original hot route avoids the R32 candidate's median and p95 regressions.
    if (tokens <= 128) return launch_bf16_tma_mma<bf16_248320_2560_S6>;
    if (tokens <= 256) return launch_bf16_tma_mma<bf16_248320_2560_Medium>;
    if (tokens < 512) return launch_bf16_tma_mma<bf16_248320_2560_S6>;
    if ((tokens >= 513 && tokens <= 576) || (tokens >= 1025 && tokens <= 1152))
        return bf16_248320_2560_launch_window;
    if (tokens >= 3840) return bf16_248320_2560_launch_warp_store<bf16_248320_2560_WarpLarge>;
    // The upper half has the same padded work as T128, with fewer shared loads.
    const int tail = tokens % 256;
    if (tokens >= 641 && tokens <= 2560 && (tail == 0 || tail > 128))
        return bf16_248320_2560_launch_warp_store<bf16_248320_2560_WarpWide>;
    if (tail == 0) return launch_bf16_tma_mma<bf16_248320_2560_WideFull>;
    return launch_bf16_tma_mma<bf16_248320_2560_Prefill>;
}
#else
using bf16_248320_2560_S0 = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<2, 1, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    2560>;
using bf16_248320_2560_S1 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 5, 128, 2>, 2560>;
using bf16_248320_2560_S2 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<32, 24, 4, 64, 2>, 2560>;
using bf16_248320_2560_S3 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 32, 4, 64, 2>, 2560>;
using bf16_248320_2560_S4 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 32, 128, 32, 16, 2, 1>, 2560>;
using bf16_248320_2560_S5 =
    Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 48, 128, 32, 16, 2, 1>, 2560>;
using bf16_248320_2560_S6 = Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>;

Bf16Launch select_bf16_n248320_k2560(std::int32_t tokens) {
    if (tokens <= 8) return launch_bf16_sliced_k_mma<bf16_248320_2560_S1>;
    if (tokens <= 16) return launch_bf16_sliced_k_mma<bf16_248320_2560_S2>;
    if (tokens <= 32) return launch_bf16_sliced_k_mma<bf16_248320_2560_S3>;
    if (tokens <= 64) return launch_bf16_tma_mma<bf16_248320_2560_S4>;
    if (tokens <= 96) return launch_bf16_tma_mma<bf16_248320_2560_S5>;
    return launch_bf16_tma_mma<bf16_248320_2560_S6>;
}
#endif
namespace {
Bf16Launch select_flash_next_n10240_k2560(std::int32_t t) {
    return flash_next::select_bf16_a16_launch(10240, 2560, t);
}

Bf16Launch select_flash_next_n6144_k2560(std::int32_t t) {
    return flash_next::select_bf16_a16_launch(6144, 2560, t);
}
} // namespace

constexpr LinearShapeRow<Bf16LaunchSelector> kShapeRows[] = {
#if NINFER_TARGET_SPARK
    {1152, 2560, select_linear_band<Bf16Launch, &bf16_bands_n1152_k2560[0]>},
    {7296, 2560, select_linear_band<Bf16Launch, &bf16_bands_n7296_k2560[0]>},
    {640, 2560, select_linear_band<Bf16Launch, &bf16_bands_n640_k2560[0]>},
    {2560, 320, select_linear_band<Bf16Launch, &bf16_bands_n2560_k320[0]>},
    {77440, 4096, select_bf16_n77440_k4096},
    {4096, 1024, select_linear_band<Bf16Launch, &bf16_bands_n4096_k1024[0]>},
    {2048, 4096, select_linear_band<Bf16Launch, &bf16_bands_n2048_k4096[0]>},
    {4096, 128, select_bf16_n4096_k128},
    {288, 4096, select_linear_band<Bf16Launch, &bf16_bands_n288_k4096[0]>},
    {2560, 3072, select_bf16_n2560_k3072},
    {124160, 2560, select_bf16_n124160_k2560},
#endif
    {14336, 5120, select_linear_band<Bf16Launch, &bf16_bands_n14336_k5120[0]>},
    {5120, 6144, select_linear_band<Bf16Launch, &bf16_bands_n5120_k6144[0]>},
    {48, 2560, select_linear_band<Bf16Launch, &bf16_bands_n48_k2560[0]>},
    {96, 2560, select_linear_band<Bf16Launch, &bf16_bands_n96_k2560[0]>},
    {1664, 2560, select_bf16_n1664_k2560},
    {324, 10240, select_bf16_n324_k10240},
    {320, 10240, select_bf16_n320_k10240},
    {10240, 320, select_bf16_n10240_k320},
    {12800, 2560, select_linear_band<Bf16Launch, &bf16_bands_n12800_k2560[0]>},
    {248320, 2560, select_bf16_n248320_k2560},
    {13952, 2560, select_bf16_n13952_k2560},
    {2560, 6144, select_bf16_n2560_k6144},
    {2560, 2560, select_bf16_n2560_k2560},
    {1152, 1536, select_bf16_n1152_k1536},
    {3456, 1152, select_bf16_n3456_k1152},
    {1152, 1152, select_bf16_n1152_k1152},
    {4304, 1152, select_bf16_n4304_k1152},
    {1152, 4304, select_bf16_n1152_k4304},
    {4608, 4608, select_bf16_n4608_k4608},
    {2560, 4608, select_bf16_n2560_k4608},
    {256, 5120, select_linear_band<Bf16Launch, &bf16_bands_n256_k5120[0]>},
    {10240, 2560, select_flash_next_n10240_k2560},
    {6144, 2560, select_flash_next_n6144_k2560},
};
constexpr LinearShapeTable<Bf16LaunchSelector> kShapes{kShapeRows};

std::span<const LinearShapeRow<Bf16LaunchSelector>> bf16_shape_rows() { return kShapes.rows(); }
} // namespace ninfer::ops::detail
