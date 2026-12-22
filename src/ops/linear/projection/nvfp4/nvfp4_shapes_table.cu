// nvfp4 projection shape table: one row per geometry, descriptors and schedules preserved verbatim.
#include "core/platform.h"
#include "ops/linear/common/shape_table.h"
#include "ops/linear/projection/nvfp4/nvfp4_shapes.h"
#include "ops/linear/projection/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/projection/nvfp4/dgx_spark/launch.h"
#include "ops/linear/kernels/nvfp4/nvfp4_instances.cuh"

namespace ninfer::ops::detail {
#if NINFER_TARGET_SPARK
using nvfp4proj_4096_6144_Geometry = Nvfp4Geometry<4096, 6144>;
using nvfp4proj_4096_6144_Gemv =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using nvfp4proj_4096_6144_C2 =
    Nvfp4A16SimtSchedule<4, 1, 2, 16, 2, 1, Nvfp4SimtActivationAccess::TokenPacked,
                         Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                         Nvfp4SimtBlockOrder::RowsContiguous, 1>;
using nvfp4proj_4096_6144_T16R128           = Nvfp4A4MmaSchedule<16, 128, 256, 1, 4, 2, 1>;
using nvfp4proj_4096_6144_T32R128           = Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>;
using nvfp4proj_4096_6144_T64R128           = Nvfp4A4MmaSchedule<64, 128, 256, 4, 2, 2, 1>;
using nvfp4proj_4096_6144_T128R128Pipelined = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>;

Nvfp4Launch nvfp4proj_4096_6144_select_a16(int tokens) {
    if (tokens <= 8)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_4096_6144_Geometry,
                                         Nvfp4SlicedInstance<8, 8, 2>>;
    if (tokens <= 16)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_4096_6144_Geometry,
                                         Nvfp4SlicedInstance<16, 8, 2>>;
    if (tokens <= 24)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_4096_6144_Geometry,
                                         Nvfp4SlicedInstance<32, 8, 1>>;
    if (tokens <= 32)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_4096_6144_Geometry,
                                         Nvfp4SlicedInstance<32, 4, 2>>;
    if (tokens <= 48)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_4096_6144_Geometry,
                                         Nvfp4SlicedInstance<32, 2, 2>>;
    if (tokens <= 64)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_4096_6144_Geometry,
                                         Nvfp4SlicedInstance<64, 2, 2>>;
    if (tokens <= 128)
        return nvfp4_linear_a16_mma<nvfp4proj_4096_6144_Geometry,
                                    Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 2, 1>>;
    return nvfp4_linear_a16_mma<nvfp4proj_4096_6144_Geometry,
                                Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}

void nvfp4proj_4096_6144_launch_a16(const Tensor& x, const Weight& w, Tensor& y,
                                    cudaStream_t stream) {
    nvfp4proj_4096_6144_select_a16(x.ne[1])(x, w, y, stream);
}

Nvfp4A4Route nvfp4proj_4096_6144_select_a4(std::int32_t tokens) {
    if (tokens <= 16)
        return nvfp4_a4_mma_route<nvfp4proj_4096_6144_Geometry, nvfp4proj_4096_6144_T16R128>();
    if (tokens <= 32)
        return nvfp4_a4_mma_route<nvfp4proj_4096_6144_Geometry, nvfp4proj_4096_6144_T32R128>();
    if (tokens <= 64)
        return nvfp4_a4_mma_route<nvfp4proj_4096_6144_Geometry, nvfp4proj_4096_6144_T64R128>();
    if (tokens <= 128)
        return nvfp4_a4_mma_route<nvfp4proj_4096_6144_Geometry,
                                  nvfp4proj_4096_6144_T128R128Pipelined>();
    if (tokens > 256 && tokens <= 512)
        return {launch_nvfp4_n4096_k6144_tma128, Nvfp4ScaleLayout::Tiled128};
    return {launch_nvfp4_n4096_k6144_tma256, Nvfp4ScaleLayout::Tiled256};
}

bool nvfp4proj_4096_6144_uses_a4(std::int32_t, std::int32_t max_tokens) { return max_tokens >= 9; }

const Nvfp4LinearShape kNvfp4N4096K6144{4096, 6144, nvfp4proj_4096_6144_launch_a16,
                                        launch_nvfp4_a4<nvfp4proj_4096_6144_select_a4>,
                                        nvfp4proj_4096_6144_uses_a4};
#endif
using nvfp4proj_5120_6144_Geometry = Nvfp4Geometry<5120, 6144>;
using nvfp4proj_5120_6144_Gemv =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using nvfp4proj_5120_6144_C2 =
    Nvfp4A16SimtSchedule<4, 1, 2, 16, 2, 1, Nvfp4SimtActivationAccess::TokenPacked,
                         Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                         Nvfp4SimtBlockOrder::RowsContiguous, 1>;
using nvfp4proj_5120_6144_T32R64            = Nvfp4A4MmaSchedule<32, 64, 256, 2, 4, 2, 2>;
using nvfp4proj_5120_6144_T32R128           = Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>;
using nvfp4proj_5120_6144_T64R128           = Nvfp4A4MmaSchedule<64, 128, 256, 4, 2, 2, 1>;
using nvfp4proj_5120_6144_T128R128Pipelined = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>;
using nvfp4proj_5120_6144_T128R128Resident  = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>;

Nvfp4Launch nvfp4proj_5120_6144_select_a16(int tokens) {
    if (tokens <= 8)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_6144_Geometry,
                                         Nvfp4SlicedInstance<8, 8, 2>>;
    // DFH (temporary DivergeHunt pin): the 8-token-tile A16 sliced instance keeps
    // per-token numerics identical to the decode round through the batched verify width.
    if (tokens <= 16)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_6144_Geometry,
                                         Nvfp4SlicedInstance<8, 8, 2>>;
    if (tokens <= 16)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_6144_Geometry,
                                         Nvfp4SlicedInstance<16, 8, 2>>;
    if (tokens <= 24)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_6144_Geometry,
                                         Nvfp4SlicedInstance<32, 8, 1>>;
    if (tokens <= 32)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_6144_Geometry,
                                         Nvfp4SlicedInstance<32, 4, 2>>;
    if (tokens <= 48)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_6144_Geometry,
                                         Nvfp4SlicedInstance<32, 2, 2>>;
    if (tokens <= 64)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_6144_Geometry,
                                         Nvfp4SlicedInstance<64, 2, 2>>;
    if (tokens <= 128)
        return nvfp4_linear_a16_mma<nvfp4proj_5120_6144_Geometry,
                                    Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 2, 1>>;
    return nvfp4_linear_a16_mma<nvfp4proj_5120_6144_Geometry,
                                Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}

void nvfp4proj_5120_6144_launch_a16(const Tensor& x, const Weight& w, Tensor& y,
                                    cudaStream_t stream) {
    nvfp4proj_5120_6144_select_a16(x.ne[1])(x, w, y, stream);
}

Nvfp4A4Route nvfp4proj_5120_6144_select_a4(std::int32_t tokens) {
    if (tokens >= 1024) return nvfp4_a4_tma_route<Nvfp4GeometryId::N5120K6144>();
    if (tokens <= 128)
        return nvfp4_a4_mma_route<nvfp4proj_5120_6144_Geometry, nvfp4proj_5120_6144_T32R64>();
    if (tokens <= 192)
        return nvfp4_a4_mma_route<nvfp4proj_5120_6144_Geometry, nvfp4proj_5120_6144_T64R128>();
    if (tokens <= 384)
        return nvfp4_a4_mma_route<nvfp4proj_5120_6144_Geometry,
                                  nvfp4proj_5120_6144_T128R128Resident>();
    if (tokens <= 512)
        return nvfp4_a4_mma_route<nvfp4proj_5120_6144_Geometry,
                                  nvfp4proj_5120_6144_T128R128Pipelined>();
    return nvfp4_a4_mma_route<nvfp4proj_5120_6144_Geometry, nvfp4proj_5120_6144_T128R128Resident>();
}

bool nvfp4proj_5120_6144_uses_a4(std::int32_t, std::int32_t max_tokens) { return max_tokens >= 17; }

const Nvfp4LinearShape kNvfp4N5120K6144{5120, 6144, nvfp4proj_5120_6144_launch_a16,
                                        launch_nvfp4_a4<nvfp4proj_5120_6144_select_a4>,
                                        nvfp4proj_5120_6144_uses_a4};
// mlp/down is NVFP4 in 56 of the 27B's 64 layers. At tensor-parallel width 2 the Columns shard over
// the 17408 intermediate rows halves K, so the rank presents 5120x8704 where width 1 presents
// 5120x17408. The schedule set is the 5120x17408 one: every band below is chosen from
// (n / BlockRows) * ceil(T / BlockTokens), which does not mention K. K only sets the per-CTA loop
// length, 34 tiles of BlockK 256 against the parent's 68.
using nvfp4proj_5120_8704_Geometry = Nvfp4Geometry<5120, 8704>;
using nvfp4proj_5120_8704_Gemv =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using nvfp4proj_5120_8704_C2 =
    Nvfp4A16SimtSchedule<4, 1, 2, 16, 2, 1, Nvfp4SimtActivationAccess::TokenPacked,
                         Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                         Nvfp4SimtBlockOrder::RowsContiguous, 1>;
using nvfp4proj_5120_8704_C4 =
    Nvfp4A16SimtSchedule<4, 1, 2, 16, 4, 1, Nvfp4SimtActivationAccess::TokenPacked,
                         Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                         Nvfp4SimtBlockOrder::RowsContiguous, 1>;
using nvfp4proj_5120_8704_C5 =
    Nvfp4A16SimtSchedule<4, 1, 2, 16, 5, 1, Nvfp4SimtActivationAccess::TokenPacked,
                         Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                         Nvfp4SimtBlockOrder::RowsContiguous, 1>;
// 5120/64 = 80 row tiles, 160 CTAs at T<=64.
using nvfp4proj_5120_8704_T32R64 = Nvfp4A4MmaSchedule<32, 64, 256, 2, 4, 2, 2>;
// 5120/128 = 40 row tiles: 160 CTAs at T=128, 120 at T=192.
using nvfp4proj_5120_8704_T32R128 = Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>;
using nvfp4proj_5120_8704_T64R128 = Nvfp4A4MmaSchedule<64, 128, 256, 4, 2, 2, 1>;
// 40 row tiles over 128-token columns: 120 CTAs at T=384, 160 at T=512.
using nvfp4proj_5120_8704_T128R128Pipelined = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>;
using nvfp4proj_5120_8704_T128R128Resident  = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>;

Nvfp4Launch nvfp4proj_5120_8704_select_a16(int tokens) {
    if (tokens <= 8)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_8704_Geometry,
                                         Nvfp4SlicedInstance<8, 4, 2>>;
    // DFH (temporary DivergeHunt pin): the 8-token-tile A16 sliced instance keeps
    // per-token numerics identical to the decode round through the batched verify width.
    if (tokens <= 16)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_8704_Geometry,
                                         Nvfp4SlicedInstance<8, 4, 2>>;
    if (tokens <= 16)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_8704_Geometry,
                                         Nvfp4SlicedInstance<16, 4, 2>>;
    if (tokens <= 24)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_8704_Geometry,
                                         Nvfp4SlicedInstance<32, 4, 2>>;
    if (tokens <= 32)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_8704_Geometry,
                                         Nvfp4SlicedInstance<32, 4, 1>>;
    if (tokens <= 48)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_8704_Geometry,
                                         Nvfp4SlicedInstance<32, 4, 1>>;
    if (tokens <= 64)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_8704_Geometry,
                                         Nvfp4SlicedInstance<64, 2, 2>>;
    if (tokens <= 128)
        return nvfp4_linear_a16_mma<nvfp4proj_5120_8704_Geometry,
                                    Nvfp4A16MmaSchedule<32, 64, 128, 32, 16, 2, 2>>;
    return nvfp4_linear_a16_mma<nvfp4proj_5120_8704_Geometry,
                                Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}

void nvfp4proj_5120_8704_launch_a16(const Tensor& x, const Weight& w, Tensor& y,
                                    cudaStream_t stream) {
    nvfp4proj_5120_8704_select_a16(x.ne[1])(x, w, y, stream);
}

Nvfp4A4Route nvfp4proj_5120_8704_select_a4(std::int32_t tokens) {
    if (tokens >= 1024) return nvfp4_a4_tma_route<Nvfp4GeometryId::N5120K8704>();
    if (tokens <= 64)
        return nvfp4_a4_mma_route<nvfp4proj_5120_8704_Geometry, nvfp4proj_5120_8704_T32R64>();
    if (tokens <= 128)
        return nvfp4_a4_mma_route<nvfp4proj_5120_8704_Geometry, nvfp4proj_5120_8704_T32R128>();
    if (tokens <= 192)
        return nvfp4_a4_mma_route<nvfp4proj_5120_8704_Geometry, nvfp4proj_5120_8704_T64R128>();
    if (tokens <= 384)
        return nvfp4_a4_mma_route<nvfp4proj_5120_8704_Geometry,
                                  nvfp4proj_5120_8704_T128R128Resident>();
    if (tokens <= 512)
        return nvfp4_a4_mma_route<nvfp4proj_5120_8704_Geometry,
                                  nvfp4proj_5120_8704_T128R128Pipelined>();
    return nvfp4_a4_mma_route<nvfp4proj_5120_8704_Geometry, nvfp4proj_5120_8704_T128R128Resident>();
}

bool nvfp4proj_5120_8704_uses_a4(std::int32_t, std::int32_t max_tokens) { return max_tokens >= 8; }

const Nvfp4LinearShape kNvfp4N5120K8704{5120, 8704, nvfp4proj_5120_8704_launch_a16,
                                        launch_nvfp4_a4<nvfp4proj_5120_8704_select_a4>,
                                        nvfp4proj_5120_8704_uses_a4};
using nvfp4proj_5120_17408_Geometry = Nvfp4Geometry<5120, 17408>;
using nvfp4proj_5120_17408_Gemv =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using nvfp4proj_5120_17408_C2 =
    Nvfp4A16SimtSchedule<4, 1, 2, 16, 2, 1, Nvfp4SimtActivationAccess::TokenPacked,
                         Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                         Nvfp4SimtBlockOrder::RowsContiguous, 1>;
using nvfp4proj_5120_17408_C4 =
    Nvfp4A16SimtSchedule<4, 1, 2, 16, 4, 1, Nvfp4SimtActivationAccess::TokenPacked,
                         Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                         Nvfp4SimtBlockOrder::RowsContiguous, 1>;
using nvfp4proj_5120_17408_C5 =
    Nvfp4A16SimtSchedule<4, 1, 2, 16, 5, 1, Nvfp4SimtActivationAccess::TokenPacked,
                         Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                         Nvfp4SimtBlockOrder::RowsContiguous, 1>;
using nvfp4proj_5120_17408_T32R64            = Nvfp4A4MmaSchedule<32, 64, 256, 2, 4, 2, 2>;
using nvfp4proj_5120_17408_T32R128           = Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>;
using nvfp4proj_5120_17408_T64R128           = Nvfp4A4MmaSchedule<64, 128, 256, 4, 2, 2, 1>;
using nvfp4proj_5120_17408_T128R128Pipelined = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>;
using nvfp4proj_5120_17408_T128R128Resident  = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>;

Nvfp4Launch nvfp4proj_5120_17408_select_a16(int tokens) {
    if (tokens <= 8)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_17408_Geometry,
                                         Nvfp4SlicedInstance<8, 4, 2>>;
    // DFH (temporary DivergeHunt pin): the 8-token-tile A16 sliced instance keeps
    // per-token numerics identical to the decode round through the batched verify width.
    if (tokens <= 16)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_17408_Geometry,
                                         Nvfp4SlicedInstance<8, 4, 2>>;
    if (tokens <= 16)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_17408_Geometry,
                                         Nvfp4SlicedInstance<16, 4, 2>>;
    if (tokens <= 24)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_17408_Geometry,
                                         Nvfp4SlicedInstance<32, 4, 2>>;
    if (tokens <= 32)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_17408_Geometry,
                                         Nvfp4SlicedInstance<32, 4, 1>>;
    if (tokens <= 48)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_17408_Geometry,
                                         Nvfp4SlicedInstance<32, 4, 1>>;
    if (tokens <= 64)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_5120_17408_Geometry,
                                         Nvfp4SlicedInstance<64, 2, 2>>;
    if (tokens <= 128)
        return nvfp4_linear_a16_mma<nvfp4proj_5120_17408_Geometry,
                                    Nvfp4A16MmaSchedule<32, 64, 128, 32, 16, 2, 2>>;
    return nvfp4_linear_a16_mma<nvfp4proj_5120_17408_Geometry,
                                Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}

void nvfp4proj_5120_17408_launch_a16(const Tensor& x, const Weight& w, Tensor& y,
                                     cudaStream_t stream) {
    nvfp4proj_5120_17408_select_a16(x.ne[1])(x, w, y, stream);
}

Nvfp4A4Route nvfp4proj_5120_17408_select_a4(std::int32_t tokens) {
    if (tokens >= 1024) return nvfp4_a4_tma_route<Nvfp4GeometryId::N5120K17408>();
    if (tokens <= 64)
        return nvfp4_a4_mma_route<nvfp4proj_5120_17408_Geometry, nvfp4proj_5120_17408_T32R64>();
    if (tokens <= 128)
        return nvfp4_a4_mma_route<nvfp4proj_5120_17408_Geometry, nvfp4proj_5120_17408_T32R128>();
    if (tokens <= 192)
        return nvfp4_a4_mma_route<nvfp4proj_5120_17408_Geometry, nvfp4proj_5120_17408_T64R128>();
    if (tokens <= 384)
        return nvfp4_a4_mma_route<nvfp4proj_5120_17408_Geometry,
                                  nvfp4proj_5120_17408_T128R128Resident>();
    if (tokens <= 512)
        return nvfp4_a4_mma_route<nvfp4proj_5120_17408_Geometry,
                                  nvfp4proj_5120_17408_T128R128Pipelined>();
    return nvfp4_a4_mma_route<nvfp4proj_5120_17408_Geometry,
                              nvfp4proj_5120_17408_T128R128Resident>();
}

bool nvfp4proj_5120_17408_uses_a4(std::int32_t, std::int32_t max_tokens) { return max_tokens >= 8; }

const Nvfp4LinearShape kNvfp4N5120K17408{5120, 17408, nvfp4proj_5120_17408_launch_a16,
                                         launch_nvfp4_a4<nvfp4proj_5120_17408_select_a4>,
                                         nvfp4proj_5120_17408_uses_a4};
using nvfp4proj_8704_5120_Geometry = Nvfp4Geometry<8704, 5120>;
using nvfp4proj_8704_5120_Gemv =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using nvfp4proj_8704_5120_C2 =
    Nvfp4A16SimtSchedule<8, 1, 2, 16, 2, 1, Nvfp4SimtActivationAccess::SharedPhase,
                         Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                         Nvfp4SimtBlockOrder::RowsContiguous, 1>;
using nvfp4proj_8704_5120_T32R128           = Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>;
using nvfp4proj_8704_5120_T64R128           = Nvfp4A4MmaSchedule<64, 128, 256, 4, 4, 2, 1>;
using nvfp4proj_8704_5120_T128R128Pipelined = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>;
using nvfp4proj_8704_5120_T128R128Resident  = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>;

Nvfp4Launch nvfp4proj_8704_5120_select_a16(int tokens) {
    if (tokens <= 8)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_8704_5120_Geometry,
                                         Nvfp4SlicedInstance<8, 8, 2>>;
    // DFH (temporary DivergeHunt pin): the 8-token-tile A16 sliced instance keeps
    // per-token numerics identical to the decode round through the batched verify width.
    if (tokens <= 16)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_8704_5120_Geometry,
                                         Nvfp4SlicedInstance<8, 8, 2>>;
    if (tokens <= 16)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_8704_5120_Geometry,
                                         Nvfp4SlicedInstance<16, 8, 2>>;
    if (tokens <= 24)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_8704_5120_Geometry,
                                         Nvfp4SlicedInstance<32, 4, 1>>;
    if (tokens <= 32)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_8704_5120_Geometry,
                                         Nvfp4SlicedInstance<32, 4, 2>>;
    if (tokens <= 64)
        return nvfp4_linear_a16_mma<nvfp4proj_8704_5120_Geometry,
                                    Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>;
    if (tokens <= 96)
        return nvfp4_linear_a16_mma<nvfp4proj_8704_5120_Geometry,
                                    Nvfp4A16MmaSchedule<64, 96, 128, 64, 16, 1, 2>>;
    return nvfp4_linear_a16_mma<nvfp4proj_8704_5120_Geometry,
                                Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}

void nvfp4proj_8704_5120_launch_a16(const Tensor& x, const Weight& w, Tensor& y,
                                    cudaStream_t stream) {
    nvfp4proj_8704_5120_select_a16(x.ne[1])(x, w, y, stream);
}

Nvfp4A4Route nvfp4proj_8704_5120_select_a4(std::int32_t tokens) {
    if (tokens >= 256) return nvfp4_a4_tma_route<Nvfp4GeometryId::N34816K5120>();
    if (tokens <= 32)
        return nvfp4_a4_mma_route<nvfp4proj_8704_5120_Geometry, nvfp4proj_8704_5120_T32R128>();
    if (tokens <= 64)
        return nvfp4_a4_mma_route<nvfp4proj_8704_5120_Geometry, nvfp4proj_8704_5120_T64R128>();
    if (tokens <= 128)
        return nvfp4_a4_mma_route<nvfp4proj_8704_5120_Geometry,
                                  nvfp4proj_8704_5120_T128R128Pipelined>();
    return nvfp4_a4_mma_route<nvfp4proj_8704_5120_Geometry, nvfp4proj_8704_5120_T128R128Resident>();
}

bool nvfp4proj_8704_5120_uses_a4(std::int32_t, std::int32_t) { return true; }

const Nvfp4LinearShape kNvfp4N8704K5120{8704, 5120, nvfp4proj_8704_5120_launch_a16,
                                        launch_nvfp4_a4<nvfp4proj_8704_5120_select_a4>,
                                        nvfp4proj_8704_5120_uses_a4};
#if NINFER_TARGET_SPARK
using nvfp4proj_12288_4096_Geometry = Nvfp4Geometry<12288, 4096>;
using nvfp4proj_12288_4096_Gemv =
    Nvfp4A16GemvSchedule<4, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using nvfp4proj_12288_4096_C2 =
    Nvfp4A16SimtSchedule<8, 1, 2, 16, 2, 1, Nvfp4SimtActivationAccess::SharedPhase,
                         Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                         Nvfp4SimtBlockOrder::RowsContiguous, 1>;
using nvfp4proj_12288_4096_T32R128          = Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>;
using nvfp4proj_12288_4096_T64R128          = Nvfp4A4MmaSchedule<64, 128, 256, 4, 2, 2, 1>;
using nvfp4proj_12288_4096_T128R128Resident = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>;

Nvfp4Launch nvfp4proj_12288_4096_select_a16(int tokens) {
    if (tokens <= 16)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_12288_4096_Geometry,
                                         Nvfp4SlicedInstance<16, 8, 2>>;
    if (tokens <= 24)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_12288_4096_Geometry,
                                         Nvfp4SlicedInstance<32, 4, 1>>;
    if (tokens <= 32)
        return nvfp4_linear_a16_mma<nvfp4proj_12288_4096_Geometry,
                                    Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>>;
    if (tokens <= 64)
        return nvfp4_linear_a16_mma<nvfp4proj_12288_4096_Geometry,
                                    Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>;
    if (tokens <= 128)
        return nvfp4_linear_a16_mma<nvfp4proj_12288_4096_Geometry,
                                    Nvfp4A16MmaSchedule<64, 64, 64, 32, 16, 2, 2>>;
    return nvfp4_linear_a16_mma<nvfp4proj_12288_4096_Geometry,
                                Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}

void nvfp4proj_12288_4096_launch_a16(const Tensor& x, const Weight& w, Tensor& y,
                                     cudaStream_t stream) {
    nvfp4proj_12288_4096_select_a16(x.ne[1])(x, w, y, stream);
}

Nvfp4A4Route nvfp4proj_12288_4096_select_a4(std::int32_t tokens) {
    if (tokens <= 32)
        return nvfp4_a4_mma_route<nvfp4proj_12288_4096_Geometry, nvfp4proj_12288_4096_T32R128>();
    if (tokens <= 64)
        return nvfp4_a4_mma_route<nvfp4proj_12288_4096_Geometry, nvfp4proj_12288_4096_T64R128>();
    if (tokens <= 128)
        return nvfp4_a4_mma_route<nvfp4proj_12288_4096_Geometry,
                                  nvfp4proj_12288_4096_T128R128Resident>();
    if (tokens <= 256 || (tokens > 3840 && tokens <= 4096))
        return {launch_nvfp4_n12288_k4096_tma128, Nvfp4ScaleLayout::Tiled128};
    return {launch_nvfp4_n12288_k4096_tma256, Nvfp4ScaleLayout::Tiled256};
}

bool nvfp4proj_12288_4096_uses_a4(std::int32_t, std::int32_t max_tokens) {
    return max_tokens >= 17;
}

const Nvfp4LinearShape kNvfp4N12288K4096{12288, 4096, nvfp4proj_12288_4096_launch_a16,
                                         launch_nvfp4_a4<nvfp4proj_12288_4096_select_a4>,
                                         nvfp4proj_12288_4096_uses_a4};
#endif
using nvfp4proj_14336_5120_Geometry = Nvfp4Geometry<14336, 5120>;
using nvfp4proj_14336_5120_Gemv =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using nvfp4proj_14336_5120_C2 =
    Nvfp4A16SimtSchedule<8, 1, 2, 16, 2, 1, Nvfp4SimtActivationAccess::SharedPhase,
                         Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                         Nvfp4SimtBlockOrder::RowsContiguous, 1>;
using nvfp4proj_14336_5120_T32R64            = Nvfp4A4MmaSchedule<32, 64, 256, 2, 4, 2, 2>;
using nvfp4proj_14336_5120_T32R128           = Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>;
using nvfp4proj_14336_5120_T64R128           = Nvfp4A4MmaSchedule<64, 128, 256, 4, 2, 2, 1>;
using nvfp4proj_14336_5120_T128R128Pipelined = Nvfp4A4MmaSchedule<128, 128, 256, 4, 4, 2, 1>;
using nvfp4proj_14336_5120_T128R128Resident  = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>;

Nvfp4Launch nvfp4proj_14336_5120_select_a16(int tokens) {
    if (tokens <= 8)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_14336_5120_Geometry,
                                         Nvfp4SlicedInstance<8, 8, 2>>;
    // DFH (temporary DivergeHunt pin): the 8-token-tile A16 sliced instance keeps
    // per-token numerics identical to the decode round through the batched verify width.
    if (tokens <= 16)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_14336_5120_Geometry,
                                         Nvfp4SlicedInstance<8, 8, 2>>;
    if (tokens <= 16)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_14336_5120_Geometry,
                                         Nvfp4SlicedInstance<16, 8, 2>>;
    if (tokens <= 24)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_14336_5120_Geometry,
                                         Nvfp4SlicedInstance<32, 4, 1>>;
    if (tokens <= 32)
        return nvfp4_linear_a16_mma<nvfp4proj_14336_5120_Geometry,
                                    Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>>;
    if (tokens <= 64)
        return nvfp4_linear_a16_mma<nvfp4proj_14336_5120_Geometry,
                                    Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>;
    if (tokens <= 128)
        return nvfp4_linear_a16_mma<nvfp4proj_14336_5120_Geometry,
                                    Nvfp4A16MmaSchedule<64, 64, 64, 32, 16, 2, 2>>;
    return nvfp4_linear_a16_mma<nvfp4proj_14336_5120_Geometry,
                                Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}

void nvfp4proj_14336_5120_launch_a16(const Tensor& x, const Weight& w, Tensor& y,
                                     cudaStream_t stream) {
    nvfp4proj_14336_5120_select_a16(x.ne[1])(x, w, y, stream);
}

Nvfp4A4Route nvfp4proj_14336_5120_select_a4(std::int32_t tokens) {
    if (tokens >= 1024) return nvfp4_a4_tma_route<Nvfp4GeometryId::N14336K5120>();
    if (tokens >= 512)
        return nvfp4_a4_tma_route<Nvfp4GeometryId::N14336K5120, Nvfp4ScaleLayout::Tiled128>();
    if (tokens <= 64)
        return nvfp4_a4_mma_route<nvfp4proj_14336_5120_Geometry, nvfp4proj_14336_5120_T32R64>();
    if (tokens <= 96)
        return nvfp4_a4_mma_route<nvfp4proj_14336_5120_Geometry, nvfp4proj_14336_5120_T32R128>();
    if (tokens <= 128)
        return nvfp4_a4_mma_route<nvfp4proj_14336_5120_Geometry,
                                  nvfp4proj_14336_5120_T128R128Pipelined>();
    if (tokens <= 192)
        return nvfp4_a4_mma_route<nvfp4proj_14336_5120_Geometry, nvfp4proj_14336_5120_T64R128>();
    if (tokens <= 384)
        return nvfp4_a4_mma_route<nvfp4proj_14336_5120_Geometry,
                                  nvfp4proj_14336_5120_T128R128Resident>();
    if (tokens <= 512)
        return nvfp4_a4_mma_route<nvfp4proj_14336_5120_Geometry,
                                  nvfp4proj_14336_5120_T128R128Pipelined>();
    return nvfp4_a4_mma_route<nvfp4proj_14336_5120_Geometry,
                              nvfp4proj_14336_5120_T128R128Resident>();
}

bool nvfp4proj_14336_5120_uses_a4(std::int32_t, std::int32_t max_tokens) { return max_tokens >= 4; }

const Nvfp4LinearShape kNvfp4N14336K5120{14336, 5120, nvfp4proj_14336_5120_launch_a16,
                                         launch_nvfp4_a4<nvfp4proj_14336_5120_select_a4>,
                                         nvfp4proj_14336_5120_uses_a4};
using nvfp4proj_16384_5120_Geometry = Nvfp4Geometry<16384, 5120>;
using nvfp4proj_16384_5120_Gemv =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using nvfp4proj_16384_5120_C2 =
    Nvfp4A16SimtSchedule<4, 1, 2, 16, 2, 1, Nvfp4SimtActivationAccess::SharedPhase,
                         Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                         Nvfp4SimtBlockOrder::RowsContiguous, 1>;
using nvfp4proj_16384_5120_T32R64            = Nvfp4A4MmaSchedule<32, 64, 256, 2, 4, 2, 2>;
using nvfp4proj_16384_5120_T32R128           = Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>;
using nvfp4proj_16384_5120_T64R128           = Nvfp4A4MmaSchedule<64, 128, 256, 4, 2, 2, 1>;
using nvfp4proj_16384_5120_T128R128Pipelined = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>;
using nvfp4proj_16384_5120_T128R128Resident  = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>;

Nvfp4Launch nvfp4proj_16384_5120_select_a16(int tokens) {
    if (tokens <= 8)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_16384_5120_Geometry,
                                         Nvfp4SlicedInstance<8, 8, 2>>;
    // DFH (temporary DivergeHunt pin): the 8-token-tile A16 sliced instance keeps
    // per-token numerics identical to the decode round through the batched verify width.
    if (tokens <= 16)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_16384_5120_Geometry,
                                         Nvfp4SlicedInstance<8, 8, 2>>;
    if (tokens <= 16)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_16384_5120_Geometry,
                                         Nvfp4SlicedInstance<16, 8, 2>>;
    if (tokens <= 24)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_16384_5120_Geometry,
                                         Nvfp4SlicedInstance<32, 8, 1>>;
    if (tokens <= 32)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_16384_5120_Geometry,
                                         Nvfp4SlicedInstance<32, 8, 2>>;
    if (tokens <= 64)
        return nvfp4_linear_a16_mma<nvfp4proj_16384_5120_Geometry,
                                    Nvfp4A16MmaSchedule<64, 64, 64, 32, 16, 2, 2>>;
    if (tokens <= 96)
        return nvfp4_linear_a16_mma<nvfp4proj_16384_5120_Geometry,
                                    Nvfp4A16MmaSchedule<64, 96, 128, 64, 16, 1, 2>>;
    return nvfp4_linear_a16_mma<nvfp4proj_16384_5120_Geometry,
                                Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}

void nvfp4proj_16384_5120_launch_a16(const Tensor& x, const Weight& w, Tensor& y,
                                     cudaStream_t stream) {
    nvfp4proj_16384_5120_select_a16(x.ne[1])(x, w, y, stream);
}

Nvfp4A4Route nvfp4proj_16384_5120_select_a4(std::int32_t tokens) {
    if (tokens >= 512) return nvfp4_a4_tma_route<Nvfp4GeometryId::N16384K5120>();
    if (tokens <= 32)
        return nvfp4_a4_mma_route<nvfp4proj_16384_5120_Geometry, nvfp4proj_16384_5120_T32R64>();
    if (tokens <= 64)
        return nvfp4_a4_mma_route<nvfp4proj_16384_5120_Geometry, nvfp4proj_16384_5120_T32R128>();
    if (tokens <= 96)
        return nvfp4_a4_mma_route<nvfp4proj_16384_5120_Geometry, nvfp4proj_16384_5120_T32R128>();
    if (tokens <= 128)
        return nvfp4_a4_mma_route<nvfp4proj_16384_5120_Geometry,
                                  nvfp4proj_16384_5120_T128R128Pipelined>();
    if (tokens <= 192)
        return nvfp4_a4_mma_route<nvfp4proj_16384_5120_Geometry, nvfp4proj_16384_5120_T64R128>();
    return nvfp4_a4_mma_route<nvfp4proj_16384_5120_Geometry,
                              nvfp4proj_16384_5120_T128R128Resident>();
}

bool nvfp4proj_16384_5120_uses_a4(std::int32_t, std::int32_t) { return true; }

const Nvfp4LinearShape kNvfp4N16384K5120{16384, 5120, nvfp4proj_16384_5120_launch_a16,
                                         launch_nvfp4_a4<nvfp4proj_16384_5120_select_a4>,
                                         nvfp4proj_16384_5120_uses_a4};
using nvfp4proj_17408_5120_Geometry = Nvfp4Geometry<17408, 5120>;
using nvfp4proj_17408_5120_Gemv =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using nvfp4proj_17408_5120_C2 =
    Nvfp4A16SimtSchedule<8, 1, 2, 16, 2, 1, Nvfp4SimtActivationAccess::SharedPhase,
                         Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                         Nvfp4SimtBlockOrder::RowsContiguous, 1>;
using nvfp4proj_17408_5120_T32R128           = Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>;
using nvfp4proj_17408_5120_T64R128           = Nvfp4A4MmaSchedule<64, 128, 256, 4, 4, 2, 1>;
using nvfp4proj_17408_5120_T128R128Pipelined = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>;
using nvfp4proj_17408_5120_T128R128Resident  = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>;

Nvfp4Launch nvfp4proj_17408_5120_select_a16(int tokens) {
    if (tokens <= 8)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_17408_5120_Geometry,
                                         Nvfp4SlicedInstance<8, 8, 2>>;
    // DFH (temporary DivergeHunt pin): the 8-token-tile A16 sliced instance keeps
    // per-token numerics identical to the decode round through the batched verify width.
    if (tokens <= 16)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_17408_5120_Geometry,
                                         Nvfp4SlicedInstance<8, 8, 2>>;
    if (tokens <= 16)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_17408_5120_Geometry,
                                         Nvfp4SlicedInstance<16, 8, 2>>;
    if (tokens <= 24)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_17408_5120_Geometry,
                                         Nvfp4SlicedInstance<32, 4, 1>>;
    if (tokens <= 32)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_17408_5120_Geometry,
                                         Nvfp4SlicedInstance<32, 4, 2>>;
    if (tokens <= 64)
        return nvfp4_linear_a16_mma<nvfp4proj_17408_5120_Geometry,
                                    Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>;
    if (tokens <= 96)
        return nvfp4_linear_a16_mma<nvfp4proj_17408_5120_Geometry,
                                    Nvfp4A16MmaSchedule<64, 96, 128, 64, 16, 1, 2>>;
    return nvfp4_linear_a16_mma<nvfp4proj_17408_5120_Geometry,
                                Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}

void nvfp4proj_17408_5120_launch_a16(const Tensor& x, const Weight& w, Tensor& y,
                                     cudaStream_t stream) {
    nvfp4proj_17408_5120_select_a16(x.ne[1])(x, w, y, stream);
}

Nvfp4A4Route nvfp4proj_17408_5120_select_a4(std::int32_t tokens) {
    if (tokens >= 256) return nvfp4_a4_tma_route<Nvfp4GeometryId::N34816K5120>();
    if (tokens <= 32)
        return nvfp4_a4_mma_route<nvfp4proj_17408_5120_Geometry, nvfp4proj_17408_5120_T32R128>();
    if (tokens <= 64)
        return nvfp4_a4_mma_route<nvfp4proj_17408_5120_Geometry, nvfp4proj_17408_5120_T64R128>();
    if (tokens <= 128)
        return nvfp4_a4_mma_route<nvfp4proj_17408_5120_Geometry,
                                  nvfp4proj_17408_5120_T128R128Pipelined>();
    return nvfp4_a4_mma_route<nvfp4proj_17408_5120_Geometry,
                              nvfp4proj_17408_5120_T128R128Resident>();
}

bool nvfp4proj_17408_5120_uses_a4(std::int32_t, std::int32_t) { return true; }

const Nvfp4LinearShape kNvfp4N17408K5120{17408, 5120, nvfp4proj_17408_5120_launch_a16,
                                         launch_nvfp4_a4<nvfp4proj_17408_5120_select_a4>,
                                         nvfp4proj_17408_5120_uses_a4};
using nvfp4proj_34816_5120_Geometry = Nvfp4Geometry<34816, 5120>;
using nvfp4proj_34816_5120_Gemv =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using nvfp4proj_34816_5120_C2 =
    Nvfp4A16SimtSchedule<8, 1, 2, 16, 2, 1, Nvfp4SimtActivationAccess::SharedPhase,
                         Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                         Nvfp4SimtBlockOrder::RowsContiguous, 1>;
using nvfp4proj_34816_5120_T32R128           = Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>;
using nvfp4proj_34816_5120_T64R128           = Nvfp4A4MmaSchedule<64, 128, 256, 4, 4, 2, 1>;
using nvfp4proj_34816_5120_T128R128Pipelined = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>;
using nvfp4proj_34816_5120_T128R128Resident  = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>;

Nvfp4Launch nvfp4proj_34816_5120_select_a16(int tokens) {
    if (tokens <= 8)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_34816_5120_Geometry,
                                         Nvfp4SlicedInstance<8, 8, 2>>;
    // DFH (temporary DivergeHunt pin): the 8-token-tile A16 sliced instance keeps
    // per-token numerics identical to the decode round through the batched verify width.
    if (tokens <= 16)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_34816_5120_Geometry,
                                         Nvfp4SlicedInstance<8, 8, 2>>;
    if (tokens <= 16)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_34816_5120_Geometry,
                                         Nvfp4SlicedInstance<16, 8, 2>>;
    if (tokens <= 24)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_34816_5120_Geometry,
                                         Nvfp4SlicedInstance<32, 4, 1>>;
    if (tokens <= 32)
        return nvfp4_linear_a16_sliced_k<nvfp4proj_34816_5120_Geometry,
                                         Nvfp4SlicedInstance<32, 4, 2>>;
    if (tokens <= 64)
        return nvfp4_linear_a16_mma<nvfp4proj_34816_5120_Geometry,
                                    Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>;
    if (tokens <= 96)
        return nvfp4_linear_a16_mma<nvfp4proj_34816_5120_Geometry,
                                    Nvfp4A16MmaSchedule<64, 96, 128, 64, 16, 1, 2>>;
    return nvfp4_linear_a16_mma<nvfp4proj_34816_5120_Geometry,
                                Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}

void nvfp4proj_34816_5120_launch_a16(const Tensor& x, const Weight& w, Tensor& y,
                                     cudaStream_t stream) {
    nvfp4proj_34816_5120_select_a16(x.ne[1])(x, w, y, stream);
}

Nvfp4A4Route nvfp4proj_34816_5120_select_a4(std::int32_t tokens) {
    if (tokens >= 256) return nvfp4_a4_tma_route<Nvfp4GeometryId::N34816K5120>();
    if (tokens <= 32)
        return nvfp4_a4_mma_route<nvfp4proj_34816_5120_Geometry, nvfp4proj_34816_5120_T32R128>();
    if (tokens <= 64)
        return nvfp4_a4_mma_route<nvfp4proj_34816_5120_Geometry, nvfp4proj_34816_5120_T64R128>();
    if (tokens <= 128)
        return nvfp4_a4_mma_route<nvfp4proj_34816_5120_Geometry,
                                  nvfp4proj_34816_5120_T128R128Pipelined>();
    return nvfp4_a4_mma_route<nvfp4proj_34816_5120_Geometry,
                              nvfp4proj_34816_5120_T128R128Resident>();
}

bool nvfp4proj_34816_5120_uses_a4(std::int32_t, std::int32_t) { return true; }

const Nvfp4LinearShape kNvfp4N34816K5120{34816, 5120, nvfp4proj_34816_5120_launch_a16,
                                         launch_nvfp4_a4<nvfp4proj_34816_5120_select_a4>,
                                         nvfp4proj_34816_5120_uses_a4};
constexpr LinearShapeRow<const Nvfp4LinearShape*> kShapeRows[] = {
#if NINFER_TARGET_SPARK
    {12288, 4096, &kNvfp4N12288K4096}, {4096, 6144, &kNvfp4N4096K6144},
#endif
    {14336, 5120, &kNvfp4N14336K5120}, {16384, 5120, &kNvfp4N16384K5120},
    {34816, 5120, &kNvfp4N34816K5120}, {5120, 6144, &kNvfp4N5120K6144},
    {5120, 17408, &kNvfp4N5120K17408}, {17408, 5120, &kNvfp4N17408K5120},
    {8704, 5120, &kNvfp4N8704K5120},   {5120, 8704, &kNvfp4N5120K8704},
};
constexpr LinearShapeTable<const Nvfp4LinearShape*> kShapes{kShapeRows};

std::span<const LinearShapeRow<const Nvfp4LinearShape*>> nvfp4_shape_rows() {
    return kShapes.rows();
}
} // namespace ninfer::ops::detail
