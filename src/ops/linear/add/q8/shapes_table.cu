// Q8 linear_add shape table: one row per geometry.
#include "ops/linear/common/shape_table.h"
#include "ops/linear/add/dispatch.h"
#include "ops/linear/add/q8/launch.cuh"
#include <array>
#include <utility>

namespace ninfer::ops::detail {
LinearAddLaunch addq8_2048_4096_select_medium(std::int32_t tokens) {
    if (tokens <= 64)
        return launch_q8_add_grouped<
            Q8A16GroupedSlicedKMmaSchedule<64, 8, 4, 1, 1, 4096, Cache::cg, Cache::cg, false>>;
    if (tokens <= 65)
        return launch_q8_add_grouped<
            Q8A16GroupedSlicedKMmaSchedule<80, 8, 2, 1, 1, 4096, Cache::cg, Cache::cg, false>>;
    if (tokens <= 72)
        return launch_q8_add_grouped<
            Q8A16GroupedSlicedKMmaSchedule<72, 8, 3, 1, 1, 4096, Cache::cg, Cache::cg, false>>;
    if (tokens <= 80)
        return launch_q8_add_grouped<
            Q8A16GroupedSlicedKMmaSchedule<80, 8, 2, 1, 1, 4096, Cache::cg, Cache::cg, false>>;
    if (tokens <= 96)
        return launch_q8_add_grouped<
            Q8A16GroupedSlicedKMmaSchedule<96, 4, 6, 1, 1, 4096, Cache::cg, Cache::cg, false>>;
    if (tokens <= 112)
        return launch_q8_add_grouped<
            Q8A16GroupedSlicedKMmaSchedule<112, 4, 7, 1, 1, 4096, Cache::cg, Cache::cg, false>>;
    if (tokens <= 120)
        return launch_q8_add_grouped<
            Q8A16GroupedSlicedKMmaSchedule<120, 4, 5, 1, 1, 4096, Cache::cg, Cache::cg, false>>;
    if (tokens <= 125)
        return launch_q8_add_grouped<
            Q8A16GroupedSlicedKMmaSchedule<128, 4, 4, 1, 1, 4096, Cache::cg, Cache::cg, false>>;
    return launch_q8_add_grouped<
        Q8A16GroupedSlicedKMmaSchedule<128, 4, 8, 1, 1, 4096, Cache::cg, Cache::cg, false>>;
}

inline constexpr LinearShapeBand<LinearAddLaunch> addq8_bands_n2048_k4096[] = {
    {640, launch_q8_add_mma<Q8A16MmaSchedule<32, 128, 64, 32, 16, 2, 2>>},
    {0, launch_q8_add_mma<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>},
};

LinearAddLaunch select_q8_linear_add_n2048_k4096(std::int32_t tokens) {
    if (tokens <= 128) return addq8_2048_4096_select_medium(tokens);
    return select_linear_band<LinearAddLaunch, &addq8_bands_n2048_k4096[0]>(tokens);
}

LinearAddLaunch addq8_2048_6144_select_medium(std::int32_t tokens) {
    if (tokens <= 64)
        return launch_q8_add_grouped<
            Q8A16GroupedSlicedKMmaSchedule<64, 8, 4, 1, 1, 6144, Cache::cg, Cache::cg, false>>;
    if (tokens <= 65)
        return launch_q8_add_grouped<
            Q8A16GroupedSlicedKMmaSchedule<80, 8, 2, 1, 1, 6144, Cache::cg, Cache::cg, false>>;
    if (tokens <= 72)
        return launch_q8_add_grouped<
            Q8A16GroupedSlicedKMmaSchedule<72, 8, 3, 1, 1, 6144, Cache::cg, Cache::cg, false>>;
    if (tokens <= 80)
        return launch_q8_add_grouped<
            Q8A16GroupedSlicedKMmaSchedule<80, 8, 2, 1, 1, 6144, Cache::cg, Cache::cg, false>>;
    if (tokens <= 96)
        return launch_q8_add_grouped<
            Q8A16GroupedSlicedKMmaSchedule<96, 4, 6, 1, 1, 6144, Cache::cg, Cache::cg, false>>;
    if (tokens <= 112)
        return launch_q8_add_grouped<
            Q8A16GroupedSlicedKMmaSchedule<112, 4, 7, 1, 1, 6144, Cache::cg, Cache::cg, false>>;
    if (tokens <= 120)
        return launch_q8_add_grouped<
            Q8A16GroupedSlicedKMmaSchedule<120, 4, 5, 1, 1, 6144, Cache::cg, Cache::cg, false>>;
    if (tokens <= 125)
        return launch_q8_add_grouped<
            Q8A16GroupedSlicedKMmaSchedule<128, 4, 4, 1, 1, 6144, Cache::cg, Cache::cg, false>>;
    return launch_q8_add_grouped<
        Q8A16GroupedSlicedKMmaSchedule<128, 4, 8, 1, 1, 6144, Cache::cg, Cache::cg, false>>;
}

inline constexpr LinearShapeBand<LinearAddLaunch> addq8_bands_n2048_k6144[] = {
    {191, launch_q8_add_mma<Q8A16MmaSchedule<32, 128, 64, 32, 16, 2, 2>>},
    {192, launch_q8_add_mma<Q8A16MmaSchedule<32, 96, 64, 32, 16, 2, 2>>},
    {256, launch_q8_add_mma<Q8A16MmaSchedule<32, 128, 64, 32, 16, 2, 2>>},
    {384, launch_q8_add_mma<Q8A16MmaSchedule<32, 64, 64, 32, 16, 2, 3>>},
    {399, launch_q8_add_mma<Q8A16MmaSchedule<32, 96, 64, 32, 16, 2, 2>>},
    {400, launch_q8_add_mma<Q8A16MmaSchedule<32, 80, 64, 32, 16, 2, 3>>},
    {447, launch_q8_add_mma<Q8A16MmaSchedule<32, 96, 64, 32, 16, 2, 2>>},
    {448, launch_q8_add_mma<Q8A16MmaSchedule<32, 64, 64, 32, 16, 2, 3>>},
    {480, launch_q8_add_mma<Q8A16MmaSchedule<32, 96, 64, 32, 16, 2, 2>>},
    {640, launch_q8_add_mma<Q8A16MmaSchedule<32, 128, 64, 32, 16, 2, 2>>},
    {672, launch_q8_add_mma<Q8A16MmaSchedule<48, 96, 64, 48, 16, 2, 2>>},
    {704, launch_q8_add_mma<Q8A16MmaSchedule<48, 64, 64, 48, 16, 2, 3>>},
    {784, launch_q8_add_mma<Q8A16MmaSchedule<48, 112, 64, 48, 16, 2, 2>>},
    {896, launch_q8_add_mma<Q8A16MmaSchedule<48, 128, 64, 48, 16, 2, 2>>},
    {960, launch_q8_add_mma<Q8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>},
    {1023, launch_q8_add_mma<Q8A16MmaSchedule<64, 112, 64, 64, 16, 2, 2>>},
    {1024, launch_q8_add_mma<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>},
    {1120, launch_q8_add_mma<Q8A16MmaSchedule<64, 112, 64, 64, 16, 2, 2>>},
    {1280, launch_q8_add_mma<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>},
    {1344, launch_q8_add_mma<Q8A16MmaSchedule<128, 64, 64, 64, 16, 2, 2>>},
    {1408, launch_q8_add_mma<Q8A16MmaSchedule<48, 128, 64, 48, 16, 2, 2>>},
    {1680, launch_q8_add_mma<Q8A16MmaSchedule<128, 80, 64, 64, 16, 2, 2>>},
    {1791, launch_q8_add_mma<Q8A16MmaSchedule<48, 128, 64, 48, 16, 2, 2>>},
    {1792, launch_q8_add_mma<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>},
    {1919, launch_q8_add_mma<Q8A16MmaSchedule<48, 128, 64, 48, 16, 2, 2>>},
    {1920, launch_q8_add_mma<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>},
    {2016, launch_q8_add_mma<Q8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>},
    {2047, launch_q8_add_mma<Q8A16MmaSchedule<64, 112, 64, 64, 16, 2, 2>>},
    {2048, launch_q8_add_mma<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>},
    {0, launch_q8_add_mma<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>},
};

LinearAddLaunch select_q8_linear_add_n2048_k6144(std::int32_t tokens) {
    if (tokens <= 128) return addq8_2048_6144_select_medium(tokens);
    return select_linear_band<LinearAddLaunch, &addq8_bands_n2048_k6144[0]>(tokens);
}

using addq8_5120_3072_Access = Q8ScaleAccess;
using addq8_5120_3072_Stage  = Q8ActivationStage;

template <int Capacity, class Schedule>
void addq8_5120_3072_launch_sliced(const Tensor& x, const Weight& w, Tensor& out,
                                   cudaStream_t stream) {
    launch_q8_add_sliced<typename Schedule::template with_problem<3072, Capacity>>(x, w, out,
                                                                                   stream);
}

LinearAddLaunch select_q8_linear_add_n5120_k3072(std::int32_t tokens) {
    // attention output's fused residual add at tensor-parallel width 2: the 5120x6144 Columns shard
    // halves K, so the rank presents 5120x3072. It is registered with the mlp/down shard because
    // both are the same Columns-halving and the lane presents them together.
    //
    // The ladder is N5120K17408's, and that is a derivation rather than a copy: every band is
    // chosen from (rows / kBlockRows) * ceil(tokens / BlockTokens) against the tuned wave, and that
    // expression mentions neither K nor the row count -- kBlockRows is the schedule family's fixed
    // 16-row tile. K only sets how many 512-wide K tiles each CTA walks (6 here, against the
    // parent's 34), so the bands transfer unchanged. The MTP draft block's hot band is T<=4, which
    // the first band covers.
    if (tokens > 64)
        return launch_q8_add_grouped<
            Q8A16GroupedSlicedKMmaSchedule<128, 2, 4, 1, 1, 3072, Cache::cg, Cache::cg, true>>;
    using C4  = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, addq8_5120_3072_Access::Direct, Cache::ca,
                                        Cache::cg, addq8_5120_3072_Stage::RuntimeActive>;
    using C8  = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, addq8_5120_3072_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_3072_Stage::RuntimeActive>;
    using C16 = Q8A16SlicedKMmaSchedule<16, 8, 1, 2, addq8_5120_3072_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_3072_Stage::ActiveOnly>;
    using C24 = Q8A16SlicedKMmaSchedule<24, 8, 1, 2, addq8_5120_3072_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_3072_Stage::RuntimeActive>;
    using C32 = Q8A16SlicedKMmaSchedule<32, 8, 1, 2, addq8_5120_3072_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_3072_Stage::RuntimeActive>;
    using C40 = Q8A16SlicedKMmaSchedule<40, 4, 1, 3, addq8_5120_3072_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_3072_Stage::RuntimeActive>;
    using C48 = Q8A16SlicedKMmaSchedule<48, 4, 1, 3, addq8_5120_3072_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_3072_Stage::ActiveOnly>;
    using C56 = Q8A16SlicedKMmaSchedule<56, 4, 1, 3, addq8_5120_3072_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_3072_Stage::ActiveOnly>;
    using C64 = Q8A16SlicedKMmaSchedule<64, 4, 1, 3, addq8_5120_3072_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_3072_Stage::ActiveOnly>;
    if (tokens <= 8) return addq8_5120_3072_launch_sliced<8, C8>;
    if (tokens <= 16) return addq8_5120_3072_launch_sliced<16, C16>;
    if (tokens <= 24) return addq8_5120_3072_launch_sliced<24, C24>;
    if (tokens <= 32) return addq8_5120_3072_launch_sliced<32, C32>;
    if (tokens <= 40) return addq8_5120_3072_launch_sliced<40, C40>;
    if (tokens <= 48) return addq8_5120_3072_launch_sliced<48, C48>;
    if (tokens <= 56) return addq8_5120_3072_launch_sliced<56, C56>;
    return addq8_5120_3072_launch_sliced<64, C64>;
}

using addq8_5120_6144_Access = Q8ScaleAccess;
using addq8_5120_6144_Stage  = Q8ActivationStage;

template <int Capacity, class Schedule>
void addq8_5120_6144_launch_sliced(const Tensor& x, const Weight& w, Tensor& out,
                                   cudaStream_t stream) {
    launch_q8_add_sliced<typename Schedule::template with_problem<6144, Capacity>>(x, w, out,
                                                                                   stream);
}

LinearAddLaunch select_q8_linear_add_n5120_k6144(std::int32_t tokens) {
    if (tokens > 64)
        return launch_q8_add_grouped<
            Q8A16GroupedSlicedKMmaSchedule<128, 2, 4, 1, 1, 6144, Cache::cg, Cache::cg, true>>;
    using C4  = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, addq8_5120_6144_Access::Direct, Cache::ca,
                                        Cache::cg, addq8_5120_6144_Stage::RuntimeActive>;
    using C8  = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, addq8_5120_6144_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_6144_Stage::RuntimeActive>;
    using C16 = Q8A16SlicedKMmaSchedule<16, 8, 1, 2, addq8_5120_6144_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_6144_Stage::PaddedZero>;
    using C24 = Q8A16SlicedKMmaSchedule<24, 8, 1, 2, addq8_5120_6144_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_6144_Stage::PaddedZero>;
    using C32 = Q8A16SlicedKMmaSchedule<32, 8, 1, 2, addq8_5120_6144_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_6144_Stage::RuntimeActive>;
    using C40 = Q8A16SlicedKMmaSchedule<40, 4, 1, 2, addq8_5120_6144_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_6144_Stage::PaddedZero>;
    using C48 = Q8A16SlicedKMmaSchedule<48, 4, 1, 2, addq8_5120_6144_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_6144_Stage::PaddedZero>;
    using C56 = Q8A16SlicedKMmaSchedule<56, 4, 1, 2, addq8_5120_6144_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_6144_Stage::PaddedZero>;
    using C64 = Q8A16SlicedKMmaSchedule<64, 4, 1, 2, addq8_5120_6144_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_6144_Stage::PaddedZero>;
    if (tokens <= 8) return addq8_5120_6144_launch_sliced<8, C8>;
    if (tokens <= 16) return addq8_5120_6144_launch_sliced<16, C16>;
    if (tokens <= 24) return addq8_5120_6144_launch_sliced<24, C24>;
    if (tokens <= 32) return addq8_5120_6144_launch_sliced<32, C32>;
    if (tokens <= 40) return addq8_5120_6144_launch_sliced<40, C40>;
    if (tokens <= 48) return addq8_5120_6144_launch_sliced<48, C48>;
    if (tokens <= 56) return addq8_5120_6144_launch_sliced<56, C56>;
    return addq8_5120_6144_launch_sliced<64, C64>;
}

using addq8_5120_8704_Access = Q8ScaleAccess;
using addq8_5120_8704_Stage  = Q8ActivationStage;

template <int Capacity, class Schedule>
void addq8_5120_8704_launch_sliced(const Tensor& x, const Weight& w, Tensor& out,
                                   cudaStream_t stream) {
    launch_q8_add_sliced<typename Schedule::template with_problem<8704, Capacity>>(x, w, out,
                                                                                   stream);
}

LinearAddLaunch select_q8_linear_add_n5120_k8704(std::int32_t tokens) {
    // mlp/down's fused residual add at tensor-parallel width 2: the 5120x17408 Columns shard halves
    // K, so the rank presents 5120x8704 where width 1 presents 5120x17408. The MTP draft block
    // reaches it, which is why a width-2 MTP round refused here.
    //
    // The ladder is N5120K17408's, and that is a derivation rather than a copy: every band is
    // chosen from (rows / kBlockRows) * ceil(tokens / BlockTokens) against the tuned wave, and that
    // expression mentions neither K nor the row count -- kBlockRows is the schedule family's fixed
    // 16-row tile. K only sets how many 512-wide K tiles each CTA walks (17 here, against the
    // parent's 34), so the bands transfer unchanged. The MTP draft block's hot band is T<=4, which
    // the first band covers.
    if (tokens > 64)
        return launch_q8_add_grouped<
            Q8A16GroupedSlicedKMmaSchedule<128, 2, 4, 1, 1, 8704, Cache::cg, Cache::cg, true>>;
    using C4  = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, addq8_5120_8704_Access::Direct, Cache::ca,
                                        Cache::cg, addq8_5120_8704_Stage::RuntimeActive>;
    using C8  = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, addq8_5120_8704_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_8704_Stage::RuntimeActive>;
    using C16 = Q8A16SlicedKMmaSchedule<16, 8, 1, 2, addq8_5120_8704_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_8704_Stage::ActiveOnly>;
    using C24 = Q8A16SlicedKMmaSchedule<24, 8, 1, 2, addq8_5120_8704_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_8704_Stage::RuntimeActive>;
    using C32 = Q8A16SlicedKMmaSchedule<32, 8, 1, 2, addq8_5120_8704_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_8704_Stage::RuntimeActive>;
    using C40 = Q8A16SlicedKMmaSchedule<40, 4, 1, 3, addq8_5120_8704_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_8704_Stage::RuntimeActive>;
    using C48 = Q8A16SlicedKMmaSchedule<48, 4, 1, 3, addq8_5120_8704_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_8704_Stage::ActiveOnly>;
    using C56 = Q8A16SlicedKMmaSchedule<56, 4, 1, 3, addq8_5120_8704_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_8704_Stage::ActiveOnly>;
    using C64 = Q8A16SlicedKMmaSchedule<64, 4, 1, 3, addq8_5120_8704_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_8704_Stage::ActiveOnly>;
    if (tokens <= 8) return addq8_5120_8704_launch_sliced<8, C8>;
    if (tokens <= 16) return addq8_5120_8704_launch_sliced<16, C16>;
    if (tokens <= 24) return addq8_5120_8704_launch_sliced<24, C24>;
    if (tokens <= 32) return addq8_5120_8704_launch_sliced<32, C32>;
    if (tokens <= 40) return addq8_5120_8704_launch_sliced<40, C40>;
    if (tokens <= 48) return addq8_5120_8704_launch_sliced<48, C48>;
    if (tokens <= 56) return addq8_5120_8704_launch_sliced<56, C56>;
    return addq8_5120_8704_launch_sliced<64, C64>;
}

using addq8_5120_17408_Access = Q8ScaleAccess;
using addq8_5120_17408_Stage  = Q8ActivationStage;

template <int Capacity, class Schedule>
void addq8_5120_17408_launch_sliced(const Tensor& x, const Weight& w, Tensor& out,
                                    cudaStream_t stream) {
    launch_q8_add_sliced<typename Schedule::template with_problem<17408, Capacity>>(x, w, out,
                                                                                    stream);
}

LinearAddLaunch select_q8_linear_add_n5120_k17408(std::int32_t tokens) {
    if (tokens > 64)
        return launch_q8_add_grouped<
            Q8A16GroupedSlicedKMmaSchedule<128, 2, 4, 1, 1, 17408, Cache::cg, Cache::cg, true>>;
    using C4  = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, addq8_5120_17408_Access::Direct, Cache::ca,
                                        Cache::cg, addq8_5120_17408_Stage::RuntimeActive>;
    using C8  = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, addq8_5120_17408_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_17408_Stage::RuntimeActive>;
    using C16 = Q8A16SlicedKMmaSchedule<16, 8, 1, 2, addq8_5120_17408_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_17408_Stage::ActiveOnly>;
    using C24 = Q8A16SlicedKMmaSchedule<24, 8, 1, 2, addq8_5120_17408_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_17408_Stage::RuntimeActive>;
    using C32 = Q8A16SlicedKMmaSchedule<32, 8, 1, 2, addq8_5120_17408_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_17408_Stage::RuntimeActive>;
    using C40 = Q8A16SlicedKMmaSchedule<40, 4, 1, 3, addq8_5120_17408_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_17408_Stage::RuntimeActive>;
    using C48 = Q8A16SlicedKMmaSchedule<48, 4, 1, 3, addq8_5120_17408_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_17408_Stage::ActiveOnly>;
    using C56 = Q8A16SlicedKMmaSchedule<56, 4, 1, 3, addq8_5120_17408_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_17408_Stage::ActiveOnly>;
    using C64 = Q8A16SlicedKMmaSchedule<64, 4, 1, 3, addq8_5120_17408_Access::Shared, Cache::ca,
                                        Cache::cg, addq8_5120_17408_Stage::ActiveOnly>;
    if (tokens <= 8) return addq8_5120_17408_launch_sliced<8, C8>;
    if (tokens <= 16) return addq8_5120_17408_launch_sliced<16, C16>;
    if (tokens <= 24) return addq8_5120_17408_launch_sliced<24, C24>;
    if (tokens <= 32) return addq8_5120_17408_launch_sliced<32, C32>;
    if (tokens <= 40) return addq8_5120_17408_launch_sliced<40, C40>;
    if (tokens <= 48) return addq8_5120_17408_launch_sliced<48, C48>;
    if (tokens <= 56) return addq8_5120_17408_launch_sliced<56, C56>;
    return addq8_5120_17408_launch_sliced<64, C64>;
}

constexpr LinearShapeRow<LinearAddSelector> kShapeRows[] = {
    {2048, 4096, select_q8_linear_add_n2048_k4096},
    {2048, 6144, select_q8_linear_add_n2048_k6144},
    {5120, 6144, select_q8_linear_add_n5120_k6144},
    {5120, 17408, select_q8_linear_add_n5120_k17408},
    {5120, 8704, select_q8_linear_add_n5120_k8704},
    {5120, 3072, select_q8_linear_add_n5120_k3072},
};
constexpr LinearShapeTable<LinearAddSelector> kShapes{kShapeRows};

std::span<const LinearShapeRow<LinearAddSelector>> q8_add_shape_rows() { return kShapes.rows(); }
} // namespace ninfer::ops::detail
