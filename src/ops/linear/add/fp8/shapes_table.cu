// FP8 linear_add shape table: one row per geometry.
#include "ops/linear/common/shape_table.h"
#include "ops/linear/add/fp8/dispatch.h"
#include "ops/linear/add/fp8/launch.cuh"

namespace ninfer::ops::detail {
template <class S, int T = 0, bool Exact = false>
using addfp8_5120_3072_Instance = Fp8ScheduleInstance<S, 3072, T, Exact>;

LinearAddLaunch addfp8_5120_3072_select_a16(int tokens) {
    if (tokens <= 16)
        return launch_fp8_add_sliced_k_mma<addfp8_5120_3072_Instance<Fp8SlicedInstance<16, 8, 2>>>;
    if (tokens <= 32)
        return launch_fp8_add_sliced_k_mma<addfp8_5120_3072_Instance<Fp8SlicedInstance<16, 4, 2>>>;
    if (tokens <= 64)
        return launch_fp8_add_sliced_k_mma<addfp8_5120_3072_Instance<Fp8SlicedInstance<32, 4, 1>>>;
    if (tokens <= 128)
        return launch_fp8_add_mma<
            addfp8_5120_3072_Instance<Fp8A16MmaSchedule<64, 64, 128, 32, 16, 2, 2>>>;
    return launch_fp8_add_mma<
        addfp8_5120_3072_Instance<Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>>;
}

using addfp8_5120_3072_SmallTile = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
using addfp8_5120_3072_MidTile   = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
using addfp8_5120_3072_MidBulk =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>, 170, 4, 8>;
using addfp8_5120_3072_Bulk =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>, 170, 4, 8>;

Fp8LinearAddPlan select_fp8_add_n5120_k3072(LinearPolicy policy, std::int32_t tokens) {
    if (!allows_a8(policy) || tokens < 17) return {addfp8_5120_3072_select_a16(tokens)};
    const std::size_t partial_bytes = tokens > 768   ? addfp8_5120_3072_Bulk::kPartialBytes
                                      : tokens > 192 ? addfp8_5120_3072_MidBulk::kPartialBytes
                                                     : 0;
    if (tokens <= 64)
        return {nullptr, launch_fp8_add_a8<addfp8_5120_3072_Instance<addfp8_5120_3072_SmallTile>>,
                partial_bytes};
    if (tokens <= 128)
        return {nullptr, launch_fp8_add_a8<addfp8_5120_3072_Instance<Fp8A8T64R64K128>>,
                partial_bytes};
    if (tokens <= 192)
        return {nullptr, launch_fp8_add_a8<addfp8_5120_3072_Instance<addfp8_5120_3072_MidTile>>,
                partial_bytes};
    if (tokens <= 768)
        return {nullptr, launch_fp8_add_a8<addfp8_5120_3072_Instance<addfp8_5120_3072_MidBulk>>,
                partial_bytes};
    return {nullptr, launch_fp8_add_a8<addfp8_5120_3072_Instance<addfp8_5120_3072_Bulk>>,
            partial_bytes};
}
template <class S, int T = 0, bool Exact = false>
using addfp8_5120_6144_Instance = Fp8ScheduleInstance<S, 6144, T, Exact>;

LinearAddLaunch addfp8_5120_6144_select_a16(int tokens) {
    if (tokens <= 16)
        return launch_fp8_add_sliced_k_mma<addfp8_5120_6144_Instance<Fp8SlicedInstance<16, 8, 2>>>;
    if (tokens <= 32)
        return launch_fp8_add_sliced_k_mma<addfp8_5120_6144_Instance<Fp8SlicedInstance<16, 4, 2>>>;
    if (tokens <= 64)
        return launch_fp8_add_sliced_k_mma<addfp8_5120_6144_Instance<Fp8SlicedInstance<32, 4, 1>>>;
    if (tokens <= 128)
        return launch_fp8_add_mma<
            addfp8_5120_6144_Instance<Fp8A16MmaSchedule<64, 64, 128, 32, 16, 2, 2>>>;
    return launch_fp8_add_mma<
        addfp8_5120_6144_Instance<Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>>;
}

using addfp8_5120_6144_SmallTile = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
using addfp8_5120_6144_MidTile   = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
using addfp8_5120_6144_MidBulk =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>, 170, 4, 8>;
using addfp8_5120_6144_Bulk =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>, 170, 4, 8>;

Fp8LinearAddPlan select_fp8_add_n5120_k6144(LinearPolicy policy, std::int32_t tokens) {
    if (!allows_a8(policy) || tokens < 17) return {addfp8_5120_6144_select_a16(tokens)};
    const std::size_t partial_bytes = tokens > 768   ? addfp8_5120_6144_Bulk::kPartialBytes
                                      : tokens > 192 ? addfp8_5120_6144_MidBulk::kPartialBytes
                                                     : 0;
    if (tokens <= 64)
        return {nullptr, launch_fp8_add_a8<addfp8_5120_6144_Instance<addfp8_5120_6144_SmallTile>>,
                partial_bytes};
    if (tokens <= 128)
        return {nullptr, launch_fp8_add_a8<addfp8_5120_6144_Instance<Fp8A8T64R64K128>>,
                partial_bytes};
    if (tokens <= 192)
        return {nullptr, launch_fp8_add_a8<addfp8_5120_6144_Instance<addfp8_5120_6144_MidTile>>,
                partial_bytes};
    if (tokens <= 768)
        return {nullptr, launch_fp8_add_a8<addfp8_5120_6144_Instance<addfp8_5120_6144_MidBulk>>,
                partial_bytes};
    return {nullptr, launch_fp8_add_a8<addfp8_5120_6144_Instance<addfp8_5120_6144_Bulk>>,
            partial_bytes};
}
template <class S, int T = 0, bool Exact = false>
using addfp8_5120_8704_Instance = Fp8ScheduleInstance<S, 8704, T, Exact>;

LinearAddLaunch addfp8_5120_8704_select_a16(int tokens) {
    if (tokens <= 8)
        return launch_fp8_add_sliced_k_mma<addfp8_5120_8704_Instance<Fp8SlicedInstance<8, 8, 2>>>;
    if (tokens <= 16)
        return launch_fp8_add_sliced_k_mma<addfp8_5120_8704_Instance<Fp8SlicedInstance<16, 8, 2>>>;
    if (tokens <= 32)
        return launch_fp8_add_sliced_k_mma<addfp8_5120_8704_Instance<Fp8SlicedInstance<32, 8, 1>>>;
    if (tokens <= 64)
        return launch_fp8_add_sliced_k_mma<addfp8_5120_8704_Instance<Fp8SlicedInstance<64, 2, 2>>>;
    if (tokens <= 128)
        return launch_fp8_add_mma<
            addfp8_5120_8704_Instance<Fp8A16MmaSchedule<64, 64, 128, 32, 16, 2, 2>>>;
    return launch_fp8_add_mma<
        addfp8_5120_8704_Instance<Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>>;
}

using addfp8_5120_8704_SmallTile = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
using addfp8_5120_8704_Small =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>, 170, 4, 8>;
using addfp8_5120_8704_Mid =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>, 170, 4, 8>;
using addfp8_5120_8704_Wide =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<192, 128, 128, 3, 4, 2, 1>, 170, 4, 8>;
using addfp8_5120_8704_Bulk =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>, 170, 4, 8>;

Fp8LinearAddPlan select_fp8_add_n5120_k8704(LinearPolicy policy, std::int32_t tokens) {
    if (!allows_a8(policy) || tokens < 20) return {addfp8_5120_8704_select_a16(tokens)};
    const std::size_t partial_bytes = tokens > 384   ? addfp8_5120_8704_Bulk::kPartialBytes
                                      : tokens > 256 ? addfp8_5120_8704_Wide::kPartialBytes
                                      : tokens > 128 ? addfp8_5120_8704_Mid::kPartialBytes
                                      : tokens > 64  ? addfp8_5120_8704_Small::kPartialBytes
                                                     : 0;
    if (tokens <= 64)
        return {nullptr, launch_fp8_add_a8<addfp8_5120_8704_Instance<addfp8_5120_8704_SmallTile>>,
                partial_bytes};
    if (tokens <= 128)
        return {nullptr, launch_fp8_add_a8<addfp8_5120_8704_Instance<addfp8_5120_8704_Small>>,
                partial_bytes};
    if (tokens <= 256)
        return {nullptr, launch_fp8_add_a8<addfp8_5120_8704_Instance<addfp8_5120_8704_Mid>>,
                partial_bytes};
    if (tokens <= 384 || (tokens > 512 && tokens <= 768))
        return {nullptr, launch_fp8_add_a8<addfp8_5120_8704_Instance<addfp8_5120_8704_Wide>>,
                partial_bytes};
    return {nullptr, launch_fp8_add_a8<addfp8_5120_8704_Instance<addfp8_5120_8704_Bulk>>,
            partial_bytes};
}
template <class S, int T = 0, bool Exact = false>
using addfp8_5120_17408_Instance = Fp8ScheduleInstance<S, 17408, T, Exact>;

LinearAddLaunch addfp8_5120_17408_select_a16(int tokens) {
    if (tokens <= 8)
        return launch_fp8_add_sliced_k_mma<addfp8_5120_17408_Instance<Fp8SlicedInstance<8, 8, 2>>>;
    if (tokens <= 16)
        return launch_fp8_add_sliced_k_mma<addfp8_5120_17408_Instance<Fp8SlicedInstance<16, 8, 2>>>;
    if (tokens <= 32)
        return launch_fp8_add_sliced_k_mma<addfp8_5120_17408_Instance<Fp8SlicedInstance<32, 8, 1>>>;
    if (tokens <= 64)
        return launch_fp8_add_sliced_k_mma<addfp8_5120_17408_Instance<Fp8SlicedInstance<64, 2, 2>>>;
    if (tokens <= 128)
        return launch_fp8_add_mma<
            addfp8_5120_17408_Instance<Fp8A16MmaSchedule<64, 64, 128, 32, 16, 2, 2>>>;
    return launch_fp8_add_mma<
        addfp8_5120_17408_Instance<Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>>;
}

using addfp8_5120_17408_SmallTile = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
using addfp8_5120_17408_Small =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>, 170, 4, 8>;
using addfp8_5120_17408_Mid =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>, 170, 4, 8>;
using addfp8_5120_17408_Wide =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<192, 128, 128, 3, 4, 2, 1>, 170, 4, 8>;
using addfp8_5120_17408_Bulk =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>, 170, 4, 8>;

Fp8LinearAddPlan select_fp8_add_n5120_k17408(LinearPolicy policy, std::int32_t tokens) {
    if (!allows_a8(policy) || tokens < 20) return {addfp8_5120_17408_select_a16(tokens)};
    const std::size_t partial_bytes = tokens > 384   ? addfp8_5120_17408_Bulk::kPartialBytes
                                      : tokens > 256 ? addfp8_5120_17408_Wide::kPartialBytes
                                      : tokens > 128 ? addfp8_5120_17408_Mid::kPartialBytes
                                      : tokens > 64  ? addfp8_5120_17408_Small::kPartialBytes
                                                     : 0;
    if (tokens <= 64)
        return {nullptr, launch_fp8_add_a8<addfp8_5120_17408_Instance<addfp8_5120_17408_SmallTile>>,
                partial_bytes};
    if (tokens <= 128)
        return {nullptr, launch_fp8_add_a8<addfp8_5120_17408_Instance<addfp8_5120_17408_Small>>,
                partial_bytes};
    if (tokens <= 256)
        return {nullptr, launch_fp8_add_a8<addfp8_5120_17408_Instance<addfp8_5120_17408_Mid>>,
                partial_bytes};
    if (tokens <= 384 || (tokens > 512 && tokens <= 768))
        return {nullptr, launch_fp8_add_a8<addfp8_5120_17408_Instance<addfp8_5120_17408_Wide>>,
                partial_bytes};
    return {nullptr, launch_fp8_add_a8<addfp8_5120_17408_Instance<addfp8_5120_17408_Bulk>>,
            partial_bytes};
}

constexpr LinearShapeRow<Fp8LinearAddSelector> kShapeRows[] = {
    {5120, 6144, select_fp8_add_n5120_k6144},
    {5120, 17408, select_fp8_add_n5120_k17408},
    {5120, 3072, select_fp8_add_n5120_k3072},
    {5120, 8704, select_fp8_add_n5120_k8704},
};
constexpr LinearShapeTable<Fp8LinearAddSelector> kShapes{kShapeRows};

std::span<const LinearShapeRow<Fp8LinearAddSelector>> fp8_add_shape_rows() {
    return kShapes.rows();
}
} // namespace ninfer::ops::detail
