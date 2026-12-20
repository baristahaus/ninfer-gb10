// NVFP4 linear_add shape table: one row per geometry.
#include "ops/linear/common/shape_table.h"
#include "ops/linear/add/nvfp4/dispatch.h"
#include "ops/linear/add/nvfp4/launch.cuh"

namespace ninfer::ops::detail {
template <class S, int T = 0, bool Exact = false>
using addnvfp4_5120_6144_Instance = Nvfp4ScheduleInstance<S, 6144, T, Exact>;

LinearAddLaunch addnvfp4_5120_6144_select_a16(int tokens) {
    if (tokens <= 8)
        return launch_nvfp4_add_sliced_k_mma<
            addnvfp4_5120_6144_Instance<Nvfp4SlicedInstance<8, 8, 2>>>;
    if (tokens <= 16)
        return launch_nvfp4_add_sliced_k_mma<
            addnvfp4_5120_6144_Instance<Nvfp4SlicedInstance<16, 8, 2>>>;
    if (tokens <= 24)
        return launch_nvfp4_add_sliced_k_mma<
            addnvfp4_5120_6144_Instance<Nvfp4SlicedInstance<32, 8, 1>>>;
    if (tokens <= 32)
        return launch_nvfp4_add_sliced_k_mma<
            addnvfp4_5120_6144_Instance<Nvfp4SlicedInstance<32, 4, 2>>>;
    if (tokens <= 48)
        return launch_nvfp4_add_sliced_k_mma<
            addnvfp4_5120_6144_Instance<Nvfp4SlicedInstance<32, 2, 2>>>;
    if (tokens <= 64)
        return launch_nvfp4_add_sliced_k_mma<
            addnvfp4_5120_6144_Instance<Nvfp4SlicedInstance<64, 2, 2>>>;
    if (tokens <= 128)
        return launch_nvfp4_add_mma<
            addnvfp4_5120_6144_Instance<Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 2, 1>>>;
    return launch_nvfp4_add_mma<
        addnvfp4_5120_6144_Instance<Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>>;
}

Nvfp4LinearAddPlan select_nvfp4_add_n5120_k6144(LinearPolicy policy, std::int32_t tokens) {
    if (!allows_a4(policy) || tokens < 17) return {addnvfp4_5120_6144_select_a16(tokens)};
    if (tokens >= 1024)
        return {nullptr, launch_nvfp4_add_n5120_k6144_tma, Nvfp4ScaleLayout::Tiled256};
    if (tokens <= 64)
        return {nullptr,
                launch_nvfp4_add_a4<
                    addnvfp4_5120_6144_Instance<Nvfp4A4MmaSchedule<32, 64, 256, 2, 4, 2, 2>>>};
    if (tokens <= 128)
        return {nullptr,
                launch_nvfp4_add_a4<
                    addnvfp4_5120_6144_Instance<Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>>>};
    if (tokens <= 192)
        return {nullptr,
                launch_nvfp4_add_a4<
                    addnvfp4_5120_6144_Instance<Nvfp4A4MmaSchedule<64, 128, 256, 4, 2, 2, 1>>>};
    if (tokens <= 384)
        return {nullptr,
                launch_nvfp4_add_a4<
                    addnvfp4_5120_6144_Instance<Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>>>};
    if (tokens <= 512)
        return {nullptr,
                launch_nvfp4_add_a4<
                    addnvfp4_5120_6144_Instance<Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>>>};
    return {nullptr,
            launch_nvfp4_add_a4<
                addnvfp4_5120_6144_Instance<Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>>>};
}
template <class S, int T = 0, bool Exact = false>
using addnvfp4_5120_8704_Instance = Nvfp4ScheduleInstance<S, 8704, T, Exact>;

LinearAddLaunch addnvfp4_5120_8704_select_a16(int tokens) {
    // DFH pin: the 8-token tile instance keeps per-token numerics identical through T=16.
    if (tokens <= 16)
        return launch_nvfp4_add_sliced_k_mma<
            addnvfp4_5120_8704_Instance<Nvfp4SlicedInstance<8, 4, 2>>>;
    if (tokens <= 16)
        return launch_nvfp4_add_sliced_k_mma<
            addnvfp4_5120_8704_Instance<Nvfp4SlicedInstance<16, 4, 2>>>;
    if (tokens <= 24)
        return launch_nvfp4_add_sliced_k_mma<
            addnvfp4_5120_8704_Instance<Nvfp4SlicedInstance<32, 4, 2>>>;
    if (tokens <= 32)
        return launch_nvfp4_add_sliced_k_mma<
            addnvfp4_5120_8704_Instance<Nvfp4SlicedInstance<32, 4, 1>>>;
    if (tokens <= 48)
        return launch_nvfp4_add_sliced_k_mma<
            addnvfp4_5120_8704_Instance<Nvfp4SlicedInstance<32, 4, 1>>>;
    if (tokens <= 64)
        return launch_nvfp4_add_sliced_k_mma<
            addnvfp4_5120_8704_Instance<Nvfp4SlicedInstance<64, 2, 2>>>;
    if (tokens <= 128)
        return launch_nvfp4_add_mma<
            addnvfp4_5120_8704_Instance<Nvfp4A16MmaSchedule<32, 64, 128, 32, 16, 2, 2>>>;
    return launch_nvfp4_add_mma<
        addnvfp4_5120_8704_Instance<Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>>;
}

Nvfp4LinearAddPlan select_nvfp4_add_n5120_k8704(LinearPolicy policy, std::int32_t tokens) {
    // DFH (temporary DivergeHunt pin): keep the A16 sliced kernel through the verify
    // widths so the down projection reproduces the decode-round numerics bit-for-bit.
    if (!allows_a4(policy) || tokens < 17) return {addnvfp4_5120_8704_select_a16(tokens)};
    if (tokens >= 1024)
        return {nullptr, launch_nvfp4_add_n5120_k8704_tma, Nvfp4ScaleLayout::Tiled256};
    if (tokens <= 64)
        return {nullptr,
                launch_nvfp4_add_a4<
                    addnvfp4_5120_8704_Instance<Nvfp4A4MmaSchedule<32, 64, 256, 2, 4, 2, 2>>>};
    if (tokens <= 128)
        return {nullptr,
                launch_nvfp4_add_a4<
                    addnvfp4_5120_8704_Instance<Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>>>};
    if (tokens <= 192)
        return {nullptr,
                launch_nvfp4_add_a4<
                    addnvfp4_5120_8704_Instance<Nvfp4A4MmaSchedule<64, 128, 256, 4, 2, 2, 1>>>};
    if (tokens <= 384)
        return {nullptr,
                launch_nvfp4_add_a4<
                    addnvfp4_5120_8704_Instance<Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>>>};
    if (tokens <= 512)
        return {nullptr,
                launch_nvfp4_add_a4<
                    addnvfp4_5120_8704_Instance<Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>>>};
    return {nullptr,
            launch_nvfp4_add_a4<
                addnvfp4_5120_8704_Instance<Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>>>};
}
template <class S, int T = 0, bool Exact = false>
using addnvfp4_5120_17408_Instance = Nvfp4ScheduleInstance<S, 17408, T, Exact>;

LinearAddLaunch addnvfp4_5120_17408_select_a16(int tokens) {
    // DFH pin: the 8-token tile instance keeps per-token numerics identical through T=16.
    if (tokens <= 16)
        return launch_nvfp4_add_sliced_k_mma<
            addnvfp4_5120_17408_Instance<Nvfp4SlicedInstance<8, 4, 2>>>;
    if (tokens <= 16)
        return launch_nvfp4_add_sliced_k_mma<
            addnvfp4_5120_17408_Instance<Nvfp4SlicedInstance<16, 4, 2>>>;
    if (tokens <= 24)
        return launch_nvfp4_add_sliced_k_mma<
            addnvfp4_5120_17408_Instance<Nvfp4SlicedInstance<32, 4, 2>>>;
    if (tokens <= 32)
        return launch_nvfp4_add_sliced_k_mma<
            addnvfp4_5120_17408_Instance<Nvfp4SlicedInstance<32, 4, 1>>>;
    if (tokens <= 48)
        return launch_nvfp4_add_sliced_k_mma<
            addnvfp4_5120_17408_Instance<Nvfp4SlicedInstance<32, 4, 1>>>;
    if (tokens <= 64)
        return launch_nvfp4_add_sliced_k_mma<
            addnvfp4_5120_17408_Instance<Nvfp4SlicedInstance<64, 2, 2>>>;
    if (tokens <= 128)
        return launch_nvfp4_add_mma<
            addnvfp4_5120_17408_Instance<Nvfp4A16MmaSchedule<32, 64, 128, 32, 16, 2, 2>>>;
    return launch_nvfp4_add_mma<
        addnvfp4_5120_17408_Instance<Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>>;
}

Nvfp4LinearAddPlan select_nvfp4_add_n5120_k17408(LinearPolicy policy, std::int32_t tokens) {
    // DFH (temporary DivergeHunt pin): keep the A16 sliced kernel through the verify
    // widths so the down projection reproduces the decode-round numerics bit-for-bit.
    if (!allows_a4(policy) || tokens < 17) return {addnvfp4_5120_17408_select_a16(tokens)};
    if (tokens >= 1024)
        return {nullptr, launch_nvfp4_add_n5120_k17408_tma, Nvfp4ScaleLayout::Tiled256};
    if (tokens <= 64)
        return {nullptr,
                launch_nvfp4_add_a4<
                    addnvfp4_5120_17408_Instance<Nvfp4A4MmaSchedule<32, 64, 256, 2, 4, 2, 2>>>};
    if (tokens <= 128)
        return {nullptr,
                launch_nvfp4_add_a4<
                    addnvfp4_5120_17408_Instance<Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>>>};
    if (tokens <= 192)
        return {nullptr,
                launch_nvfp4_add_a4<
                    addnvfp4_5120_17408_Instance<Nvfp4A4MmaSchedule<64, 128, 256, 4, 2, 2, 1>>>};
    if (tokens <= 384)
        return {nullptr,
                launch_nvfp4_add_a4<
                    addnvfp4_5120_17408_Instance<Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>>>};
    if (tokens <= 512)
        return {nullptr,
                launch_nvfp4_add_a4<
                    addnvfp4_5120_17408_Instance<Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>>>};
    return {nullptr,
            launch_nvfp4_add_a4<
                addnvfp4_5120_17408_Instance<Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>>>};
}

constexpr LinearShapeRow<Nvfp4LinearAddSelector> kShapeRows[] = {
    {5120, 6144, select_nvfp4_add_n5120_k6144},
    {5120, 17408, select_nvfp4_add_n5120_k17408},
    {5120, 8704, select_nvfp4_add_n5120_k8704},
};
constexpr LinearShapeTable<Nvfp4LinearAddSelector> kShapes{kShapeRows};

std::span<const LinearShapeRow<Nvfp4LinearAddSelector>> nvfp4_add_shape_rows() {
    return kShapes.rows();
}
} // namespace ninfer::ops::detail
