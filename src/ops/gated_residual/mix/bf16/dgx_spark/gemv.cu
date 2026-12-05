#include "gemv.h"
#include "ops/gated_residual/mix/bf16/kernel/output.cuh"
#include "ops/gated_residual/mix/bf16/kernel/up_gemv_mix.cuh"
#include "ops/linear/kernels/bf16/bf16_template_launch.cuh"

namespace ninfer::ops::detail::hc::mix::bf16 {
namespace {
template <class Geometry>
using Schedule = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<4, 4, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 2, 1>,
    Geometry::kResidualWidth>;

template <class Geometry, Kind Form>
void down(Operands o, Scratch scratch, cudaStream_t stream) {
    const Bf16A16Operands p{static_cast<const __nv_bfloat16*>(o.normalized),
                            static_cast<const __nv_bfloat16*>(o.down),
                            Geometry::down_rows(Form), Geometry::kResidualWidth, o.columns};
    launch_bf16_a16_gemv<Schedule<Geometry>>(
        p,
        DownOutput<Geometry, Form>{static_cast<__nv_bfloat16*>(scratch.activation), o.injection},
        LinearIdentityEpilogue{}, stream);
}
} // namespace

template <class Geometry>
void gemv_down(Kind kind, Operands o, Scratch scratch, cudaStream_t stream) {
    if (kind == Kind::Block)
        down<Geometry, Kind::Block>(o, scratch, stream);
    else
        down<Geometry, Kind::Final>(o, scratch, stream);
}

template <class Geometry>
void gemv_up(Operands o, Scratch scratch, cudaStream_t stream) {
    up_gemv_mix_kernel<Geometry><<<Geometry::kWidth / 16, 128, 0, stream>>>(
        o, static_cast<const __nv_bfloat16*>(scratch.activation));
    CUDA_CHECK(cudaGetLastError());
}

template void gemv_down<Hc2560>(Kind, Operands, Scratch, cudaStream_t);
template void gemv_down<Hc2048>(Kind, Operands, Scratch, cudaStream_t);
template void gemv_up<Hc2560>(Operands, Scratch, cudaStream_t);
template void gemv_up<Hc2048>(Operands, Scratch, cudaStream_t);
} // namespace ninfer::ops::detail::hc::mix::bf16
