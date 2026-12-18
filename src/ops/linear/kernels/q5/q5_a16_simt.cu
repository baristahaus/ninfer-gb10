#include "ops/linear/kernels/q5/q5_instance_launch.cuh"

namespace ninfer::ops::detail {

void launch_q5_a16_direct_r2_t4_w2_g8_b4(const Tensor& x, const Weight& w, Tensor& out,
                                         cudaStream_t stream) {
    launch_q5_a16_direct_simt_instance<q5_instances::DirectR2T4W2G8B4>(x, w, out, stream);
}

} // namespace ninfer::ops::detail
