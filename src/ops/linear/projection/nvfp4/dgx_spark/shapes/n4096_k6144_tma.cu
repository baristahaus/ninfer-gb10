#include "ops/linear/projection/nvfp4/dgx_spark/launch.h"
#include "ops/linear/kernels/nvfp4/nvfp4_a4_tma_shared.h"

namespace ninfer::ops::detail {

void launch_nvfp4_n4096_k6144_tma128(const Weight& weight, Tensor& out, Nvfp4A4Workspace scratch,
                                     int tokens, cudaStream_t stream) {
    launch_nvfp4_a4_tma_identity_6144(
        nvfp4_a4_operands(weight, scratch, tokens, Nvfp4ScaleLayout::Tiled128),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, stream);
}

void launch_nvfp4_n4096_k6144_tma256(const Weight& weight, Tensor& out, Nvfp4A4Workspace scratch,
                                     int tokens, cudaStream_t stream) {
    launch_nvfp4_a4_tma_identity_6144(
        nvfp4_a4_operands(weight, scratch, tokens, Nvfp4ScaleLayout::Tiled256),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, stream);
}
} // namespace ninfer::ops::detail
