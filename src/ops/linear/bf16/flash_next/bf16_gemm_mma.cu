#include "ops/linear/bf16/flash_next/bf16_launch.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/linear/bf16/flash_next/bf16_config.h"
#include "ops/linear/bf16/flash_next/bf16_gemm_mma_config.h"

#include <cuda_bf16.h>

#include <stdexcept>
#include <string>

namespace ninfer::ops::detail::flash_next {
namespace {

template <class Geometry, class Schedule, bool FullTokens>
void launch_variant(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    static_assert((Geometry::kOutputRows % Schedule::kBlockRows) == 0);
    static_assert((Geometry::kInputRows % Schedule::kBlockK) == 0);

    constexpr int tiles_m = Geometry::kOutputRows / Schedule::kBlockRows;
    const int tiles_n     = div_up(x.ne[1], Schedule::kBlockCols);
    const int blocks      = tiles_m * tiles_n;
    const Bf16MmaContiguousOutput output{static_cast<__nv_bfloat16*>(out.data),
                                         Geometry::kOutputRows};

    if constexpr (Schedule::kSharedBytes > 48 * 1024) {
        static const cudaError_t attr = cudaFuncSetAttribute(
            bf16_gemm_mma_kernel<Geometry, Schedule, FullTokens, Bf16MmaContiguousOutput>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, Schedule::kSharedBytes);
        CUDA_CHECK(attr);
    }
    bf16_gemm_mma_kernel<Geometry, Schedule, FullTokens>
        <<<blocks, Schedule::kThreads, Schedule::kSharedBytes, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.qdata), output, x.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry>
void launch_geometry(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Schedule = SelectedBf16MmaSchedule<Geometry>;
    if ((x.ne[1] % Schedule::kBlockCols) == 0) {
        launch_variant<Geometry, Schedule, true>(x, weight, out, stream);
    } else {
        launch_variant<Geometry, Schedule, false>(x, weight, out, stream);
    }
}

} // namespace

void launch_bf16_mma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
#define NINFER_BF16_MMA(N, K)                                                                      \
    if (weight.n == (N) && weight.k == (K)) {                                                      \
        launch_geometry<Bf16GemvGeometry<(N), (K)>>(x, weight, out, stream);                       \
        return;                                                                                    \
    }


    NINFER_BF16_MMA(320, 10240)
    // The Qwen4-35B-A3B HyperConnection pair: [rank, hidden*4] and its transpose.
    NINFER_BF16_MMA(256, 8192)
    NINFER_BF16_MMA(8192, 256)
    NINFER_BF16_MMA(48, 2560)
    NINFER_BF16_MMA(10240, 320)
    NINFER_BF16_MMA(12288, 2560)
    NINFER_BF16_MMA(512, 2560)
    NINFER_BF16_MMA(128, 2560)
    NINFER_BF16_MMA(256, 2560)
    NINFER_BF16_MMA(1024, 2560)
    NINFER_BF16_MMA(10240, 2048)
    NINFER_BF16_MMA(8192, 2048)
    NINFER_BF16_MMA(4096, 2048)
    NINFER_BF16_MMA(2048, 4096)
    // The Qwen4-35B-A3B QSA narrow projections (key/value/index-query and index-key).
    NINFER_BF16_MMA(512, 2048)
    NINFER_BF16_MMA(128, 2048)
    // The Qwen4-35B-A3B PLE value projection.
    NINFER_BF16_MMA(2048, 2048)
    NINFER_BF16_MMA(2560, 12800)
    NINFER_BF16_MMA(2560, 6144)
    NINFER_BF16_MMA(640, 2560)
    NINFER_BF16_MMA(10240, 2560)
    NINFER_BF16_MMA(6144, 2560)
    NINFER_BF16_MMA(2560, 640)
    NINFER_BF16_MMA(2560, 2560)
    NINFER_BF16_MMA(248320, 2560)
    NINFER_BF16_MMA(248320, 2048)
    NINFER_BF16_MMA(117248, 2560)
    // The dense-route problems (SP-7): the composed EXL3 prefill route's decoded weight
    // runs the registered BF16 kernels; 14336x5120 and 5120x6144 already register above.
    NINFER_BF16_MMA(1024, 5120)
    NINFER_BF16_MMA(2048, 5120)
    NINFER_BF16_MMA(6144, 5120)
    NINFER_BF16_MMA(10240, 5120)
    NINFER_BF16_MMA(16384, 5120)
    NINFER_BF16_MMA(17408, 5120)
    NINFER_BF16_MMA(34816, 5120)
    NINFER_BF16_MMA(5120, 17408)
#undef NINFER_BF16_MMA
    throw std::invalid_argument("bf16 linear MMA: unsupported exact problem (n=" +
                                std::to_string(weight.n) + ", k=" + std::to_string(weight.k) + ")");
}

} // namespace ninfer::ops::detail::flash_next
