#include "ops/linear/kernels/fp8/fp8_geometry.h"
#include "ops/linear/kernels/fp8/fp8_schedule.cuh"
#include "ops/linear/projection/fp8/fp8_dense_route.cuh"
#include "ops/linear/projection/fp8/fp8_shapes.h"

// Flash-Next projection [128, 2048] on the Flash-Next dense FP8 route: the key half (rows
// 512..640) of the Qwen4-35B-A3B packed indexer projection. SCHEDULING NOTE: the decode route
// (T<=8) tiles rows in fixed blocks of 16, so this shape launches 8 blocks — the same
// under-decomposition family the dense ncu pass measured at 214 GB/s on the bf16 lane. Per call
// that is ~0.26 MB at a few microseconds; E1 decides whether it joins N512K2048 on the S5
// retune list.

namespace ninfer::ops::detail {
namespace {
using Geometry = Fp8Geometry<128, 2048>;
using Gemv     = Fp8A16GemvSchedule<8, 2, 16, 4, Fp8CodeCache::Default, 1, 2>;

void launch_a16(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    fp8_dense::launch_dense_a16<Geometry, Gemv>(x, weight, out, stream);
}

bool uses_a8(std::int32_t, std::int32_t) { return false; }
} // namespace

const Fp8LinearShape kFp8ProjN128K2048{128, 2048, launch_a16, nullptr, uses_a8};
} // namespace ninfer::ops::detail
