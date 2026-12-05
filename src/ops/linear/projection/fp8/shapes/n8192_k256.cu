#include "ops/linear/kernels/fp8/fp8_geometry.h"
#include "ops/linear/kernels/fp8/fp8_schedule.cuh"
#include "ops/linear/projection/fp8/fp8_dense_route.cuh"
#include "ops/linear/projection/fp8/fp8_shapes.h"

// Flash-Next projection [8192, 256] on the Flash-Next dense FP8 route: the Qwen4-35B-A3B
// HyperConnection up projection ([hidden*kStreams, rank] for a 2048-wide state and rank 256). The
// fused up-mix epilogue owns 2..64 tokens; this shape serves the decode and prefill widths.

namespace ninfer::ops::detail {
namespace {
using Geometry = Fp8Geometry<8192, 256>;
using Gemv     = Fp8A16GemvSchedule<4, 4, 16, 4, Fp8CodeCache::Streaming, 1, 4>;

void launch_a16(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    fp8_dense::launch_dense_a16<Geometry, Gemv>(x, weight, out, stream);
}

bool uses_a8(std::int32_t, std::int32_t) { return false; }
} // namespace

const Fp8LinearShape kFp8ProjN8192K256{8192, 256, launch_a16, nullptr, uses_a8};
} // namespace ninfer::ops::detail
