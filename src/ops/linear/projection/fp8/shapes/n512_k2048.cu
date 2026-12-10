#include "ops/linear/kernels/fp8/fp8_geometry.h"
#include "ops/linear/kernels/fp8/fp8_schedule.cuh"
#include "ops/linear/projection/fp8/fp8_dense_route.cuh"
#include "ops/linear/projection/fp8/fp8_shapes.h"

// Flash-Next projection [512, 2048] on the Flash-Next dense FP8 route: the Qwen4-35B-A3B QSA
// k_proj, v_proj and the query half (rows 0..512) of the packed indexer projection. SCHEDULING
// NOTE: the decode route (T<=8) tiles rows in fixed blocks of 16 and carries no K axis in the
// grid, so this shape launches 32 blocks over the 170-SM device — about a fifth of the machine.
// The call moves ~1 MB, so its exposure is single-digit microseconds; E1 decides whether this
// and N128K2048 become the S5 dense-bandwidth retune's first targets.

namespace ninfer::ops::detail {
namespace {
using Geometry = Fp8Geometry<512, 2048>;
using Gemv     = Fp8A16GemvSchedule<8, 2, 16, 4, Fp8CodeCache::Default, 1, 2>;

void launch_a16(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    fp8_dense::launch_dense_a16<Geometry, Gemv>(x, weight, out, stream);
}

bool uses_a8(std::int32_t, std::int32_t) { return false; }
} // namespace

const Fp8LinearShape kFp8ProjN512K2048{512, 2048, launch_a16, nullptr, uses_a8};
} // namespace ninfer::ops::detail
