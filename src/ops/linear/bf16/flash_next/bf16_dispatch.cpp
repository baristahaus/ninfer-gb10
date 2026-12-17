#include "ops/linear/bf16/flash_next/bf16_dispatch.h"

#include "ops/linear/bf16/flash_next/bf16_config.h"
#include "ops/linear/bf16/flash_next/bf16_launch.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail::flash_next {

Bf16Launch select_bf16_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
    // (48, 2560) is listed for completeness only: the small-T table has no entry for that
    // geometry, and ops::linear never reaches this dispatcher with it — the projection BF16
    // dispatch (ops/linear/projection/bf16) intercepts 48x2560 with its own launcher. A direct
    // caller at t <= 16 would select launch_bf16_small_t with no registered launcher; only the
    // MMA GEMM (t > 16) is instantiated for the shape.
    const bool flash_next_problem =
        (n == 320 && k == 10240) || (n == 48 && k == 2560) || (n == 10240 && k == 320) ||
        // The Qwen4-35B-A3B HyperConnection down/up pair on the same routes.
        (n == 256 && k == 8192) || (n == 8192 && k == 256) || (n == 12288 && k == 2560) ||
        (n == 512 && k == 2560) || (n == 128 && k == 2560) || (n == 256 && k == 2560) ||
        (n == 1024 && k == 2560) || (n == 2560 && k == 12800) || (n == 10240 && k == 2048) ||
        // The Qwen4-35B-A3B GDN block: 8192-channel input convolution projection, 4096-row
        // output gate, and the 2048-row block output projection.
        (n == 8192 && k == 2048) || (n == 4096 && k == 2048) || (n == 2048 && k == 4096) ||
        // The Qwen4-35B-A3B QSA narrow projections (key/value/index-query and index-key);
        // the packed query/gate 8192x2048 and output 2048x4096 share the GDN rows above.
        (n == 512 && k == 2048) || (n == 128 && k == 2048) ||
        // The Qwen4-35B-A3B PLE value projection.
        (n == 2048 && k == 2048) ||
        // The Qwen4-35B-A3B vocabulary head and the shared 125B/35B tail shapes.
        (n == 248320 && k == 2048) || (n == 2560 && k == 6144) || (n == 640 && k == 2560) ||
        (n == 10240 && k == 2560) || (n == 6144 && k == 2560) || (n == 2560 && k == 640) ||
        (n == 2560 && k == 2560) || (n == 248320 && k == 2560) || (n == 117248 && k == 2560) ||
        // The dense-route problems (SP-7): the composed EXL3 prefill route's decoded
        // weight runs the registered BF16 kernels.
        (n == 1024 && k == 5120) || (n == 2048 && k == 5120) || (n == 6144 && k == 5120) ||
        (n == 10240 && k == 5120) || (n == 16384 && k == 5120) || (n == 17408 && k == 5120) ||
        (n == 34816 && k == 5120) || (n == 5120 && k == 17408);
    if (!flash_next_problem || t <= 0) {
        throw std::invalid_argument("bf16 linear: unsupported shape or T (n=" + std::to_string(n) +
                                    ", k=" + std::to_string(k) + ", t=" + std::to_string(t) + ")");
    }
    // The dense-route problems serve the composed EXL3 prefill route at every T above
    // the register route; their small-T table has no registered rows, so they go
    // straight to the MMA GEMM.
    const bool dense_route_problem =
        (k == 5120 && (n == 1024 || n == 2048 || n == 6144 || n == 10240 || n == 16384 ||
                       n == 17408 || n == 34816 || n == 14336)) ||
        (n == 5120 && k == 17408);
    if (dense_route_problem) { return launch_bf16_mma; }
    // The Qwen4-35B PLE value projection (2048x2048) has no small-T instantiation; the MMA GEMM
    // serves every T above the decode route, which owns T=1 with a full-width GEMV grid (see the
    // schedule note in bf16_config.h).
    if (n == 2048 && k == 2048) { return t == 1 ? launch_bf16_decode : launch_bf16_mma; }
    // The decode (T=1) and the multi-token verify share the small-T exact path, so the
    // committed-token numerics are the width-1 decode's at every width. The dense-route
    // problems above never reach this line: their early return already selects the MMA GEMM
    // (there is no GEMV decode route for them, and their small-T table has no rows).
    if (flash_next_problem && t <= 16) { return launch_bf16_small_t; }

    return launch_bf16_mma;
}

Bf16Launch select_bf16_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
        return select_bf16_a16_launch(n, k, t);
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
        break;
    }
    throw std::invalid_argument("bf16 linear: unsupported policy");
}

void bf16_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                   cudaStream_t stream) {
    const Bf16Launch launch = select_bf16_launch(weight.n, weight.k, x.ne[1], policy);
    launch(x, weight, out, stream);
}

} // namespace ninfer::ops::detail::flash_next
