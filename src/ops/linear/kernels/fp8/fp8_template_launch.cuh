#pragma once

#include "ops/common/host/launch.h"
#include "ops/common/numeric/math.h"
#include "ops/linear/common/epilogue.cuh"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/linear/kernels/fp8/fp8_a16_gemv.cuh"
#include "ops/linear/kernels/fp8/fp8_a16_simt.cuh"
#include "ops/linear/kernels/fp8/fp8_a16_mma.cuh"
#include "ops/linear/kernels/fp8/fp8_a16_sliced_k_mma.cuh"
#include "ops/linear/kernels/fp8/fp8_a8_mma.cuh"
#include "ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh"

namespace ninfer::ops::detail {
// `Pdl` launches the kernel as a programmatic dependent of the previous kernel on the stream.
// The caller is responsible for the data dependency: a dependent that reads the previous
// kernel's output must acquire it inside its body; the QSA projection set uses this only for
// mutually independent projections that share the activation.
template <class Schedule, class Output, class Epilogue, class Rows = Fp8IdentityRows,
          bool Pdl = false>
void launch_fp8_a16_gemv(const Fp8A16Operands& p, Output output, Epilogue epilogue,
                         cudaStream_t stream, Rows rows = {}) {
    validate_fp8_operands<Schedule>(p);
    if (p.tokens != 1 || p.rows % Schedule::kBlockRows || p.k % (32 * Schedule::kValuesPerLane))
        throw std::invalid_argument("FP8 GEMV requires T=1 and complete row/K tiles");
    if constexpr (Pdl) {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(p.rows / Schedule::kBlockRows), dim3(Schedule::kThreads), 0, stream},
            fp8_a16_gemv_kernel<Schedule, Output, Epilogue, Rows>, p.x, p.codes, p.scales, output,
            epilogue, rows, p.rows, p.k));
    } else {
        fp8_a16_gemv_kernel<Schedule>
            <<<p.rows / Schedule::kBlockRows, Schedule::kThreads, 0, stream>>>(
                p.x, p.codes, p.scales, output, epilogue, rows, p.rows, p.k);
        CUDA_CHECK(cudaGetLastError());
    }
}

// GEMV for K values that are a whole number of lane packs but not of warp phases (the
// Flash-Next HyperConnection K=320 route); the kernel's predicated tail phase covers the rest.
template <class Schedule, class Output, class Epilogue, class Rows = Fp8IdentityRows>
void launch_fp8_a16_gemv_tail(const Fp8A16Operands& p, Output output, Epilogue epilogue,
                              cudaStream_t stream, Rows rows = {}) {
    validate_fp8_operands<Schedule>(p);
    if (p.tokens != 1 || p.rows % Schedule::kBlockRows || p.k % Schedule::kValuesPerLane)
        throw std::invalid_argument("FP8 tail GEMV requires T=1, complete rows and lane packs");
    fp8_a16_gemv_kernel<Schedule><<<p.rows / Schedule::kBlockRows, Schedule::kThreads, 0, stream>>>(
        p.x, p.codes, p.scales, output, epilogue, rows, p.rows, p.k);
    CUDA_CHECK(cudaGetLastError());
}

template <class Schedule, class Output, class Epilogue, class Rows = Fp8IdentityRows>
void launch_fp8_a16_simt(const Fp8A16Operands& p, Output output, Epilogue epilogue,
                         cudaStream_t stream, Rows rows = {}) {
    validate_fp8_operands<Schedule>(p);
    if (p.rows % Schedule::kBlockRows || p.k % (32 * Schedule::kValuesPerLane) ||
        (Schedule::kTokenCapacity && p.tokens > Schedule::kTokenCapacity) ||
        (Schedule::kExactTokens && p.tokens != Schedule::kTokenCapacity))
        throw std::invalid_argument(
            "FP8 SIMT requires complete row/K tiles and matching token capacity");
    if constexpr (requires { Epilogue::kRowTokens; }) {
        if (p.tokens != Epilogue::kRowTokens)
            throw std::invalid_argument("FP8 row epilogue requires its complete token interval");
    }
    const int capacity = Schedule::kTokenCapacity ? Schedule::kTokenCapacity : p.tokens;
    const int blocks =
        p.rows / Schedule::kBlockRows * common::div_up(capacity, Schedule::kBlockTokens);
    fp8_a16_simt_kernel<Schedule>
        <<<blocks, Schedule::kThreads, 0, stream>>>(p, output, epilogue, rows);
    CUDA_CHECK(cudaGetLastError());
}

template <class Schedule, class Output, class Epilogue, class Rows = Fp8IdentityRows>
void launch_fp8_a16_mma(const Fp8A16Operands& p, Output output, Epilogue epilogue,
                        cudaStream_t stream, Rows rows = {}) {
    validate_fp8_operands<Schedule>(p);
    if (p.rows % Schedule::kBlockRows || p.k % Schedule::kBlockK)
        throw std::invalid_argument("FP8 A16 MMA requires complete row/K tiles");
    common::for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(p.rows / Schedule::kBlockRows,
                        common::div_up(count, Schedule::kBlockTokens));
        const auto launch = [&]<bool Full>() {
            constexpr auto kernel = fp8_a16_mma_kernel<Schedule, Full, Output, Epilogue, Rows>;
            const int bytes =
                common::prepare_shared<linear_mma_shared_bytes<Schedule, Epilogue>, kernel, true>();
            kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                p.x, p.codes, p.scales, output, epilogue, rows, p.rows, p.k, offset, count);
            CUDA_CHECK(cudaGetLastError());
        };
        if (count % Schedule::kBlockTokens == 0)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    });
}

template <class Schedule, class Output, class Epilogue, class Rows = Fp8IdentityRows,
          bool Pdl = false>
void launch_fp8_a16_sliced_k_mma(const Fp8A16Operands& p, Output output, Epilogue epilogue,
                                 cudaStream_t stream, Rows rows = {}) {
    validate_fp8_operands<Schedule>(p);
    constexpr int capacity =
        Schedule::kTokenCapacity ? Schedule::kTokenCapacity : Schedule::kBlockTokens;
    static_assert(capacity > 0 && capacity <= Schedule::kBlockTokens);
    // K NEEDS ONLY BE A MULTIPLE OF ONE WARP'S 64-COLUMN TILE, not of the whole block K tile.
    // When K is not a whole number of K groups the last group stages and multiplies only the tiles
    // inside K, and the warps past it keep their sums, because the kernel's group count is
    // ceil(K / kBlockK) and its staging zero-fills the columns past K. The stricter
    // `k % kBlockK` test this replaced rejected the HyperConnection up projection at K=320 with a
    // two-warp schedule, which is a supported shape: the flat fp8 tree allowed it before the two
    // trees were merged.
    if (p.rows % Schedule::kBlockRows || p.k % Schedule::kTileKPerWarp ||
        (Schedule::kExactTokens && p.tokens != capacity))
        throw std::invalid_argument(
            "FP8 sliced-K requires complete row tiles, whole warp K tiles and matching tokens");
    constexpr auto kernel = fp8_a16_sliced_k_mma_kernel<Schedule, Output, Epilogue, Rows>;
    const int bytes       = common::prepare_shared<Schedule::kSharedBytes, kernel>();
    common::for_each_token_slice(p.tokens, capacity, [&](int offset, int count) {
        const dim3 grid(p.rows / Schedule::kBlockRows, common::div_up(count, capacity));
        if constexpr (Pdl) {
            CUDA_CHECK(pdl::launch_dependent(
                {grid, dim3(Schedule::kThreads), static_cast<std::size_t>(bytes), stream}, kernel,
                p, output, epilogue, rows, offset));
        } else {
            kernel<<<grid, Schedule::kThreads, bytes, stream>>>(p, output, epilogue, rows, offset);
            CUDA_CHECK(cudaGetLastError());
        }
    });
}

template <class Schedule, class Output, class Epilogue, class Rows = Fp8IdentityRows>
void launch_fp8_a8_mma(const Fp8A8Operands& p, Output output, Epilogue epilogue,
                       cudaStream_t stream, Rows rows = {}) {
    validate_fp8_operands<Schedule>(p);
    if (p.rows % Schedule::kBlockRows || p.k % Schedule::kBlockK ||
        p.k / Schedule::kBlockK < Schedule::kStages)
        throw std::invalid_argument("FP8 A8 MMA requires complete row/K tiles and enough K stages");
    common::for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const int blocks =
            p.rows / Schedule::kBlockRows * common::div_up(count, Schedule::kBlockTokens);
        const auto launch = [&]<bool Full>() {
            constexpr auto kernel = fp8_a8_mma_kernel<Schedule, Full, Epilogue, Output, Rows>;
            const int bytes =
                common::prepare_shared<linear_mma_shared_bytes<Schedule, Epilogue>, kernel>();
            kernel<<<blocks, Schedule::kThreads, bytes, stream>>>(p, output, epilogue, rows, offset,
                                                                  count);
            CUDA_CHECK(cudaGetLastError());
        };
        if (count % Schedule::kBlockTokens == 0)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    });
}
} // namespace ninfer::ops::detail
