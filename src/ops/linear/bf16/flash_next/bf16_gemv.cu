#include "ops/linear/bf16/flash_next/bf16_launch.h"

#include "core/device.h"
#include "ops/linear/bf16/flash_next/bf16_gemv.cuh"

#include <cuda_bf16.h>

#include <stdexcept>
#include <string>

namespace ninfer::ops::detail::flash_next {
namespace {

struct HcDownSiluEpilogue {
    template <class Output>
    __device__ __forceinline__ void operator()(const Output& output, std::int32_t row,
                                               float value) const {
        const float represented = __bfloat162float(__float2bfloat16_rn(value)) * 0.25F;
        output.store(row, __float2bfloat16_rn(represented / (1.0F + expf(-represented))));
    }
};

struct Bf16QueryGateOutput {
    __nv_bfloat16* query;
    __nv_bfloat16* gate;

    __device__ __forceinline__ void store(std::int32_t parent_row, __nv_bfloat16 value) const {
        constexpr int kHeadWidth       = 256;
        constexpr int kPackedHeadWidth = 2 * kHeadWidth;
        const int head                 = parent_row / kPackedHeadWidth;
        const int within_head          = parent_row - head * kPackedHeadWidth;
        if (within_head < kHeadWidth) {
            query[head * kHeadWidth + within_head] = value;
        } else {
            gate[head * kHeadWidth + within_head - kHeadWidth] = value;
        }
    }
};

template <class Geometry>
void launch_geometry(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Schedule = Bf16LinearDecodeSchedule<Geometry>;

    const Bf16ContiguousOutput output{static_cast<__nv_bfloat16*>(out.data)};
    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    bf16_gemv_kernel<Geometry, Schedule><<<kBlocks, Schedule::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.qdata),
        output);
    CUDA_CHECK(cudaGetLastError());
}

// The instantiated HyperConnection decode down-SiLU geometries, [rank, hidden*kStreams]:
// (320, 10240) for the Qwen3.8 Flash-Next 125B-A6B state and (256, 8192) for Qwen4-35B-A3B.
template <class Geometry>
void launch_hc_down_silu_exact(const Tensor& x, const Weight& weight, Tensor& out,
                               cudaStream_t stream) {
    using Schedule        = Bf16LinearDecodeSchedule<Geometry>;
    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    const Bf16ContiguousOutput output{static_cast<__nv_bfloat16*>(out.data)};
    bf16_gemv_kernel<Geometry, Schedule><<<kBlocks, Schedule::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.qdata),
        output, HcDownSiluEpilogue{});
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_bf16_hc_down_silu_decode(const Tensor& x, const Weight& weight, Tensor& out,
                                     cudaStream_t stream) {
    if (x.ne[1] != 1) {
        throw std::invalid_argument("BF16 HyperConnection decode down-SiLU: invalid exact problem");
    }
    if (weight.n == 320 && weight.k == 10240) {
        return launch_hc_down_silu_exact<Bf16GemvGeometry<320, 10240>>(x, weight, out, stream);
    }
    if (weight.n == 256 && weight.k == 8192) {
        return launch_hc_down_silu_exact<Bf16GemvGeometry<256, 8192>>(x, weight, out, stream);
    }
    throw std::invalid_argument("BF16 HyperConnection decode down-SiLU: unsupported exact problem "
                                "(n=" +
                                std::to_string(weight.n) + ", k=" + std::to_string(weight.k) +
                                "); this route has (320, 10240) and (256, 8192)");
}

template <class Geometry>
void launch_query_gate_decode_exact(const Tensor& x, const Weight& weight, Tensor& query,
                                    Tensor& gate, cudaStream_t stream) {
    using Schedule = Bf16LinearDecodeSchedule<Geometry>;
    if (x.ne[1] != 1 || weight.n != Geometry::kOutputRows || weight.k != Geometry::kInputRows ||
        query.numel() != Geometry::kOutputRows / 2 || gate.numel() != Geometry::kOutputRows / 2) {
        throw std::invalid_argument("BF16 query/gate decode: invalid exact problem");
    }
    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    const Bf16QueryGateOutput output{static_cast<__nv_bfloat16*>(query.data),
                                     static_cast<__nv_bfloat16*>(gate.data)};
    bf16_gemv_kernel<Geometry, Schedule><<<kBlocks, Schedule::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.qdata),
        output);
    CUDA_CHECK(cudaGetLastError());
}

// The packed query/gate decode geometries: the 125B (12288, 2560) and the Qwen4-35B-A3B
// (8192, 2048) instances of the fused QSA route.
void launch_bf16_query_gate_decode(const Tensor& x, const Weight& weight, Tensor& query,
                                   Tensor& gate, cudaStream_t stream) {
    if (weight.n == 12288 && weight.k == 2560) {
        return launch_query_gate_decode_exact<Bf16GemvGeometry<12288, 2560>>(x, weight, query, gate,
                                                                             stream);
    }
    if (weight.n == 8192 && weight.k == 2048) {
        return launch_query_gate_decode_exact<Bf16GemvGeometry<8192, 2048>>(x, weight, query, gate,
                                                                            stream);
    }
    throw std::invalid_argument(
        "BF16 query/gate decode: unsupported exact problem (n=" + std::to_string(weight.n) +
        ", k=" + std::to_string(weight.k) + "); this route has (12288, 2560) and (8192, 2048)");
}

__global__ void bf16_shared_swiglu_decode_kernel(const __nv_bfloat16* x,
                                                 const __nv_bfloat16* gate_weight,
                                                 const __nv_bfloat16* up_weight,
                                                 __nv_bfloat16* out) {
    using Geometry = Bf16GemvGeometry<640, 2560>;
    using Schedule = Bf16LinearDecodeSchedule<Geometry>;
    static_assert(Schedule::kRowsPerCta == 1);
    __shared__ float gate_partials[Schedule::kWarpsPerRow];
    __shared__ float up_partials[Schedule::kWarpsPerRow];
    const int row                                           = static_cast<int>(blockIdx.x);
    const int lane                                          = static_cast<int>(threadIdx.x) & 31;
    const int warp                                          = static_cast<int>(threadIdx.x) >> 5;
    float gate_accumulator[1][Schedule::kAccumulatorChains] = {};
    float up_accumulator[1][Schedule::kAccumulatorChains]   = {};
    compute_bf16_gemv_rows<Geometry, Schedule>(x, gate_weight, row, warp, lane, gate_accumulator);
    compute_bf16_gemv_rows<Geometry, Schedule>(x, up_weight, row, warp, lane, up_accumulator);
    float gate_total = 0.0F;
    float up_total   = 0.0F;
#pragma unroll
    for (int chain = 0; chain < Schedule::kAccumulatorChains; ++chain) {
        gate_total += gate_accumulator[0][chain];
        up_total += up_accumulator[0][chain];
    }
    gate_total = warp_reduce_sum(gate_total);
    up_total   = warp_reduce_sum(up_total);
    if (lane == 0) {
        gate_partials[warp] = gate_total;
        up_partials[warp]   = up_total;
    }
    __syncthreads();
    if (warp == 0) {
        gate_total = lane < Schedule::kWarpsPerRow ? gate_partials[lane] : 0.0F;
        up_total   = lane < Schedule::kWarpsPerRow ? up_partials[lane] : 0.0F;
        gate_total = warp_reduce_sum(gate_total);
        up_total   = warp_reduce_sum(up_total);
        if (lane == 0) {
            const float gate = __bfloat162float(__float2bfloat16_rn(gate_total));
            const float up   = __bfloat162float(__float2bfloat16_rn(up_total));
            out[row]         = __float2bfloat16_rn((gate / (1.0F + expf(-gate))) * up);
        }
    }
}

void launch_bf16_shared_swiglu_decode(const Tensor& x, const Weight& gate_weight,
                                      const Weight& up_weight, Tensor& out, cudaStream_t stream) {
    using Geometry = Bf16GemvGeometry<640, 2560>;
    using Schedule = Bf16LinearDecodeSchedule<Geometry>;
    if (x.ne[1] != 1 || gate_weight.n != Geometry::kOutputRows ||
        gate_weight.k != Geometry::kInputRows || up_weight.n != Geometry::kOutputRows ||
        up_weight.k != Geometry::kInputRows || out.numel() != Geometry::kOutputRows) {
        throw std::invalid_argument("BF16 shared SwiGLU decode: invalid exact problem");
    }
    bf16_shared_swiglu_decode_kernel<<<Geometry::kOutputRows, Schedule::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(gate_weight.qdata),
        static_cast<const __nv_bfloat16*>(up_weight.qdata), static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry>
void launch_geometry_columns(const Tensor& x, const Weight& weight, Tensor& out,
                             cudaStream_t stream) {
    using Schedule              = Bf16LinearDecodeSchedule<Geometry>;
    constexpr int kColumns      = 8;
    constexpr int kRowsPerWarp  = 2;
    constexpr int kRowsPerBlock = Schedule::kWarpsPerCta * kRowsPerWarp;
    static_assert(Geometry::kOutputRows % kRowsPerBlock == 0);
    const int columns = x.ne[1];
    const dim3 grid(Geometry::kOutputRows / kRowsPerBlock, (columns + kColumns - 1) / kColumns);
    bf16_gemv_columns_kernel<Geometry, Schedule, kColumns, kRowsPerWarp>
        <<<grid, Schedule::kThreads, 0, stream>>>(static_cast<const __nv_bfloat16*>(x.data),
                                                  static_cast<const __nv_bfloat16*>(weight.qdata),
                                                  static_cast<__nv_bfloat16*>(out.data), columns);
    CUDA_CHECK(cudaGetLastError());
}

void launch_bf16_decode_columns(const Tensor& x, const Weight& weight, Tensor& out,
                                cudaStream_t stream) {
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16 || !x.is_contiguous() ||
        !out.is_contiguous() || weight.qtype != QType::BF16 || x.ne[0] != weight.k ||
        out.ne[0] != weight.n || out.ne[1] != x.ne[1] || x.ne[1] <= 0) {
        throw std::invalid_argument("bf16 decode columns: invalid problem");
    }
    if (weight.n == 10240 && weight.k == 2560) {
        launch_geometry_columns<Bf16GemvGeometry<10240, 2560>>(x, weight, out, stream);
        return;
    }
    if (weight.n == 2560 && weight.k == 2560) {
        launch_geometry_columns<Bf16GemvGeometry<2560, 2560>>(x, weight, out, stream);
        return;
    }
    // The Qwen4-35B-A3B PLE key projection on the replay-record route. Its decode schedule keeps
    // one warp per row, so the batched columns kernel reproduces the T=1 result exactly.
    if (weight.n == 8192 && weight.k == 2048) {
        launch_geometry_columns<Bf16GemvGeometry<8192, 2048>>(x, weight, out, stream);
        return;
    }
    // The PLE value projection's measured decode schedule splits a row across four warps, which
    // the batched columns kernel cannot express. The one-column launcher over each column is the
    // same arithmetic by construction, at one weight pass per column.
    if (weight.n == 2048 && weight.k == 2048) {
        const std::int32_t columns = x.ne[1];
        for (std::int32_t column = 0; column < columns; ++column) {
            Tensor source = x.slice(1, column, 1);
            Tensor target = out.slice(1, column, 1);
            launch_bf16_decode(source, weight, target, stream);
        }
        return;
    }
    throw std::invalid_argument("bf16 decode columns: unsupported exact problem");
}

void launch_bf16_decode(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
#define NINFER_BF16_DECODE(N, K)                                                                   \
    if (weight.n == (N) && weight.k == (K)) {                                                      \
        launch_geometry<Bf16GemvGeometry<(N), (K)>>(x, weight, out, stream);                       \
        return;                                                                                    \
    }


    NINFER_BF16_DECODE(320, 10240)
    NINFER_BF16_DECODE(10240, 320)
    // The Qwen4-35B-A3B HyperConnection pair: [rank, hidden*4] and its transpose.
    NINFER_BF16_DECODE(256, 8192)
    NINFER_BF16_DECODE(8192, 256)
    // The Qwen4-35B-A3B final HyperConnection down projection: at T=1 the decode GEMV's full-width
    // grid beats the 32-block MMA GEMM (see the schedule note in bf16_config.h); the dispatch
    // sends T>1 to the MMA GEMM as before.
    NINFER_BF16_DECODE(2048, 2048)
    NINFER_BF16_DECODE(12288, 2560)
    NINFER_BF16_DECODE(512, 2560)
    NINFER_BF16_DECODE(128, 2560)
    // The Qwen4-35B-A3B QSA narrow projections (key/value/index-query and index-key).
    NINFER_BF16_DECODE(512, 2048)
    NINFER_BF16_DECODE(128, 2048)
    NINFER_BF16_DECODE(256, 2560)
    NINFER_BF16_DECODE(1024, 2560)
    NINFER_BF16_DECODE(10240, 2048)
    NINFER_BF16_DECODE(8192, 2048)
    NINFER_BF16_DECODE(4096, 2048)
    NINFER_BF16_DECODE(2048, 4096)
    NINFER_BF16_DECODE(2560, 12800)
    NINFER_BF16_DECODE(2560, 6144)
    NINFER_BF16_DECODE(640, 2560)
    NINFER_BF16_DECODE(10240, 2560)
    NINFER_BF16_DECODE(6144, 2560)
    NINFER_BF16_DECODE(2560, 640)
    NINFER_BF16_DECODE(2560, 2560)
    NINFER_BF16_DECODE(248320, 2560)
    NINFER_BF16_DECODE(248320, 2048)
    NINFER_BF16_DECODE(117248, 2560)
#undef NINFER_BF16_DECODE
    throw std::invalid_argument("bf16 linear decode: unsupported exact problem (n=" +
                                std::to_string(weight.n) + ", k=" + std::to_string(weight.k) + ")");
}

} // namespace ninfer::ops::detail::flash_next
