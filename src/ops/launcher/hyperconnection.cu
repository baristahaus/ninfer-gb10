#include "ninfer/ops/hyperconnection.h"

#include "ops/flash_next_work.h"

#include "core/device.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>

std::atomic<int> ninfer_mtp_phase{0};
#include "ninfer/ops/linear.h"
#include "ops/linear/bf16/flash_next/bf16_launch.h"
#include "ops/linear/projection/fp8/fp8_flash_next.h"
#include "ops/linear/projection/fp8/fp8_hc_stream.cuh"
#include "ops/launcher/hyperconnection_math.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

// NINFER_MTP_DUMP MAY BE UNSET. std::string(nullptr) is undefined behaviour -- in practice a throw
// or a segfault -- so the pointer is checked before the string is built. An unset or empty variable
// yields an empty string, which makes the dump's fopen fail and the dump be skipped rather than
// crash: a diagnostic must not fail exactly when someone is trying to use it.
static std::string dump_directory() {
    const char* directory = std::getenv("NINFER_MTP_DUMP");
    return directory != nullptr ? std::string(directory) : std::string{};
}

using detail::hyperconnection::kInjectionPartialsPerToken;
using detail::hyperconnection::Hc2048;
using detail::hyperconnection::Hc2560;
using detail::hyperconnection::Shape;
using detail::hyperconnection::kStreams;

template <class G>
__global__ void repeat_kernel(const __nv_bfloat16* input, __nv_bfloat16* hyper,
                              std::int64_t count) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const int d              = static_cast<int>(i % G::kHyper);
        const std::int64_t token = i / G::kHyper;
        hyper[i] = input[(d % G::kHidden) + static_cast<std::int64_t>(G::kHidden) * token];
    }
}

template <class G>
__global__ void add_repeated_kernel(const __nv_bfloat16* embedding, __nv_bfloat16* hyper,
                                    std::int64_t count) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const int d              = static_cast<int>(i % G::kHyper);
        const std::int64_t token = i / G::kHyper;
        hyper[i]                 = __float2bfloat16_rn(
            __bfloat162float(hyper[i]) +
            __bfloat162float(
                embedding[(d % G::kHidden) + static_cast<std::int64_t>(G::kHidden) * token]));
    }
}

// DFlash2 tap: average the four hyper-connection streams per (hidden, token) element.
template <class G>
__global__ void mean_streams_kernel(const __nv_bfloat16* hyper, __nv_bfloat16* out,
                                    std::int64_t count) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const int d              = static_cast<int>(i % G::kHidden);
        const std::int64_t token = i / G::kHidden;
        const std::int64_t base =
            static_cast<std::int64_t>(d) + static_cast<std::int64_t>(G::kHidden) * token;
        float sum = 0.0F;
        for (int s = 0; s < kStreams; ++s) {
            sum += __bfloat162float(hyper[base + static_cast<std::int64_t>(s) * G::kHidden]);
        }
        out[i] = __float2bfloat16_rn(sum * 0.25F);
    }
}

// One block of kGroupThreads normalizes one (stream, token) group; thread t owns elements
// t, t + kGroupThreads, ... and keeps them in registers. With injection weights it also writes
// the group's injection partials: the dot of each destination stream's injection row with this
// source stream's normalized slice, from the stored BF16 values, in a fixed reduction order. All
// loads are issued before the reductions they do not depend on, so the block pays the memory
// latency about once rather than once per element.
constexpr int kGroupThreads = 256;

// Each group keeps its whole stream slice in registers, so the per-thread count follows from the
// geometry: ten elements for 2560, eight for 2048.
template <class G>
inline constexpr int kGroupPerThread = G::kHidden / kGroupThreads;
static_assert(kGroupPerThread<Hc2560> == 10 && kGroupPerThread<Hc2048> == 8);

template <class G, bool Inject>
__device__ __forceinline__ void
normalize_group(const float (&values)[kGroupPerThread<G>], const __nv_bfloat16* weight,
                const __nv_bfloat16* injection_weight, __nv_bfloat16* normalized, float* partials,
                int stream, int token, float sum) {
    const std::int64_t base = static_cast<std::int64_t>(G::kHyper) * token + G::kHidden * stream;
    const int tid           = static_cast<int>(threadIdx.x);
    const int lane          = tid & 31;
    const int warp          = tid >> 5;
    __nv_bfloat16 scales[kGroupPerThread<G>];
#pragma unroll
    for (int i = 0; i < kGroupPerThread<G>; ++i) {
        scales[i] = weight[G::kHidden * stream + tid + i * kGroupThreads];
    }
    [[maybe_unused]] __nv_bfloat16 injection_rows[Inject ? kStreams : 1][kGroupPerThread<G>];
    if constexpr (Inject) {
#pragma unroll
        for (int destination = 0; destination < kStreams; ++destination) {
#pragma unroll
            for (int i = 0; i < kGroupPerThread<G>; ++i) {
                injection_rows[destination][i] =
                    injection_weight[static_cast<std::int64_t>(destination) * G::kHyper +
                                     G::kHidden * stream + tid + i * kGroupThreads];
            }
        }
    }
    __shared__ float partial[kGroupThreads / 32][kStreams];
    for (int offset = 16; offset != 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffU, sum, offset);
    }
    if (lane == 0) { partial[warp][0] = sum; }
    __syncthreads();
    __shared__ float inverse;
    if (warp == 0) {
        float value = lane < kGroupThreads / 32 ? partial[lane][0] : 0.0F;
        for (int offset = 16; offset != 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffffU, value, offset);
        }
        if (lane == 0) { inverse = rsqrtf(value / static_cast<float>(G::kHidden) + 1.0e-6F); }
    }
    __syncthreads();
    float injection_sum[kStreams] = {};
#pragma unroll
    for (int i = 0; i < kGroupPerThread<G>; ++i) {
        const float scale               = 1.0F + __bfloat162float(scales[i]);
        const __nv_bfloat16 represented = __float2bfloat16_rn(values[i] * inverse * scale);
        normalized[base + tid + i * kGroupThreads] = represented;
        if constexpr (Inject) {
            const float value = __bfloat162float(represented);
#pragma unroll
            for (int destination = 0; destination < kStreams; ++destination) {
                injection_sum[destination] = fmaf(__bfloat162float(injection_rows[destination][i]),
                                                  value, injection_sum[destination]);
            }
        }
    }
    if constexpr (Inject) {
#pragma unroll
        for (int destination = 0; destination < kStreams; ++destination) {
            for (int offset = 16; offset != 0; offset >>= 1) {
                injection_sum[destination] +=
                    __shfl_down_sync(0xffffffffU, injection_sum[destination], offset);
            }
        }
        __syncthreads();
        if (lane == 0) {
#pragma unroll
            for (int destination = 0; destination < kStreams; ++destination) {
                partial[warp][destination] = injection_sum[destination];
            }
        }
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int destination = 0; destination < kStreams; ++destination) {
                float value = lane < kGroupThreads / 32 ? partial[lane][destination] : 0.0F;
                for (int offset = 16; offset != 0; offset >>= 1) {
                    value += __shfl_down_sync(0xffffffffU, value, offset);
                }
                if (lane == 0) {
                    partials[token * kInjectionPartialsPerToken + stream * kStreams + destination] =
                        value;
                }
            }
        }
    }
}

template <class G, bool Inject>
__global__ void __launch_bounds__(kGroupThreads)
    grouped_rmsnorm_kernel(const __nv_bfloat16* hyper, const __nv_bfloat16* weight,
                           const __nv_bfloat16* injection_weight, __nv_bfloat16* normalized,
                           float* partials) {
    const int stream        = static_cast<int>(blockIdx.x);
    const int token         = static_cast<int>(blockIdx.y);
    const int tid           = static_cast<int>(threadIdx.x);
    const std::int64_t base = static_cast<std::int64_t>(G::kHyper) * token + G::kHidden * stream;
    float values[kGroupPerThread<G>];
#pragma unroll
    for (int i = 0; i < kGroupPerThread<G>; ++i) {
        values[i] = __bfloat162float(hyper[base + tid + i * kGroupThreads]);
    }
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < kGroupPerThread<G>; ++i) sum = fmaf(values[i], values[i], sum);
    normalize_group<G, Inject>(values, weight, injection_weight, normalized, partials, stream,
                               token, sum);
}

// Commits the previous branch output into the hyper state, then normalizes. The previous
// injection is read before this launch writes anything that aliases it: the new injection is
// finished by a later launch of the same mix.
template <class G, bool Inject>
__global__ void __launch_bounds__(kGroupThreads)
    combine_grouped_rmsnorm_kernel(__nv_bfloat16* hyper, const __nv_bfloat16* block,
                                   const __nv_bfloat16* injection, const __nv_bfloat16* weight,
                                   const __nv_bfloat16* injection_weight, __nv_bfloat16* normalized,
                                   float* partials) {
    const int stream        = static_cast<int>(blockIdx.x);
    const int token         = static_cast<int>(blockIdx.y);
    const int tid           = static_cast<int>(threadIdx.x);
    const std::int64_t base = static_cast<std::int64_t>(G::kHyper) * token + G::kHidden * stream;
    __nv_bfloat16 state[kGroupPerThread<G>];
    __nv_bfloat16 branch[kGroupPerThread<G>];
#pragma unroll
    for (int i = 0; i < kGroupPerThread<G>; ++i) {
        state[i]  = hyper[base + tid + i * kGroupThreads];
        branch[i] = block[tid + i * kGroupThreads + G::kHidden * token];
    }
    const float logit        = __bfloat162float(injection[stream + kStreams * token]) * 0.25F;
    const float branch_scale = 2.0F / (1.0F + expf(-logit));
    float values[kGroupPerThread<G>];
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < kGroupPerThread<G>; ++i) {
        const __nv_bfloat16 represented = __float2bfloat16_rn(
            __bfloat162float(state[i]) + branch_scale * __bfloat162float(branch[i]));
        hyper[base + tid + i * kGroupThreads] = represented;
        values[i]                             = __bfloat162float(represented);
        sum                                   = fmaf(values[i], values[i], sum);
    }
    normalize_group<G, Inject>(values, weight, injection_weight, normalized, partials, stream,
                               token, sum);
}

__global__ void scaled_silu_kernel(__nv_bfloat16* values, std::int64_t count) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const float value = __bfloat162float(values[i]) * 0.25F;
        values[i]         = __float2bfloat16_rn(value / (1.0F + expf(-value)));
    }
}

template <class G>
__global__ void gate_mix_kernel(const __nv_bfloat16* normalized, const __nv_bfloat16* gate_logits,
                                __nv_bfloat16* block_input, int tokens) {
    const std::int64_t count = static_cast<std::int64_t>(G::kHidden) * tokens;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const int d = static_cast<int>(i % G::kHidden);
        const int t = static_cast<int>(i / G::kHidden);
        float logits[kStreams];
#pragma unroll
        for (int stream = 0; stream < kStreams; ++stream) {
            logits[stream] = __bfloat162float(
                gate_logits[d + static_cast<std::int64_t>(G::kHidden) * (stream + kStreams * t)]);
        }
        detail::hyperconnection::gate_mix_position<G>(logits, normalized, block_input, d, t);
    }
}

// The unfused routes' gate mix: block_input from the materialized gate logits, and the injection
// finished from the normalization's partials, with the same per-element mathematics as the fused
// FP8 up-mix epilogue.
template <class G>
__global__ void gate_mix_injection_kernel(const __nv_bfloat16* normalized,
                                          const __nv_bfloat16* gate_logits, const float* partials,
                                          __nv_bfloat16* block_input, __nv_bfloat16* injection) {
    const int token = static_cast<int>(blockIdx.x);
    for (int d = static_cast<int>(threadIdx.x); d < G::kHidden; d += static_cast<int>(blockDim.x)) {
        float logits[kStreams];
#pragma unroll
        for (int stream = 0; stream < kStreams; ++stream) {
            logits[stream] =
                __bfloat162float(gate_logits[d + static_cast<std::int64_t>(G::kHidden) *
                                                     (stream + kStreams * token)]);
        }
        detail::hyperconnection::gate_mix_position<G>(logits, normalized, block_input, d, token);
    }
    if (threadIdx.x < kStreams) {
        detail::hyperconnection::finish_injection(partials, injection,
                                                  static_cast<int>(threadIdx.x), token);
    }
}

template <class G>
__global__ void gate_mix_injection_decode_kernel(const __nv_bfloat16* normalized,
                                                 const __nv_bfloat16* gate_logits,
                                                 const float* partials, __nv_bfloat16* block_input,
                                                 __nv_bfloat16* injection) {
    constexpr int kMixBlocks = G::kHidden / 256;
    const int work           = static_cast<int>(blockIdx.x);
    const int token          = static_cast<int>(blockIdx.y);
    if (work < kMixBlocks) {
        const int d = work * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
        float logits[kStreams];
#pragma unroll
        for (int stream = 0; stream < kStreams; ++stream) {
            logits[stream] =
                __bfloat162float(gate_logits[d + static_cast<std::int64_t>(G::kHidden) *
                                                     (stream + kStreams * token)]);
        }
        detail::hyperconnection::gate_mix_position<G>(logits, normalized, block_input, d, token);
        return;
    }
    if (threadIdx.x < kStreams) {
        detail::hyperconnection::finish_injection(partials, injection,
                                                  static_cast<int>(threadIdx.x), token);
    }
}

template <class G>
__global__ void combine_kernel(__nv_bfloat16* hyper, const __nv_bfloat16* block,
                               const __nv_bfloat16* injection, int tokens) {
    const std::int64_t count = static_cast<std::int64_t>(G::kHyper) * tokens;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const int d            = static_cast<int>(i % G::kHidden);
        const std::int64_t row = i / G::kHidden;
        const int stream       = static_cast<int>(row % kStreams);
        const int token        = static_cast<int>(row / kStreams);
        const float logit      = __bfloat162float(injection[stream + kStreams * token]) * 0.25F;
        const float scale      = 2.0F / (1.0F + expf(-logit));
        hyper[i] = __float2bfloat16_rn(__bfloat162float(hyper[i]) +
                                       scale * __bfloat162float(block[d + G::kHidden * token]));
    }
}

int grid_for(std::int64_t count) {
    constexpr int block       = 256;
    const std::int64_t blocks = (count + block - 1) / block;
    return static_cast<int>(blocks < 4096 ? blocks : 4096);
}

template <class G>
void validate(const Tensor& hyper, const HyperConnectionWeights& weights, const Tensor& block,
              const Tensor* injection) {
    const int tokens = hyper.ne[1];
    if (hyper.dtype != DType::BF16 || !hyper.is_contiguous() || hyper.ne[0] != G::kHyper ||
        hyper.ne[2] != 1 || hyper.ne[3] != 1 || tokens <= 0 || hyper.data == nullptr ||
        block.dtype != DType::BF16 || !block.is_contiguous() || block.ne[0] != G::kHidden ||
        block.ne[1] != tokens || block.ne[2] != 1 || block.ne[3] != 1 || block.data == nullptr ||
        weights.norm.dtype != DType::BF16 || weights.norm.ne[0] != G::kHyper ||
        !weights.norm.is_contiguous() || weights.down.n != G::kRank ||
        weights.down.k != G::kHyper || weights.up.n != G::kHyper || weights.up.k != G::kRank) {
        throw std::invalid_argument("hyperconnection_mix: operands do not match the (" +
                                    std::to_string(G::kHidden) + ", " + std::to_string(G::kRank) +
                                    ") route");
    }
    // The low-rank down and up projections are each BF16, row-scaled FP8, or dense
    // block-scale MXFP8; the injection rows are read as BF16.
    const auto projection = [](const Weight& weight) {
        return (weight.qtype == QType::BF16 && weight.layout == QuantLayout::Contiguous) ||
               (weight.qtype == QType::FP8_E4M3FN_ROW_BF16 &&
                weight.layout == QuantLayout::RowScale) ||
               (weight.qtype == QType::MXFP8 &&
                weight.layout == QuantLayout::DenseBlockScaleK32Mxfp8);
    };
    if (!projection(weights.down) || !projection(weights.up)) {
        throw std::invalid_argument("hyperconnection_mix: unsupported weight representation");
    }
    if (injection != nullptr &&
        (injection->dtype != DType::BF16 || !injection->is_contiguous() ||
         injection->ne[0] != kStreams || injection->ne[1] != tokens ||
         weights.injection.n != kStreams || weights.injection.k != G::kHyper ||
         weights.injection.qtype != QType::BF16 ||
         weights.injection.layout != QuantLayout::Contiguous)) {
        throw std::invalid_argument("hyperconnection_mix: invalid injection geometry");
    }
}

template <class G>
void validate_combine_inputs(const Tensor& hyper, const Tensor& block_output,
                             const Tensor& injection) {
    if (hyper.dtype != DType::BF16 || !hyper.is_contiguous() || hyper.ne[0] != G::kHyper ||
        block_output.dtype != DType::BF16 || !block_output.is_contiguous() ||
        block_output.ne[0] != G::kHidden || block_output.ne[1] != hyper.ne[1] ||
        injection.dtype != DType::BF16 || !injection.is_contiguous() ||
        injection.ne[0] != kStreams || injection.ne[1] != hyper.ne[1]) {
        throw std::invalid_argument("hyperconnection_combine: operands do not match the (" +
                                    std::to_string(G::kHidden) + ", " + std::to_string(G::kRank) +
                                    ") route");
    }
}

// The projections and gate mix after the grouped RMSNorm. FP8 up projections at 2..64 tokens
// fuse the gate mix and the injection finish into the up projection's epilogue; every other route
// materializes the gate logits and mixes in a separate launch with the same per-element
// mathematics. The injection is always finished from the normalization's partials.

void dump_bytes(const char* dir, const std::string& name, const void* device_ptr, std::size_t bytes,
                cudaStream_t stream) {
    if (device_ptr == nullptr || bytes == 0) { return; }
    const std::string path = std::string(dir) + "/" + name + ".bin";
    FILE* file             = fopen(path.c_str(), "wb");
    if (file == nullptr) { return; }
    void* host = std::malloc(bytes);
    CUDA_CHECK(cudaMemcpyAsync(host, device_ptr, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    fwrite(host, 1, bytes, file);
    fclose(file);
    std::free(host);
}

template <class G>
void finish_mix(const Tensor& normalized, const Tensor* partials,
                const HyperConnectionWeights& weights, Tensor& block_input, Tensor* injection,
                MemoryArena& workspace, cudaStream_t stream, Bf16GemmContext* bf16_gemm) {
    const int tokens = normalized.ne[1];
    {
        static std::atomic<int> mix_dump_n{0};
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &capture);
        if (const char* dd = std::getenv("NINFER_MTP_DUMP");
            dd != nullptr && capture == cudaStreamCaptureStatusNone &&
            ninfer_mtp_phase.load(std::memory_order_relaxed) != 0) {
            const int n = mix_dump_n.fetch_add(1);
            if (n < 2) {
                dump_bytes(dd, "p" + std::to_string(n) + "_norm", normalized.data,
                           normalized.bytes(), stream);
            }
        }
    }
    Tensor low_rank = workspace.alloc(DType::BF16, {G::kRank, tokens});
    // FP8 runs the fused down+SiLU at every width; BF16 fuses through its small-T family.
    // MXFP8 uses the generic linear route at every width.
    const bool fp8_down        = weights.down.qtype == QType::FP8_E4M3FN_ROW_BF16;
    const bool mxfp8_down      = weights.down.qtype == QType::MXFP8;
    const bool fused_down_silu = fp8_down || (tokens <= 16 && !mxfp8_down);
    if (fp8_down) {
        detail::flash_next::launch_fp8_hc_down_silu<G>(normalized, weights.down, low_rank, stream);
    } else if (tokens == 1 && !mxfp8_down) {
        detail::flash_next::launch_bf16_hc_down_silu_decode(normalized, weights.down, low_rank,
                                                            stream);
    } else if (fused_down_silu) {
        detail::flash_next::launch_bf16_hc_down_silu_small_t(normalized, weights.down, low_rank,
                                                             stream);
    } else {
        linear(normalized, weights.down, low_rank, stream, bf16_gemm);
    }
    constexpr int block = 256;
    if (!fused_down_silu) {
        scaled_silu_kernel<<<grid_for(low_rank.numel()), block, 0, stream>>>(
            static_cast<__nv_bfloat16*>(low_rank.data), low_rank.numel());
    }
    {
        static std::atomic<int> low_dump_n{0};
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &capture);
        if (const char* dd = std::getenv("NINFER_MTP_DUMP");
            dd != nullptr && capture == cudaStreamCaptureStatusNone &&
            ninfer_mtp_phase.load(std::memory_order_relaxed) != 0) {
            const int n = low_dump_n.fetch_add(1);
            if (n < 2) {
                dump_bytes(dd, "p" + std::to_string(n) + "_low", low_rank.data, low_rank.bytes(),
                           stream);
            }
        }
    }
    if (weights.up.qtype == QType::FP8_E4M3FN_ROW_BF16 && tokens >= 2 && tokens <= 64) {
        detail::flash_next::launch_fp8_hc_up_mix<G>(low_rank, weights.up, normalized, partials,
                                                    block_input, injection, stream);
        return;
    }
    Tensor gate = workspace.alloc(DType::BF16, {G::kHyper, tokens});
    linear(low_rank, weights.up, gate, stream, bf16_gemm);
    {
        static std::atomic<int> gate_dump_n{0};
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &capture);
        if (const char* dd = std::getenv("NINFER_MTP_DUMP");
            dd != nullptr && capture == cudaStreamCaptureStatusNone &&
            ninfer_mtp_phase.load(std::memory_order_relaxed) != 0) {
            const int n = gate_dump_n.fetch_add(1);
            if (n < 2) {
                dump_bytes(dd, "p" + std::to_string(n) + "_gate", gate.data, gate.bytes(), stream);
            }
        }
    }
    if (injection != nullptr) {
        if (tokens > 16) {
            gate_mix_injection_kernel<G>
                <<<tokens, block, 0, stream>>>(static_cast<const __nv_bfloat16*>(normalized.data),
                                               static_cast<const __nv_bfloat16*>(gate.data),
                                               static_cast<const float*>(partials->data),
                                               static_cast<__nv_bfloat16*>(block_input.data),
                                               static_cast<__nv_bfloat16*>(injection->data));
        } else {
            constexpr int kDecodeMixBlocks = G::kHidden / block;
            gate_mix_injection_decode_kernel<G>
                <<<dim3(kDecodeMixBlocks + 1, static_cast<unsigned int>(tokens)), block, 0,
                   stream>>>(static_cast<const __nv_bfloat16*>(normalized.data),
                             static_cast<const __nv_bfloat16*>(gate.data),
                             static_cast<const float*>(partials->data),
                             static_cast<__nv_bfloat16*>(block_input.data),
                             static_cast<__nv_bfloat16*>(injection->data));
        }
    } else {
        gate_mix_kernel<G><<<grid_for(block_input.numel()), block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(normalized.data),
            static_cast<const __nv_bfloat16*>(gate.data),
            static_cast<__nv_bfloat16*>(block_input.data), tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

template <class G>
void repeat_impl(const Tensor& input, Tensor& hyper, cudaStream_t stream) {
    NINFER_PERF_SCOPE(
        "hyper.repeat", input.ne[1], 0, 0,
        flash_next_work::dense(0, input.ne[1], 2 * (G::kHidden + G::kHyper) * input.ne[1]));

    if (input.dtype != DType::BF16 || !input.is_contiguous() || input.ne[0] != G::kHidden ||
        input.ne[1] <= 0 || input.ne[2] != 1 || input.ne[3] != 1 || input.data == nullptr ||
        hyper.dtype != DType::BF16 || !hyper.is_contiguous() || hyper.ne[0] != G::kHyper ||
        hyper.ne[1] != input.ne[1] || hyper.ne[2] != 1 || hyper.ne[3] != 1 ||
        hyper.data == nullptr) {
        throw std::invalid_argument("hyperconnection_repeat: invalid Flash-Next geometry");
    }
    repeat_kernel<G><<<grid_for(hyper.numel()), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input.data), static_cast<__nv_bfloat16*>(hyper.data),
        hyper.numel());
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void add_repeated_impl(const Tensor& embedding, Tensor& hyper, cudaStream_t stream) {
    NINFER_PERF_SCOPE("hyper.add", embedding.ne[1], 0, 0,
                      flash_next_work::dense(0, embedding.ne[1],
                                             2 * (G::kHidden + 2 * G::kHyper) * embedding.ne[1]));

    if (embedding.dtype != DType::BF16 || !embedding.is_contiguous() ||
        embedding.ne[0] != G::kHidden || embedding.ne[1] <= 0 || embedding.ne[2] != 1 ||
        embedding.ne[3] != 1 || embedding.data == nullptr || hyper.dtype != DType::BF16 ||
        !hyper.is_contiguous() || hyper.ne[0] != G::kHyper || hyper.ne[1] != embedding.ne[1] ||
        hyper.ne[2] != 1 || hyper.ne[3] != 1 || hyper.data == nullptr) {
        throw std::invalid_argument("hyperconnection_add_repeated: invalid Flash-Next geometry");
    }
    add_repeated_kernel<G><<<grid_for(hyper.numel()), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(embedding.data), static_cast<__nv_bfloat16*>(hyper.data),
        hyper.numel());
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void mean_impl(const Tensor& hyper, Tensor& out, cudaStream_t stream) {
    NINFER_PERF_SCOPE(
        "hyper.mean", hyper.ne[1], 0, 0,
        flash_next_work::dense(0, hyper.ne[1], 3 * (G::kHyper + G::kHidden) * hyper.ne[1]));

    if (hyper.dtype != DType::BF16 || !hyper.is_contiguous() || hyper.ne[0] != G::kHyper ||
        hyper.ne[1] <= 0 || hyper.ne[2] != 1 || hyper.ne[3] != 1 || hyper.data == nullptr ||
        out.dtype != DType::BF16 || !out.is_contiguous() || out.ne[0] != G::kHidden ||
        out.ne[1] != hyper.ne[1] || out.ne[2] != 1 || out.ne[3] != 1 || out.data == nullptr) {
        throw std::invalid_argument("hyperconnection_mean: invalid Flash-Next geometry");
    }
    mean_streams_kernel<G><<<grid_for(out.numel()), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(hyper.data), static_cast<__nv_bfloat16*>(out.data),
        out.numel());
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
std::size_t capacity_bytes_impl(std::int32_t tokens, bool with_injection) {
    if (tokens <= 0) {
        throw std::invalid_argument("HyperConnection token count must be positive");
    }
    const std::uint64_t elements =
        static_cast<std::uint64_t>(tokens) * (G::kHyper + G::kRank + G::kHyper);
    const std::uint64_t partials = with_injection ? static_cast<std::uint64_t>(tokens) *
                                                        kInjectionPartialsPerToken * sizeof(float)
                                                  : 0;
    // The decode block's fused schedule (launch_fp8_hc_stream_block) stages the combined
    // residual and holds one token's four-stream partials, which are larger than the unfused
    // decode path's gate tensor plus its 16-float partials. The fused path is instantiated at
    // one token only; every other width keeps the unfused route.
    const std::uint64_t fused =
        tokens == 1 ? static_cast<std::uint64_t>(G::kHyper) * sizeof(__nv_bfloat16) +
                          std::uint64_t(G::kStreams) * (G::kRank + 4) * sizeof(float)
                    : 0;
    const std::uint64_t bytes = elements * sizeof(__nv_bfloat16) + partials + fused;
    if (bytes > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("HyperConnection workspace size overflow");
    }
    return static_cast<std::size_t>(bytes) + 4 * 256;
}

static void wdump_c(const char* dd, const char* name, const void* p, std::size_t by,
                    cudaStream_t stream) {
    if (p == nullptr || by == 0) { return; }
    std::string path = std::string(dd) + "/" + name + ".bin";
    if (FILE* f = fopen(path.c_str(), "wb"); f != nullptr) {
        void* host = std::malloc(by);
        CUDA_CHECK(cudaMemcpyAsync(host, p, by, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        fwrite(host, 1, by, f);
        std::fclose(f);
        std::free(host);
    }
}

template <class G>
void mix_impl(const Tensor& hyper, const HyperConnectionWeights& weights, Tensor& block_input,
              Tensor* injection, MemoryArena& workspace, cudaStream_t stream,
              Bf16GemmContext* bf16_gemm) {
    static std::atomic<int> mix_dump_n{0};
    validate<G>(hyper, weights, block_input, injection);
    const int tokens = hyper.ne[1];
    {
        int capt = 0;
        cudaStreamIsCapturing(stream, (cudaStreamCaptureStatus*)&capt);
        const char* dd = capt == 0 ? std::getenv("NINFER_MTP_DUMP") : nullptr;
        if (dd != nullptr && ninfer_mtp_phase.load() != 0) {
            const int n = mix_dump_n.fetch_add(1);
            if (n < 32) {
                auto wdump = [&](const char* nm, const void* p, std::size_t by) {
                    std::string path = std::string(dd) + "/" + nm + ".bin";
                    if (FILE* f = fopen(path.c_str(), "wb"); f != nullptr) {
                        void* host = std::malloc(by);
                        CUDA_CHECK(cudaMemcpy(host, p, by, cudaMemcpyDeviceToHost));
                        fwrite(host, 1, by, f);
                        std::fclose(f);
                        std::free(host);
                    }
                };
                wdump(("m" + std::to_string(n) + "_hyper").c_str(), hyper.data, hyper.bytes());
                wdump(("m" + std::to_string(n) + "_normw").c_str(), weights.norm.data,
                      weights.norm.bytes());
                if (weights.injection.payload != nullptr) {
                    wdump(("m" + std::to_string(n) + "_injw").c_str(), weights.injection.qdata,
                          weights.injection.payload_bytes);
                    std::fprintf(stderr, "[mixdump] inj qtype=%d bytes=%zu\n",
                                 static_cast<int>(weights.injection.qtype),
                                 weights.injection.payload_bytes);
                }
                {
                    const void* dp =
                        weights.down.qdata != nullptr ? weights.down.qdata : weights.down.payload;
                    const void* upp =
                        weights.up.qdata != nullptr ? weights.up.qdata : weights.up.payload;
                    std::fprintf(stderr,
                                 "[mixdump] down qtype=%d bytes=%zu up qtype=%d bytes=%zu\n",
                                 static_cast<int>(weights.down.qtype), weights.down.payload_bytes,
                                 static_cast<int>(weights.up.qtype), weights.up.payload_bytes);
                    if (dp != nullptr) {
                        wdump(("m" + std::to_string(n) + "_downq").c_str(), dp,
                              weights.down.payload_bytes);
                    }
                    if (upp != nullptr) {
                        wdump(("m" + std::to_string(n) + "_upq").c_str(), upp,
                              weights.up.payload_bytes);
                    }
                }
            }
        }
    }
    auto scope        = workspace.scope();
    Tensor normalized = workspace.alloc(DType::BF16, {G::kHyper, tokens});
    // The same two-launch block schedule as combine_mix, without the combine: the norm reads the
    // state and nothing is staged back. This keeps the mix and combine routes on one kernel pair,
    // so a block's mix output is bit-identical whichever route produced the normalized slice.
    if constexpr (detail::flash_next::hc_stream_geometry<G>) {
        if (tokens == 1 && weights.down.qtype == QType::FP8_E4M3FN_ROW_BF16 &&
            weights.up.qtype == QType::FP8_E4M3FN_ROW_BF16) {
            detail::flash_next::launch_fp8_hc_stream_block<G>(
                hyper, nullptr, nullptr, weights.norm, weights.down, weights.up, weights.injection,
                normalized, block_input, injection, workspace, stream);
            return;
        }
    }
    const dim3 grid(kStreams, static_cast<unsigned int>(tokens));
    if (injection != nullptr) {
        Tensor partials = workspace.alloc(DType::FP32, {kInjectionPartialsPerToken, tokens});
        int capN        = 0;
        cudaStreamIsCapturing(stream, (cudaStreamCaptureStatus*)&capN);
        if (capN == 0 && mix_dump_n.load() > 0 && mix_dump_n.load() <= 64) {
            const int n      = mix_dump_n.load() - 1;
            std::string path = dump_directory() + "/mpre" + std::to_string(n) + "_hyper.bin";
            if (FILE* f = fopen(path.c_str(), "wb"); f != nullptr) {
                void* host = std::malloc(hyper.bytes());
                CUDA_CHECK(cudaMemcpyAsync(host, hyper.data, hyper.bytes(), cudaMemcpyDeviceToHost,
                                           stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                fwrite(host, 1, hyper.bytes(), f);
                std::fclose(f);
                std::free(host);
            }
        }
        grouped_rmsnorm_kernel<G, true><<<grid, kGroupThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(hyper.data),
            static_cast<const __nv_bfloat16*>(weights.norm.data),
            static_cast<const __nv_bfloat16*>(weights.injection.qdata),
            static_cast<__nv_bfloat16*>(normalized.data), static_cast<float*>(partials.data));
        int capM = 0;
        cudaStreamIsCapturing(stream, (cudaStreamCaptureStatus*)&capM);
        if (capM == 0 && mix_dump_n.load() > 0 && mix_dump_n.load() <= 64) {
            const int n      = mix_dump_n.load() - 1;
            std::string path = dump_directory() + "/mn" + std::to_string(n) + "_normalized.bin";
            if (FILE* f = fopen(path.c_str(), "wb"); f != nullptr) {
                void* host = std::malloc(normalized.bytes());
                CUDA_CHECK(cudaMemcpyAsync(host, normalized.data, normalized.bytes(),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                fwrite(host, 1, normalized.bytes(), f);
                std::fclose(f);
                std::free(host);
            }
        }
        finish_mix<G>(normalized, &partials, weights, block_input, injection, workspace, stream,
                      bf16_gemm);
        return;
    }
    grouped_rmsnorm_kernel<G, false><<<grid, kGroupThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(hyper.data),
        static_cast<const __nv_bfloat16*>(weights.norm.data), nullptr,
        static_cast<__nv_bfloat16*>(normalized.data), nullptr);
    finish_mix<G>(normalized, nullptr, weights, block_input, nullptr, workspace, stream, bf16_gemm);
}

template <class G>
void combine_mix_impl(Tensor& hyper, const Tensor& previous_block_output,
                      const Tensor& previous_injection, const HyperConnectionWeights& weights,
                      Tensor& block_input, Tensor* injection, MemoryArena& workspace,
                      cudaStream_t stream, Bf16GemmContext* bf16_gemm) {
    validate<G>(hyper, weights, block_input, injection);
    validate_combine_inputs<G>(hyper, previous_block_output, previous_injection);
    const int tokens = hyper.ne[1];
    // Decode takes the two-launch block schedule: combine + gated RMSNorm + down, then the
    // programmatic-dependent up with the gate mix and the injection. FP8 down and up only; the
    // BF16 and MXFP8 routes keep the unfused sequence. The branch sits after the diagnostic dump
    // so NINFER_MTP_DUMP behaves as before.
    {
        static std::atomic<int> cmix_dump_n{0};
        int capt2 = 0;
        cudaStreamIsCapturing(stream, (cudaStreamCaptureStatus*)&capt2);
        const char* dd = capt2 == 0 ? std::getenv("NINFER_MTP_DUMP") : nullptr;
        if (dd != nullptr && ninfer_mtp_phase.load() != 0) {
            const int n = cmix_dump_n.fetch_add(1);
            if (n < 8) {
                {
                    const void* dp =
                        weights.down.qdata != nullptr ? weights.down.qdata : weights.down.payload;
                    const void* upp =
                        weights.up.qdata != nullptr ? weights.up.qdata : weights.up.payload;
                    if (dp != nullptr) {
                        wdump_c(dd, ("cd" + std::to_string(n) + "_downq").c_str(), dp,
                                weights.down.payload_bytes, stream);
                    }
                    if (upp != nullptr) {
                        wdump_c(dd, ("cd" + std::to_string(n) + "_upq").c_str(), upp,
                                weights.up.payload_bytes, stream);
                    }
                }
            }
            if (n < 4 && weights.injection.payload != nullptr) {
                std::string path = std::string(dd) + "/c" + std::to_string(n) + "_injw.bin";
                if (FILE* f = fopen(path.c_str(), "wb"); f != nullptr) {
                    void* host = std::malloc(weights.injection.payload_bytes);
                    CUDA_CHECK(cudaMemcpyAsync(host, weights.injection.qdata,
                                               weights.injection.payload_bytes,
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    fwrite(host, 1, weights.injection.payload_bytes, f);
                    std::fclose(f);
                    std::free(host);
                }
            }
        }
    }
    auto scope        = workspace.scope();
    Tensor normalized = workspace.alloc(DType::BF16, {G::kHyper, tokens});
    if constexpr (detail::flash_next::hc_stream_geometry<G>) {
        if (tokens == 1 && injection != nullptr &&
            weights.down.qtype == QType::FP8_E4M3FN_ROW_BF16 &&
            weights.up.qtype == QType::FP8_E4M3FN_ROW_BF16) {
            detail::flash_next::launch_fp8_hc_stream_block<G>(
                hyper, &previous_block_output, &previous_injection, weights.norm, weights.down,
                weights.up, weights.injection, normalized, block_input, injection, workspace,
                stream);
            return;
        }
    }
    const dim3 grid(kStreams, static_cast<unsigned int>(tokens));
    if (injection != nullptr) {
        Tensor partials = workspace.alloc(DType::FP32, {kInjectionPartialsPerToken, tokens});
        combine_grouped_rmsnorm_kernel<G, true><<<grid, kGroupThreads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(hyper.data),
            static_cast<const __nv_bfloat16*>(previous_block_output.data),
            static_cast<const __nv_bfloat16*>(previous_injection.data),
            static_cast<const __nv_bfloat16*>(weights.norm.data),
            static_cast<const __nv_bfloat16*>(weights.injection.qdata),
            static_cast<__nv_bfloat16*>(normalized.data), static_cast<float*>(partials.data));
        finish_mix<G>(normalized, &partials, weights, block_input, injection, workspace, stream,
                      bf16_gemm);
        return;
    }
    combine_grouped_rmsnorm_kernel<G, false><<<grid, kGroupThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(hyper.data),
        static_cast<const __nv_bfloat16*>(previous_block_output.data),
        static_cast<const __nv_bfloat16*>(previous_injection.data),
        static_cast<const __nv_bfloat16*>(weights.norm.data), nullptr,
        static_cast<__nv_bfloat16*>(normalized.data), nullptr);
    finish_mix<G>(normalized, nullptr, weights, block_input, nullptr, workspace, stream, bf16_gemm);
}

template <class G>
void combine_impl(Tensor& hyper, const Tensor& block_output, const Tensor& injection,
                  cudaStream_t stream) {
    NINFER_PERF_SCOPE(
        "hyper.combine", hyper.ne[1], 0, 0,
        flash_next_work::dense(0, hyper.ne[1],
                               2 * (2 * G::kHyper + G::kHidden + kStreams) * hyper.ne[1]));

    validate_combine_inputs<G>(hyper, block_output, injection);
    constexpr int block = 256;
    combine_kernel<G><<<grid_for(hyper.numel()), block, 0, stream>>>(
        static_cast<__nv_bfloat16*>(hyper.data),
        static_cast<const __nv_bfloat16*>(block_output.data),
        static_cast<const __nv_bfloat16*>(injection.data), hyper.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// The (hidden, rank) pairs this Op instantiates: (2560, 320) for the Qwen3.8 Flash-Next 125B-A6B
// family runtime and (2048, 256) for Qwen4-35B-A3B on the same runtime. The mix routes take both
// from the operands (the four-stream state is hidden*kStreams wide, the low-rank matrix has rank
// rows); the state-only routes need only the hidden width. A pair outside this set is rejected
// here, before any kernel is selected, rather than falling onto another geometry's route.
constexpr const char* kGeometryList = "(hidden, rank) = (2560, 320) and (2048, 256)";

Shape state_shape(const Tensor& hyper) {
    if (hyper.dtype != DType::BF16 || !hyper.is_contiguous() || hyper.ne[1] <= 0 ||
        hyper.ne[2] != 1 || hyper.ne[3] != 1 || hyper.ne[0] % kStreams != 0) {
        throw std::invalid_argument("hyperconnection: invalid four-stream state");
    }
    return Shape{hyper.ne[0] / kStreams, 0};
}

template <class F>
void with_geometry(Shape shape, F&& body) {
    if (shape.hidden == Hc2560::kHidden) {
        body(Hc2560{});
    } else if (shape.hidden == Hc2048::kHidden) {
        body(Hc2048{});
    } else {
        throw std::invalid_argument("hyperconnection: no route instantiates a hidden width of " +
                                    std::to_string(shape.hidden) + "; this Op has " +
                                    kGeometryList);
    }
    if (shape.rank != 0 && shape.rank != Hc2560::kRank && shape.rank != Hc2048::kRank) {
        throw std::invalid_argument(
            "hyperconnection: no route uses a low-rank matrix of " + std::to_string(shape.rank) +
            " rows with this four-stream state; this Op has " + kGeometryList);
    }
}

} // namespace

void hyperconnection_repeat(const Tensor& input, Tensor& hyper, cudaStream_t stream) {
    NINFER_PERF_SCOPE("hyper.repeat", input.ne[1], 0, 0, flash_next_work::dense(0, input.ne[1], 0));
    with_geometry(state_shape(hyper),
                  [&](auto g) { repeat_impl<decltype(g)>(input, hyper, stream); });
}

void hyperconnection_add_repeated(const Tensor& embedding, Tensor& hyper, cudaStream_t stream) {
    NINFER_PERF_SCOPE("hyper.add_repeated", embedding.ne[1], 0, 0,
                      flash_next_work::dense(0, embedding.ne[1], 0));
    with_geometry(state_shape(hyper),
                  [&](auto g) { add_repeated_impl<decltype(g)>(embedding, hyper, stream); });
}

void hyperconnection_mean(const Tensor& hyper, Tensor& out, cudaStream_t stream) {
    NINFER_PERF_SCOPE("hyper.mean", hyper.ne[1], 0, 0, flash_next_work::dense(0, hyper.ne[1], 0));
    with_geometry(state_shape(hyper), [&](auto g) { mean_impl<decltype(g)>(hyper, out, stream); });
}

std::size_t hyperconnection_mix_workspace_capacity_bytes(HyperConnectionGeometry geometry,
                                                         std::int32_t tokens, bool with_injection) {
    std::size_t bytes = 0;
    with_geometry(Shape{geometry.hidden, geometry.rank}, [&](auto g) {
        if constexpr (sizeof(g) && true) {
            if (geometry.rank != decltype(g)::kRank) {
                throw std::invalid_argument(
                    "hyperconnection: no route pairs a hidden width of " +
                    std::to_string(geometry.hidden) + " with a low-rank width of " +
                    std::to_string(geometry.rank) + "; this Op has " + kGeometryList);
            }
            bytes = capacity_bytes_impl<decltype(g)>(tokens, with_injection);
        }
    });
    return bytes;
}

void hyperconnection_mix(const Tensor& hyper, const HyperConnectionWeights& weights,
                         Tensor& block_input, Tensor* injection, MemoryArena& workspace,
                         cudaStream_t stream, Bf16GemmContext* bf16_gemm) {
    NINFER_PERF_SCOPE("hyper.mix", hyper.ne[1], 0, 0,
                      flash_next_work::hyper(hyper.ne[1], injection != nullptr, false,
                                             weights.down.qtype == QType::FP8_E4M3FN_ROW_BF16,
                                             weights.up.qtype == QType::FP8_E4M3FN_ROW_BF16));
    auto shape = state_shape(hyper);
    shape.rank = weights.down.n;
    with_geometry(shape, [&](auto g) {
        if (weights.down.n != decltype(g)::kRank || weights.up.n != decltype(g)::kHyper ||
            weights.up.k != decltype(g)::kRank) {
            throw std::invalid_argument("hyperconnection: no route pairs this four-stream state "
                                        "with a low-rank matrix of " +
                                        std::to_string(weights.down.n) + " rows; this Op has " +
                                        kGeometryList);
        }
        mix_impl<decltype(g)>(hyper, weights, block_input, injection, workspace, stream, bf16_gemm);
    });
}

void hyperconnection_combine_mix(Tensor& hyper, const Tensor& previous_block_output,
                                 const Tensor& previous_injection,
                                 const HyperConnectionWeights& weights, Tensor& block_input,
                                 Tensor* injection, MemoryArena& workspace, cudaStream_t stream,
                                 Bf16GemmContext* bf16_gemm) {
    NINFER_PERF_SCOPE("hyper.combine_mix", hyper.ne[1], 0, 0,
                      flash_next_work::hyper(hyper.ne[1], injection != nullptr, true,
                                             weights.down.qtype == QType::FP8_E4M3FN_ROW_BF16,
                                             weights.up.qtype == QType::FP8_E4M3FN_ROW_BF16));
    auto shape = state_shape(hyper);
    shape.rank = weights.down.n;
    with_geometry(shape, [&](auto g) {
        if (weights.down.n != decltype(g)::kRank || weights.up.n != decltype(g)::kHyper ||
            weights.up.k != decltype(g)::kRank) {
            throw std::invalid_argument("hyperconnection: no route pairs this four-stream state "
                                        "with a low-rank matrix of " +
                                        std::to_string(weights.down.n) + " rows; this Op has " +
                                        kGeometryList);
        }
        combine_mix_impl<decltype(g)>(hyper, previous_block_output, previous_injection, weights,
                                      block_input, injection, workspace, stream, bf16_gemm);
    });
}

void hyperconnection_combine(Tensor& hyper, const Tensor& block_output, const Tensor& injection,
                             cudaStream_t stream) {
    NINFER_PERF_SCOPE("hyper.combine", hyper.ne[1], 0, 0,
                      flash_next_work::dense(0, hyper.ne[1], 0));
    with_geometry(state_shape(hyper), [&](auto g) {
        combine_impl<decltype(g)>(hyper, block_output, injection, stream);
    });
}

} // namespace ninfer::ops
