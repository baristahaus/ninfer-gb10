#include "ninfer/ops/flash_next_gdn.h"

#include "ops/flash_next_work.h"

#include "core/layout.h"
#include "core/device.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gated_rmsnorm.h"
#include "ninfer/ops/gdn_gating.h"
#include "ninfer/ops/linear.h"
#include "ops/common/math.cuh"
#include "ops/linear/common/weight_validation.h"
#include "ops/linear/kernels/fp8/fp8_format.h"
#include "ops/linear_attention/flash_next_gdn_conv.cuh"
#include "ops/linear_attention/gated_delta_net/launch.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {
using detail::WeightFormats;
using detail::fp8_row_weight;
using detail::require_weight;

// One registered Flash-Next GDN head geometry. Every route in this file (prefill, decode batch
// update, replay record, and their workspace capacities) is compiled once per instantiation and
// selected from the exact operand shapes, so a sibling package adds a geometry by adding an
// instantiation here rather than by duplicating the block or branching inside the model package.
template <int Hidden, int QkHeads, int ValueHeads, int HeadDim = 128>
struct GdnShape {
    static constexpr int kHidden      = Hidden;
    static constexpr int kQkHeads     = QkHeads;
    static constexpr int kHeads       = ValueHeads;
    static constexpr int kDim         = HeadDim;
    static constexpr int kQk          = QkHeads * HeadDim;
    static constexpr int kValue       = ValueHeads * HeadDim;
    static constexpr int kConvolution = 2 * kQk + kValue;
};

// The Flash-Next 125B-A6B instance and the Qwen4-35B-A3B sibling (hidden 2048, 16 key /
// 32 value heads, 8192 convolution channels).
using Gdn125B = GdnShape<2560, 16, 48>;
using Gdn35B  = GdnShape<2048, 16, 32>;

// The registered set is closed: operand shapes outside it are a geometry error, not a request to
// fall back to another instantiation. validate<Shape> then checks the full exact operand geometry
// against the selected instantiation.
FlashNextGdnGeometry select_geometry(const Tensor& input, const Tensor& convolution_states,
                                     const Tensor& recurrent_states) {
    if (input.ne[0] == Gdn125B::kHidden && convolution_states.ne[0] == Gdn125B::kConvolution &&
        recurrent_states.ne[2] == Gdn125B::kHeads) {
        return FlashNextGdnGeometry::Flash2560_16x48;
    }
    if (input.ne[0] == Gdn35B::kHidden && convolution_states.ne[0] == Gdn35B::kConvolution &&
        recurrent_states.ne[2] == Gdn35B::kHeads) {
        return FlashNextGdnGeometry::Flash2048_16x32;
    }
    throw std::invalid_argument("flash_next_gdn: unregistered head geometry (hidden " +
                                std::to_string(input.ne[0]) + ", convolution channels " +
                                std::to_string(convolution_states.ne[0]) + ", value heads " +
                                std::to_string(recurrent_states.ne[2]) + ")");
}

template <class Shape>
__global__ void project_control_gating_kernel(const __nv_bfloat16* input,
                                              const __nv_bfloat16* a_weight,
                                              const __nv_bfloat16* b_weight, const float* a_log,
                                              const float* dt_bias, float* g, float* beta) {
    constexpr int kHidden = Shape::kHidden;
    constexpr int kHeads  = Shape::kHeads;
    const int row         = static_cast<int>(blockIdx.x);
    const int token       = static_cast<int>(blockIdx.y);
    float av              = 0.0F;
    float bv              = 0.0F;
    for (int k = static_cast<int>(threadIdx.x); k < kHidden; k += blockDim.x) {
        const float x = __bfloat162float(input[k + static_cast<std::int64_t>(kHidden) * token]);
        av = fmaf(__bfloat162float(a_weight[k + static_cast<std::int64_t>(kHidden) * row]), x, av);
        bv = fmaf(__bfloat162float(b_weight[k + static_cast<std::int64_t>(kHidden) * row]), x, bv);
    }
    for (int offset = 16; offset != 0; offset >>= 1) {
        av += __shfl_down_sync(0xffffffffU, av, offset);
        bv += __shfl_down_sync(0xffffffffU, bv, offset);
    }
    __shared__ float partial_a[8];
    __shared__ float partial_b[8];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) {
        partial_a[warp] = av;
        partial_b[warp] = bv;
    }
    __syncthreads();
    if (warp == 0) {
        av = lane < 8 ? partial_a[lane] : 0.0F;
        bv = lane < 8 ? partial_b[lane] : 0.0F;
        for (int offset = 16; offset != 0; offset >>= 1) {
            av += __shfl_down_sync(0xffffffffU, av, offset);
            bv += __shfl_down_sync(0xffffffffU, bv, offset);
        }
        if (lane == 0) {
            // Preserve the prior materialized BF16 projection boundary before gate preparation.
            const float represented_a = __bfloat162float(__float2bfloat16_rn(av));
            const float represented_b = __bfloat162float(__float2bfloat16_rn(bv));
            const int index           = row + kHeads * token;
            g[index]                  = -expf(a_log[row]) * softplus(represented_a + dt_bias[row]);
            beta[index]               = sigmoid(represented_b);
        }
    }
}

// A pending fold's convolution side: {rows [4,R], the previous round's conv records
// [kConvolution, width, R]}. rows == nullptr folds nothing.
struct PendingConvFold {
    const std::int32_t* rows;
    int count;
    const __nv_bfloat16* records;
    int width;
};

template <class Shape>
__global__ void conv_replay_record_kernel(const __nv_bfloat16* input, const __nv_bfloat16* weight,
                                          __nv_bfloat16* states, const std::int32_t* valid_columns,
                                          const std::int32_t* source_slots, __nv_bfloat16* records,
                                          __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
                                          int width, int batch, std::int64_t slot_stride,
                                          PendingConvFold pending) {
    constexpr int kQk          = Shape::kQk;
    constexpr int kValue       = Shape::kValue;
    constexpr int kConvolution = Shape::kConvolution;
    const int lane             = static_cast<int>(blockIdx.y);
    const int slot             = source_slots[lane];
    int pending_row            = -1;
    int committed              = 0;
    for (int entry = 0; pending.rows != nullptr && entry < pending.count; ++entry) {
        if (pending.rows[4 * entry + 2] > 0 && pending.rows[4 * entry] == slot &&
            pending.rows[4 * entry + 1] == slot) {
            pending_row = entry;
            committed   = pending.rows[4 * entry + 2];
            break;
        }
    }
    for (int channel = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
         channel < kConvolution; channel += static_cast<int>(blockDim.x) * gridDim.x) {
        __nv_bfloat16* source = states + static_cast<std::int64_t>(slot) * slot_stride;
        __nv_bfloat16 s0      = source[channel];
        __nv_bfloat16 s1      = source[kConvolution + channel];
        __nv_bfloat16 s2      = source[2LL * kConvolution + channel];
        if (pending_row >= 0) {
            // tail_3(history || committed columns), as gdn_replay_fold publishes it; this thread
            // owns the channel, so the in-place write cannot race.
            const __nv_bfloat16* record =
                pending.records + channel +
                static_cast<std::int64_t>(kConvolution) * pending_row * pending.width;
            const auto column = [&](int index) {
                return record[static_cast<std::int64_t>(kConvolution) * index];
            };
            if (committed == 1) {
                s0 = s1;
                s1 = s2;
                s2 = column(0);
            } else if (committed == 2) {
                s0 = s2;
                s1 = column(0);
                s2 = column(1);
            } else {
                s0 = column(committed - 3);
                s1 = column(committed - 2);
                s2 = column(committed - 1);
            }
            source[channel]                      = s0;
            source[kConvolution + channel]       = s1;
            source[2LL * kConvolution + channel] = s2;
        }
        const float w0  = __bfloat162float(weight[channel]);
        const float w1  = __bfloat162float(weight[kConvolution + channel]);
        const float w2  = __bfloat162float(weight[2LL * kConvolution + channel]);
        const float w3  = __bfloat162float(weight[3LL * kConvolution + channel]);
        const int valid = valid_columns[lane];
        for (int column = 0; column < width; ++column) {
            const std::int64_t token = static_cast<std::int64_t>(lane) * width + column;
            const std::int64_t index = channel + static_cast<std::int64_t>(kConvolution) * token;
            if (column >= valid) {
                if (channel < kQk) {
                    q[channel + static_cast<std::int64_t>(kQk) * token] = __float2bfloat16(0.0F);
                } else if (channel < 2 * kQk) {
                    k[channel - kQk + static_cast<std::int64_t>(kQk) * token] =
                        __float2bfloat16(0.0F);
                } else {
                    v[channel - 2 * kQk + static_cast<std::int64_t>(kValue) * token] =
                        __float2bfloat16(0.0F);
                }
                continue;
            }
            const __nv_bfloat16 current   = input[index];
            records[index]                = current;
            float value                   = w0 * __bfloat162float(s0);
            value                         = fmaf(w1, __bfloat162float(s1), value);
            value                         = fmaf(w2, __bfloat162float(s2), value);
            value                         = fmaf(w3, __bfloat162float(current), value);
            const __nv_bfloat16 convolved = __float2bfloat16_rn(value / (1.0F + expf(-value)));
            if (channel < kQk) {
                q[channel + static_cast<std::int64_t>(kQk) * token] = convolved;
            } else if (channel < 2 * kQk) {
                k[channel - kQk + static_cast<std::int64_t>(kQk) * token] = convolved;
            } else {
                v[channel - 2 * kQk + static_cast<std::int64_t>(kValue) * token] = convolved;
            }
            s0 = s1;
            s1 = s2;
            s2 = current;
        }
    }
}

// The a/b control rows are read as raw BF16 by the fused control projection; any other storage
// (the native MXFP8 recipe) routes through the generic linear dispatch.
inline bool bf16_control_rows(const FlashNextGdnWeights& weights) {
    return weights.a_projection.qtype == QType::BF16 &&
           weights.a_projection.layout == QuantLayout::Contiguous &&
           weights.b_projection.qtype == QType::BF16 &&
           weights.b_projection.layout == QuantLayout::Contiguous;
}

// The fused input block reads the activation row and the two control rows with 16-byte vector
// loads, so those pointers must be 16-byte aligned. The artifact's weights are 256-aligned; this
// states the requirement at the op entry, as the unfused route's linear() does for its own
// operands.
inline bool aligned16(const void* pointer) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & 15U) == 0;
}

// The control-gating projection for the decode-specialized paths. The fused kernel reads the
// a/b projections as raw BF16 rows; a non-BF16 storage (the native MXFP8 recipe) routes through
// the generic linear dispatch, which decodes the stored format exactly.
template <class Shape>
void project_control_gating(const Tensor& input, const FlashNextGdnWeights& weights, Tensor& g,
                            Tensor& beta, int rows, MemoryArena& workspace, cudaStream_t stream,
                            Bf16GemmContext* bf16_gemm) {
    constexpr int kHidden = Shape::kHidden;
    constexpr int kHeads  = Shape::kHeads;
    if (bf16_control_rows(weights)) {
        project_control_gating_kernel<Shape>
            <<<dim3(kHeads, static_cast<unsigned int>(rows)), 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input.data),
                static_cast<const __nv_bfloat16*>(weights.a_projection.qdata),
                static_cast<const __nv_bfloat16*>(weights.b_projection.qdata),
                static_cast<const float*>(weights.a_log.data),
                static_cast<const float*>(weights.dt_bias.data), static_cast<float*>(g.data),
                static_cast<float*>(beta.data));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    auto scope = workspace.scope();
    Tensor a   = workspace.alloc(DType::BF16, {kHeads, rows});
    Tensor b   = workspace.alloc(DType::BF16, {kHeads, rows});
    linear(input, weights.a_projection, a, stream, bf16_gemm);
    linear(input, weights.b_projection, b, stream, bf16_gemm);
    gdn_gating(a, b, weights.a_log, weights.dt_bias, g, beta, stream);
}

template <class Shape>
void validate(const Tensor& input, const FlashNextGdnWeights& weights, const Tensor& conv_in,
              const Tensor& conv_out, const Tensor& recurrent_in, const Tensor& recurrent_out,
              const Tensor& destination) {
    constexpr int kHidden      = Shape::kHidden;
    constexpr int kHeads       = Shape::kHeads;
    constexpr int kQkHeads     = Shape::kQkHeads;
    constexpr int kDim         = Shape::kDim;
    constexpr int kValue       = Shape::kValue;
    constexpr int kConvolution = Shape::kConvolution;
    const int tokens           = input.ne[1];
    if (tokens <= 0 || input.dtype != DType::BF16 || !input.is_contiguous() ||
        input.ne[0] != kHidden || input.ne[2] != 1 || input.ne[3] != 1 ||
        destination.dtype != DType::BF16 || !destination.is_contiguous() ||
        destination.ne[0] != kHidden || destination.ne[1] != tokens ||
        conv_in.dtype != DType::BF16 || !conv_in.is_contiguous() || conv_in.ne[0] != kConvolution ||
        conv_in.ne[1] != 3 || conv_out.dtype != DType::BF16 || !conv_out.is_contiguous() ||
        conv_out.ne[0] != kConvolution || conv_out.ne[1] != 3 ||
        recurrent_in.dtype != DType::FP32 || !recurrent_in.is_contiguous() ||
        recurrent_in.ne[0] != kDim || recurrent_in.ne[1] != kDim || recurrent_in.ne[2] != kHeads ||
        recurrent_out.dtype != DType::FP32 || !recurrent_out.is_contiguous() ||
        recurrent_out.ne[0] != kDim || recurrent_out.ne[1] != kDim ||
        recurrent_out.ne[2] != kHeads || weights.a_log.dtype != DType::FP32 ||
        weights.a_log.ne[0] != kHeads || weights.dt_bias.dtype != DType::FP32 ||
        weights.dt_bias.ne[0] != kHeads || weights.convolution.dtype != DType::BF16 ||
        weights.convolution.ne[0] != kConvolution || weights.convolution.ne[1] != 4 ||
        weights.convolution.ne[2] != 1 || weights.norm.dtype != DType::BF16 ||
        weights.norm.ne[0] != kDim) {
        throw std::invalid_argument("flash_next_gdn: invalid exact tensor geometry");
    }
    require_weight(weights.a_projection, kHeads, kHidden, "flash_next_gdn: invalid a projection",
                   WeightFormats::Bf16Fp8OrMxfp8);
    require_weight(weights.b_projection, kHeads, kHidden, "flash_next_gdn: invalid b projection",
                   WeightFormats::Bf16Fp8OrMxfp8);
    require_weight(weights.query_key_value, kConvolution, kHidden,
                   "flash_next_gdn: invalid qkv projection", WeightFormats::Bf16Fp8OrMxfp8);
    require_weight(weights.output_gate, kValue, kHidden,
                   "flash_next_gdn: invalid output gate projection", WeightFormats::Bf16Fp8OrMxfp8);
    require_weight(weights.output, kHidden, kValue, "flash_next_gdn: invalid output projection",
                   WeightFormats::Bf16Fp8OrMxfp8);
}

static_assert(Gdn35B::kConvolution == 8192 && Gdn125B::kConvolution == 10240,
              "the registered convolution widths are the conv op's registered split geometries");

// Peak scratch one call needs at `tokens` tokens for one registered geometry.
template <class Shape>
std::size_t workspace_capacity_bytes(std::int32_t tokens) {
    if (tokens <= 0) { throw std::invalid_argument("Flash-Next GDN tokens must be positive"); }
    constexpr int kHeads       = Shape::kHeads;
    constexpr int kQkHeads     = Shape::kQkHeads;
    constexpr int kQk          = Shape::kQk;
    constexpr int kValue       = Shape::kValue;
    constexpr int kConvolution = Shape::kConvolution;
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {kHeads, tokens});
    (void)layout.alloc(DType::BF16, {kHeads, tokens});
    (void)layout.alloc(DType::FP32, {kHeads, tokens});
    (void)layout.alloc(DType::FP32, {kHeads, tokens});
    (void)layout.alloc(DType::BF16, {kConvolution, tokens});
    (void)layout.alloc(DType::BF16, {kValue, tokens});
    (void)layout.alloc(DType::BF16, {kQk, tokens});
    (void)layout.alloc(DType::BF16, {kQk, tokens});
    (void)layout.alloc(DType::BF16, {kValue, tokens});
    (void)layout.alloc(DType::BF16, {kValue, tokens});
    (void)layout.alloc(DType::BF16, {kValue, tokens});
    (void)layout.alloc_bytes(
        gated_delta_net_workspace_capacity_bytes(kQkHeads, kHeads, tokens, tokens));
    return layout.peak_bytes(1);
}

template <class Shape>
void flash_next_gdn_impl(const Tensor& input, const FlashNextGdnWeights& weights,
                         const Tensor& convolution_state_in, Tensor& convolution_state_out,
                         const Tensor& recurrent_state_in, Tensor& recurrent_state_out,
                         Tensor& destination, MemoryArena& workspace, CudaExecutionView execution,
                         Bf16GemmContext* bf16_gemm) {
    constexpr int kHeads       = Shape::kHeads;
    constexpr int kQkHeads     = Shape::kQkHeads;
    constexpr int kDim         = Shape::kDim;
    constexpr int kQk          = Shape::kQk;
    constexpr int kValue       = Shape::kValue;
    constexpr int kConvolution = Shape::kConvolution;
    const cudaStream_t stream  = execution.stream();
    NINFER_PERF_SCOPE(
        "gdn.prefill", input.ne[1], 1, 0,
        flash_next_work::gdn(input.ne[1], 1, false, true, fp8_row_weight(weights.query_key_value)));

    validate<Shape>(input, weights, convolution_state_in, convolution_state_out, recurrent_state_in,
                    recurrent_state_out, destination);
    const int tokens = input.ne[1];
    auto scope       = workspace.scope();
    Tensor g         = workspace.alloc(DType::FP32, {kHeads, tokens});
    Tensor beta      = workspace.alloc(DType::FP32, {kHeads, tokens});
    project_control_gating<Shape>(input, weights, g, beta, tokens, workspace, stream, bf16_gemm);

    Tensor projected = workspace.alloc(DType::BF16, {kConvolution, tokens});
    Tensor z         = workspace.alloc(DType::BF16, {kValue, tokens});
    linear(input, weights.query_key_value, projected, stream, bf16_gemm);
    linear(input, weights.output_gate, z, stream, bf16_gemm);
    Tensor q                  = workspace.alloc(DType::BF16, {kQk, tokens});
    Tensor k                  = workspace.alloc(DType::BF16, {kQk, tokens});
    Tensor v                  = workspace.alloc(DType::BF16, {kValue, tokens});
    Tensor convolution_weight = weights.convolution;
    causal_conv1d_silu_split(projected, convolution_weight, convolution_state_in,
                             convolution_state_out, q, k, v, stream);

    Tensor recurrent       = workspace.alloc(DType::BF16, {kValue, tokens});
    Tensor q_heads         = q.view({kDim, kQkHeads, tokens});
    Tensor k_heads         = k.view({kDim, kQkHeads, tokens});
    Tensor v_heads         = v.view({kDim, kHeads, tokens});
    Tensor recurrent_heads = recurrent.view({kDim, kHeads, tokens});
    gated_delta_net(q_heads, k_heads, v_heads, g, beta, 0.08838834764831845F, true, workspace,
                    recurrent_state_in, recurrent_state_out, recurrent_heads, execution);
    Tensor normalized       = workspace.alloc(DType::BF16, {kValue, tokens});
    Tensor z_heads          = z.view({kDim, kHeads, tokens});
    Tensor normalized_heads = normalized.view({kDim, kHeads, tokens});
    sigmoid_gated_rmsnorm(recurrent_heads, weights.norm, z_heads, 1.0e-6F, normalized_heads,
                          stream);
    linear(normalized, weights.output, destination, stream, bf16_gemm);
}

template <class Shape>
void flash_next_gdn_batch_update_impl(const Tensor& input, const FlashNextGdnWeights& weights,
                                      Tensor& convolution_states, Tensor& recurrent_states,
                                      const Tensor& source_slots, const Tensor& destination_slots,
                                      Tensor& destination, MemoryArena& workspace,
                                      cudaStream_t stream) {
    constexpr int kHidden      = Shape::kHidden;
    constexpr int kHeads       = Shape::kHeads;
    constexpr int kQkHeads     = Shape::kQkHeads;
    constexpr int kQk          = Shape::kQk;
    constexpr int kValue       = Shape::kValue;
    constexpr int kDim         = Shape::kDim;
    constexpr int kConvolution = Shape::kConvolution;
    NINFER_PERF_SCOPE("gdn.update", input.ne[1], input.ne[1], 0,
                      flash_next_work::gdn(input.ne[1], input.ne[1], false, false,
                                           fp8_row_weight(weights.query_key_value)));

    const int batch = input.ne[1];
    if (batch <= 0 || batch > 8 || input.dtype != DType::BF16 || !input.is_contiguous() ||
        input.ne[0] != kHidden || destination.dtype != DType::BF16 ||
        !destination.is_contiguous() || destination.ne[0] != kHidden ||
        destination.ne[1] != batch || convolution_states.dtype != DType::BF16 ||
        !convolution_states.is_contiguous() || convolution_states.ne[0] != kConvolution ||
        convolution_states.ne[1] != 3 || recurrent_states.dtype != DType::FP32 ||
        !recurrent_states.is_contiguous() || recurrent_states.ne[0] != kDim ||
        recurrent_states.ne[1] != kDim || recurrent_states.ne[2] != kHeads ||
        source_slots.dtype != DType::I32 || destination_slots.dtype != DType::I32 ||
        source_slots.ne[0] != batch || destination_slots.ne[0] != batch) {
        throw std::invalid_argument("flash_next_gdn_batch_update: invalid exact geometry");
    }
    validate<Shape>(input, weights, convolution_states.slice(2, 0, 1).view({kConvolution, 3}),
                    convolution_states.slice(2, 0, 1).view({kConvolution, 3}),
                    recurrent_states.slice(3, 0, 1).view({kDim, kDim, kHeads}),
                    recurrent_states.slice(3, 0, 1).view({kDim, kDim, kHeads}), destination);

    auto scope       = workspace.scope();
    Tensor g         = workspace.alloc(DType::FP32, {kHeads, batch});
    Tensor beta      = workspace.alloc(DType::FP32, {kHeads, batch});
    Tensor z         = workspace.alloc(DType::BF16, {kValue, batch});
    Tensor convolved = workspace.alloc(DType::BF16, {kConvolution, batch});
    // The fused one-launch decode input block (the reference's conv_control schedule). It fires
    // only on the one-token row-scaled-FP8 route with BF16 a/b control rows: the BF16-dense
    // quality lane keeps the unfused trio, and the 125B leaf keeps its current route.
    bool fused = false;
    if constexpr (detail::flash_next_gdn::gdn_conv_control_geometry<Shape>) {
        if (batch == 1 && detail::fp8_row_weight(weights.query_key_value) &&
            detail::fp8_row_weight(weights.output_gate) && bf16_control_rows(weights)) {
            // The unfused route validates the same two FP8 objects inside linear(); the fused
            // kernel reads their code and scale planes directly, so the plane geometry and the
            // vector-load alignment are validated here, before the one launch (a malformed
            // operand throws instead of being read).
            (void)detail::validate_fp8_weight(weights.query_key_value,
                                              "flash_next_gdn: invalid qkv projection");
            (void)detail::validate_fp8_weight(weights.output_gate,
                                              "flash_next_gdn: invalid output gate");
            if (!aligned16(input.data) || !aligned16(weights.a_projection.qdata) ||
                !aligned16(weights.b_projection.qdata)) {
                throw std::invalid_argument(
                    "flash_next_gdn: fused input block operands must be 16-byte aligned");
            }
            const detail::flash_next_gdn::GdnConvControlRows control{
                static_cast<const __nv_bfloat16*>(weights.a_projection.qdata),
                static_cast<const __nv_bfloat16*>(weights.b_projection.qdata),
                static_cast<const float*>(weights.a_log.data),
                static_cast<const float*>(weights.dt_bias.data),
                static_cast<float*>(g.data),
                static_cast<float*>(beta.data)};
            const detail::flash_next_gdn::GdnConvControlWindow window{
                static_cast<__nv_bfloat16*>(convolution_states.data),
                static_cast<const std::int32_t*>(source_slots.data),
                static_cast<const std::int32_t*>(destination_slots.data),
                convolution_states.nb[2] / static_cast<std::int64_t>(sizeof(__nv_bfloat16)),
                static_cast<const __nv_bfloat16*>(weights.convolution.data)};
            detail::flash_next_gdn::launch_gdn_conv_control<Shape>(
                static_cast<const __nv_bfloat16*>(input.data),
                detail::fp8_a16_operands(input, weights.query_key_value),
                detail::fp8_a16_operands(input, weights.output_gate), control, window,
                static_cast<__nv_bfloat16*>(convolved.data), static_cast<__nv_bfloat16*>(z.data),
                stream);
            fused = true;
        }
    }
    if (!fused) {
        project_control_gating<Shape>(input, weights, g, beta, batch, workspace, stream, nullptr);
        Tensor projected = workspace.alloc(DType::BF16, {kConvolution, batch});
        linear(input, weights.query_key_value, projected, stream);
        linear(input, weights.output_gate, z, stream);
        Tensor convolution_weight = weights.convolution;
        Tensor projected_batch    = projected.view({kConvolution, 1, batch});
        Tensor convolved_batch    = convolved.view({kConvolution, 1, batch});
        causal_conv1d_silu_snapshot(projected_batch, convolution_weight, convolution_states,
                                    Tensor{}, source_slots, destination_slots, convolved_batch,
                                    stream);
    }
    Tensor recurrent       = workspace.alloc(DType::BF16, {kValue, batch});
    Tensor g_batch         = g.view({kHeads, 1, batch});
    Tensor beta_batch      = beta.view({kHeads, 1, batch});
    Tensor recurrent_batch = recurrent.view({kDim, kHeads, 1, batch});
    detail::gated_delta_net::launch_recurrent_batch_update_packed_qkv(
        convolved, kQkHeads, kHeads, g_batch, beta_batch, 0.08838834764831845F, recurrent_states,
        source_slots, destination_slots, recurrent_batch, stream);
    Tensor normalized       = workspace.alloc(DType::BF16, {kValue, batch});
    Tensor z_heads          = z.view({kDim, kHeads, batch});
    Tensor recurrent_heads  = recurrent.view({kDim, kHeads, batch});
    Tensor normalized_heads = normalized.view({kDim, kHeads, batch});
    sigmoid_gated_rmsnorm(recurrent_heads, weights.norm, z_heads, 1.0e-6F, normalized_heads,
                          stream);
    linear(normalized, weights.output, destination, stream);
}

template <class Shape>
void flash_next_gdn_replay_record_impl(const Tensor& input, const FlashNextGdnWeights& weights,
                                       Tensor& convolution_states, Tensor& recurrent_states,
                                       const Tensor& valid_columns, const Tensor& source_slots,
                                       GdnReplayRecordLayer records, Tensor& destination,
                                       MemoryArena& workspace, cudaStream_t stream,
                                       const FlashNextGdnPendingFold* pending) {
    constexpr int kHidden      = Shape::kHidden;
    constexpr int kHeads       = Shape::kHeads;
    constexpr int kQkHeads     = Shape::kQkHeads;
    constexpr int kQk          = Shape::kQk;
    constexpr int kDim         = Shape::kDim;
    constexpr int kValue       = Shape::kValue;
    constexpr int kConvolution = Shape::kConvolution;
    NINFER_PERF_SCOPE("gdn.record", input.ne[1], records.conv.ne[2], 0,
                      flash_next_work::gdn(input.ne[1], records.conv.ne[2], true, false,
                                           fp8_row_weight(weights.query_key_value)));

    const int width  = records.conv.ne[1];
    const int batch  = records.conv.ne[2];
    const int tokens = width * batch;
    if (width < 2 || width > 16 || batch <= 0 || batch > 8 || input.ne[1] != tokens ||
        input.dtype != DType::BF16 || !input.is_contiguous() || input.ne[0] != kHidden ||
        destination.dtype != DType::BF16 || !destination.is_contiguous() ||
        destination.ne[0] != kHidden || destination.ne[1] != tokens ||
        convolution_states.dtype != DType::BF16 || !convolution_states.is_contiguous() ||
        convolution_states.ne[0] != kConvolution || convolution_states.ne[1] != 3 ||
        recurrent_states.dtype != DType::FP32 || !recurrent_states.is_contiguous() ||
        recurrent_states.ne[0] != kDim || recurrent_states.ne[1] != kDim ||
        recurrent_states.ne[2] != kHeads || valid_columns.dtype != DType::I32 ||
        valid_columns.ne[0] != batch || source_slots.dtype != DType::I32 ||
        source_slots.ne[0] != batch || records.conv.dtype != DType::BF16 ||
        records.conv.ne[0] != kConvolution || records.key.dtype != DType::BF16 ||
        records.key.ne[0] != kDim || records.key.ne[1] != kQkHeads || records.key.ne[2] != width ||
        records.key.ne[3] != batch || records.value.dtype != DType::BF16 ||
        records.value.ne[0] != kDim || records.value.ne[1] != kHeads ||
        records.value.ne[2] != width || records.value.ne[3] != batch ||
        records.gate.dtype != DType::FP32 || records.gate.ne[0] != 2 ||
        records.gate.ne[1] != kHeads || records.gate.ne[2] != width ||
        records.gate.ne[3] != batch) {
        throw std::invalid_argument("flash_next_gdn_replay_record: invalid exact geometry");
    }
    PendingConvFold pending_conv{nullptr, 0, nullptr, 0};
    if (pending != nullptr) {
        const int pending_rows               = pending->rows.ne[1];
        const GdnReplayRecordLayer& previous = pending->records;
        if (pending->rows.dtype != DType::I32 || pending->rows.ne[0] != 4 || pending_rows <= 0 ||
            pending_rows > 8 || !pending->rows.is_contiguous() ||
            previous.conv.dtype != DType::BF16 || previous.conv.ne[0] != kConvolution ||
            previous.conv.ne[1] != width || previous.conv.ne[2] != pending_rows ||
            !previous.conv.is_contiguous() || previous.conv.data == records.conv.data) {
            throw std::invalid_argument(
                "flash_next_gdn_replay_record: invalid pending fold (rows, or conv records that "
                "are not a separate copy of the previous round)");
        }
        pending_conv = {static_cast<const std::int32_t*>(pending->rows.data), pending_rows,
                        static_cast<const __nv_bfloat16*>(previous.conv.data), width};
    }
    validate<Shape>(input, weights, convolution_states.slice(2, 0, 1).view({kConvolution, 3}),
                    convolution_states.slice(2, 0, 1).view({kConvolution, 3}),
                    recurrent_states.slice(3, 0, 1).view({kDim, kDim, kHeads}),
                    recurrent_states.slice(3, 0, 1).view({kDim, kDim, kHeads}), destination);

    auto scope  = workspace.scope();
    Tensor g    = workspace.alloc(DType::FP32, {kHeads, tokens});
    Tensor beta = workspace.alloc(DType::FP32, {kHeads, tokens});
    project_control_gating<Shape>(input, weights, g, beta, tokens, workspace, stream, nullptr);
    Tensor projected = workspace.alloc(DType::BF16, {kConvolution, tokens});
    Tensor z         = workspace.alloc(DType::BF16, {kValue, tokens});
    linear(input, weights.query_key_value, projected, stream);
    linear(input, weights.output_gate, z, stream);
    Tensor q = workspace.alloc(DType::BF16, {kQk, tokens});
    Tensor k = workspace.alloc(DType::BF16, {kQk, tokens});
    Tensor v = workspace.alloc(DType::BF16, {kValue, tokens});
    // One block column per 256 channels: the convolution width of the selected geometry.
    const dim3 conv_grid(Shape::kConvolution / 256, static_cast<unsigned int>(batch));
    conv_replay_record_kernel<Shape><<<conv_grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(projected.data),
        static_cast<const __nv_bfloat16*>(weights.convolution.data),
        static_cast<__nv_bfloat16*>(convolution_states.data),
        static_cast<const std::int32_t*>(valid_columns.data),
        static_cast<const std::int32_t*>(source_slots.data),
        static_cast<__nv_bfloat16*>(records.conv.data), static_cast<__nv_bfloat16*>(q.data),
        static_cast<__nv_bfloat16*>(k.data), static_cast<__nv_bfloat16*>(v.data), width, batch,
        static_cast<std::int64_t>(kConvolution) * 3, pending_conv);
    CUDA_CHECK(cudaGetLastError());
    Tensor recurrent       = workspace.alloc(DType::BF16, {kValue, tokens});
    Tensor q_batch         = q.view({kDim, kQkHeads, width, batch});
    Tensor k_batch         = k.view({kDim, kQkHeads, width, batch});
    Tensor v_batch         = v.view({kDim, kHeads, width, batch});
    Tensor g_batch         = g.view({kHeads, width, batch});
    Tensor beta_batch      = beta.view({kHeads, width, batch});
    Tensor recurrent_batch = recurrent.view({kDim, kHeads, width, batch});
    if (pending != nullptr) {
        const GdnPendingFold recurrent_pending{pending->rows, pending->records.key,
                                               pending->records.value, pending->records.gate};
        gated_delta_net_fold_replay_record(
            q_batch, k_batch, v_batch, g_batch, beta_batch, 0.08838834764831845F, recurrent_states,
            valid_columns, source_slots,
            GdnRecurrenceRecords{records.key, records.value, records.gate}, recurrent_batch,
            recurrent_pending, stream);
    } else {
        gated_delta_net_replay_record(
            q_batch, k_batch, v_batch, g_batch, beta_batch, 0.08838834764831845F, recurrent_states,
            valid_columns, source_slots,
            GdnRecurrenceRecords{records.key, records.value, records.gate}, recurrent_batch,
            stream);
    }
    Tensor normalized       = workspace.alloc(DType::BF16, {kValue, tokens});
    Tensor recurrent_heads  = recurrent.view({kDim, kHeads, tokens});
    Tensor z_heads          = z.view({kDim, kHeads, tokens});
    Tensor normalized_heads = normalized.view({kDim, kHeads, tokens});
    sigmoid_gated_rmsnorm(recurrent_heads, weights.norm, z_heads, 1.0e-6F, normalized_heads,
                          stream);
    linear(normalized, weights.output, destination, stream);
}

} // namespace

std::size_t flash_next_gdn_workspace_capacity_bytes(FlashNextGdnGeometry geometry,
                                                    std::int32_t tokens) {
    switch (geometry) {
    case FlashNextGdnGeometry::Flash2560_16x48:
        return workspace_capacity_bytes<Gdn125B>(tokens);
    case FlashNextGdnGeometry::Flash2048_16x32:
        return workspace_capacity_bytes<Gdn35B>(tokens);
    }
    throw std::logic_error("flash_next_gdn: unhandled geometry");
}

// The family runtime sizes the block's arena from the token envelope alone, before a particular
// call's operands exist, so this form is the peak over the registered geometries. A caller that
// knows its geometry uses the tagged overload above for its exact requirement.
std::size_t flash_next_gdn_workspace_capacity_bytes(std::int32_t tokens) {
    return std::max(workspace_capacity_bytes<Gdn125B>(tokens),
                    workspace_capacity_bytes<Gdn35B>(tokens));
}

void flash_next_gdn(const Tensor& input, const FlashNextGdnWeights& weights,
                    const Tensor& convolution_state_in, Tensor& convolution_state_out,
                    const Tensor& recurrent_state_in, Tensor& recurrent_state_out,
                    Tensor& destination, MemoryArena& workspace, CudaExecutionView execution,
                    Bf16GemmContext* bf16_gemm) {
    switch (select_geometry(input, convolution_state_in, recurrent_state_in)) {
    case FlashNextGdnGeometry::Flash2560_16x48:
        return flash_next_gdn_impl<Gdn125B>(
            input, weights, convolution_state_in, convolution_state_out, recurrent_state_in,
            recurrent_state_out, destination, workspace, execution, bf16_gemm);
    case FlashNextGdnGeometry::Flash2048_16x32:
        return flash_next_gdn_impl<Gdn35B>(
            input, weights, convolution_state_in, convolution_state_out, recurrent_state_in,
            recurrent_state_out, destination, workspace, execution, bf16_gemm);
    }
    throw std::logic_error("flash_next_gdn: unhandled geometry");
}

void flash_next_gdn_batch_update(const Tensor& input, const FlashNextGdnWeights& weights,
                                 Tensor& convolution_states, Tensor& recurrent_states,
                                 const Tensor& source_slots, const Tensor& destination_slots,
                                 Tensor& destination, MemoryArena& workspace, cudaStream_t stream) {
    switch (select_geometry(input, convolution_states, recurrent_states)) {
    case FlashNextGdnGeometry::Flash2560_16x48:
        return flash_next_gdn_batch_update_impl<Gdn125B>(
            input, weights, convolution_states, recurrent_states, source_slots, destination_slots,
            destination, workspace, stream);
    case FlashNextGdnGeometry::Flash2048_16x32:
        return flash_next_gdn_batch_update_impl<Gdn35B>(
            input, weights, convolution_states, recurrent_states, source_slots, destination_slots,
            destination, workspace, stream);
    }
    throw std::logic_error("flash_next_gdn: unhandled geometry");
}

void flash_next_gdn_replay_record(const Tensor& input, const FlashNextGdnWeights& weights,
                                  Tensor& convolution_states, Tensor& recurrent_states,
                                  const Tensor& valid_columns, const Tensor& source_slots,
                                  GdnReplayRecordLayer records, Tensor& destination,
                                  MemoryArena& workspace, cudaStream_t stream,
                                  const FlashNextGdnPendingFold* pending) {
    switch (select_geometry(input, convolution_states, recurrent_states)) {
    case FlashNextGdnGeometry::Flash2560_16x48:
        return flash_next_gdn_replay_record_impl<Gdn125B>(
            input, weights, convolution_states, recurrent_states, valid_columns, source_slots,
            records, destination, workspace, stream, pending);
    case FlashNextGdnGeometry::Flash2048_16x32:
        return flash_next_gdn_replay_record_impl<Gdn35B>(
            input, weights, convolution_states, recurrent_states, valid_columns, source_slots,
            records, destination, workspace, stream, pending);
    }
    throw std::logic_error("flash_next_gdn: unhandled geometry");
}

} // namespace ninfer::ops
