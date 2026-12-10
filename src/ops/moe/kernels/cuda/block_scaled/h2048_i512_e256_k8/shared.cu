// Shared-expert path for the h2048_i512_e256_k8 block-scaled MoE.
//
// The 35B shared expert is the Q8 group-32 row-split FFN the loader builds
// (prepare_linear_swiglu_weight), not the BF16 contiguous term the 2560 shape
// uses, so both kernels below decode int8 codes with an FP16 scale per
// 32-element group. Row-major planes: codes [N,K], scales [N,K/32] as FP16.
//
// Routing is NOT done here. The complete op calls the routing op
// (ops::topk_softmax_route), which already has an h2048_e256_k8 instantiation,
// and passes the resulting ids/coefficients plus the shared gate.
#include "core/pdl.cuh"
#include "ops/moe/kernels/cuda/block_scaled/h2048_i512_e256_k8/output.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/integer.cuh"

namespace ninfer::ops::detail::moe_cuda::block_scaled::h2048_i512_e256_k8 {
namespace {
using namespace common;

struct Q8Matrix {
    const std::int8_t* codes;
    const __half* scales;

    __device__ __forceinline__ float scale(int row, int k, int K) const {
        return __half2float(scales[std::int64_t(row) * (K / Q8RowSplitStorage::kGroupK) + k /
                                                            Q8RowSplitStorage::kGroupK]);
    }
};

// One warp produces one output row of the shared activation (gate) or one row
// of the shared contribution (down). Used for short batches, where the whole
// shared weight set is streamed once and MMA staging would dominate.
template <int Intermediate, class Output>
__global__ void shared_vector_gate(const __nv_bfloat16* x, Q8Matrix weights, float* activation,
                                   bool programmatic) {
    // Programmatic dependent of the route selection (`beta` is its output), and itself a
    // producer for the shared down kernel.
    if (programmatic) { pdl::trigger_dependents(); }
    if (programmatic) { pdl::wait_for_dependencies(); }
    const int row   = blockIdx.x * 4 + (threadIdx.x >> 5), token = blockIdx.y, lane = threadIdx.x & 31;
    const auto* gate = weights.codes + std::int64_t(row) * kHidden;
    const auto* up   = gate + std::int64_t(Intermediate) * kHidden;
    float sum = 0, product = 0;
    for (int k = lane * 8; k < kHidden; k += 32 * 8) {
        const float gs = weights.scale(row, k, kHidden), us = weights.scale(row + Intermediate, k, kHidden);
        const auto xv = load_vec<uint4>(x + std::int64_t(token) * kHidden + k);
        const auto gc = load_vec<uint2>(gate + k);
        const auto uc = load_vec<uint2>(up + k);
        const std::int8_t* g = reinterpret_cast<const std::int8_t*>(&gc);
        const std::int8_t* u = reinterpret_cast<const std::int8_t*>(&uc);
        const unsigned* words = reinterpret_cast<const unsigned*>(&xv);
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const auto value = bf16x2_bits_to_float2(words[pair]);
            sum     = fmaf(static_cast<float>(g[pair * 2]) * gs, value.x, sum);
            sum     = fmaf(static_cast<float>(g[pair * 2 + 1]) * gs, value.y, sum);
            product = fmaf(static_cast<float>(u[pair * 2]) * us, value.x, product);
            product = fmaf(static_cast<float>(u[pair * 2 + 1]) * us, value.y, product);
        }
    }
    sum     = warp_reduce_sum(sum);
    product = warp_reduce_sum(product);
    if (!lane) { activation[std::int64_t(token) * Intermediate + row] = silu(sum) * product; }
}

template <int Intermediate, class Output>
__global__ void shared_vector_down(const float* activation, Q8Matrix weights, Storage storage,
                                   const float* coefficients, const float* beta, Output output,
                                   bool programmatic) {
    // Programmatic dependent of the shared gate (`activation` is its output).
    if (programmatic) { pdl::trigger_dependents(); }
    if (programmatic) { pdl::wait_for_dependencies(); }
    const int row   = blockIdx.x * 4 + (threadIdx.x >> 5), token = blockIdx.y, lane = threadIdx.x & 31;
    const auto* w   = weights.codes + std::int64_t(row) * Intermediate;
    float sum = 0;
    for (int k = lane; k < Intermediate; k += 32) {
        sum = fmaf(static_cast<float>(w[k]) * weights.scale(row, k, Intermediate),
                   activation[std::int64_t(token) * Intermediate + k], sum);
    }
    sum = warp_reduce_sum(sum);
    if (!lane) {
        const int i = token * kHidden + row;
        output.store(i, output.initial(i) + routed_value(token, row, storage, coefficients) +
                            beta[token] * sum);
    }
}

// Tensor-core path for batches wide enough to amortize the shared weights. The
// weight tile cannot use cp.async (it must be dequantized on the way in), so
// the pipeline prefetches one stage of activations asynchronously and loads the
// matching weight tile into the other buffer synchronously.
template <bool Gate, int Columns, int Intermediate, bool SplitActivation, class Output>
__global__ __launch_bounds__(128) void shared_mma(const __nv_bfloat16* x, Q8Matrix weights,
                                                 Storage storage, const float* coefficients,
                                                 const float* beta, Output output, int tokens) {
    constexpr int BK = 64, BN = Columns, Rows = Gate ? 32 : 64, K = Gate ? kHidden : Intermediate;
    constexpr int WarpColumns = BN / 2, NT = WarpColumns / 8;
    constexpr int Planes = Gate || !SplitActivation ? 1 : 2;
    __shared__ __align__(16) __nv_bfloat16 ws[2][64 * BK];
    __shared__ __align__(16) __nv_bfloat16 xs[2][Planes][BN * BK];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wm = warp % 2, wn = warp / 2;
    const int row0   = blockIdx.x * Rows;
    const int token0 = blockIdx.y * BN;
    auto* h          = static_cast<__nv_bfloat16*>(storage.shared_activation);
    auto stage = [&](int s, int kt) {
        for (int task = threadIdx.x; task < BN * (BK / 8); task += 128) {
            const int row = task / (BK / 8), k = task % (BK / 8) * 8;
            const int token = token0 + row;
#pragma unroll
            for (int p = 0; p < Planes; ++p) {
                const auto* source = Gate ? x : h + std::int64_t(p) * tokens * Intermediate;
                source += std::int64_t(token < tokens ? token : 0) * K + kt * BK + k;
                cp_async_zfill<16>(xs[s][p] + row * BK + swizzle_xor_64(row, k), source,
                                   token < tokens ? 16 : 0);
            }
        }
        cp_commit();
    };
    auto load_weights = [&](int s, int kt) {
        // One 16-byte chunk (8 codes) per task. Two chunks per task would be
        // unsafe here: swizzle_xor_64 permutes whole 16-byte chunks inside the
        // 128-byte row, so a paired store at {swizzled base, base + 8 elements}
        // crosses a chunk boundary whenever the swizzle lands on the row's last
        // chunk (swizzle == 56) and spills past the tile's row (last row: past
        // the whole array — the illegal access memcheck caught).
        for (int task = threadIdx.x; task < 64 * (BK / 8); task += 128) {
            const int row = task / (BK / 8), c = task % (BK / 8) * 8;
            // A gate tile covers 32 gate rows plus their 32 up partners.
            const int wr = row0 + (Gate ? (row < 32 ? row : row - 32 + Intermediate) : row);
            const float scale = weights.scale(wr, kt * BK + c, K);
            *reinterpret_cast<int4*>(ws[s] + row * BK + swizzle_xor_64(row, c)) =
                int8_dequant_bf16x8(weights.codes + std::int64_t(wr) * K + kt * BK + c, scale);
        }
    };
    stage(0, 0);
    load_weights(0, 0);
    float acc[2][NT][4] = {};
    for (int kt = 0; kt < K / BK; ++kt) {
        const int s = kt & 1;
        cp_wait<0>();
        __syncthreads();
#pragma unroll
        for (int ki = 0; ki < BK / 16; ++ki) {
            unsigned a[2][4];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int row = (Gate ? wm * 16 + m * 32 : wm * 32 + m * 16) + (lane & 7) +
                                ((lane >> 3 & 1) * 8);
                const int k = ki * 16 + (lane >> 4) * 8;
                ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                            smem_addr(ws[s] + row * BK + swizzle_xor_64(row, k)));
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int row = wn * WarpColumns + n * 8 + (lane & 7);
                const int k   = ki * 16 + ((lane >> 3) & 1) * 8;
#pragma unroll
                for (int p = 0; p < Planes; ++p) {
                    unsigned b[2];
                    ldmatrix_x2(b[0], b[1],
                                smem_addr(xs[s][p] + row * BK + swizzle_xor_64(row, k)));
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        mma_bf16(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3], a[m][0],
                                 a[m][1], a[m][2], a[m][3], b[0], b[1]);
                    }
                }
            }
        }
        __syncthreads();
        if (kt + 1 < K / BK) {
            stage(s ^ 1, kt + 1);
            load_weights(s ^ 1, kt + 1);
        }
    }
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int token = token0 + wn * WarpColumns + n * 8 + (lane & 3) * 2 + (v & 1);
            if (token < tokens) {
                if constexpr (Gate) {
                    const int row              = row0 + wm * 16 + (lane >> 2) + (v / 2) * 8;
                    const float value          = silu(acc[0][n][v]) * acc[1][n][v];
                    const auto hi              = __float2bfloat16_rn(value);
                    const int index            = token * Intermediate + row;
                    h[index]                   = hi;
                    if constexpr (SplitActivation)
                        h[tokens * Intermediate + index] =
                            __float2bfloat16_rn(value - __bfloat162float(hi));
                } else {
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        const int row = row0 + wm * 32 + m * 16 + (lane >> 2) + (v / 2) * 8;
                        const int i   = token * kHidden + row;
                        output.store(i, output.initial(i) +
                                            routed_value(token, row, storage, coefficients) +
                                            beta[token] * acc[m][n][v]);
                    }
                }
            }
        }
    }
}

template <int Intermediate, bool SplitActivation>
void launch_shared_impl(const Tensor& x, const ScaledSwiGLUTerm& shared, const ExpertRoutes& routes,
                        MoeEpilogue mode, Tensor& destination, const Storage& storage,
                        const Plan& plan, CudaExecutionView execution) {
    const auto stream   = execution.stream();
    const auto* input   = static_cast<const __nv_bfloat16*>(x.data);
    const auto& gate_up = shared.weights.gate_up.weight;
    const auto& down    = shared.weights.down.weight;
    const Q8Matrix gu{static_cast<const std::int8_t*>(gate_up.qdata),
                      static_cast<const __half*>(gate_up.scales)};
    const Q8Matrix dn{static_cast<const std::int8_t*>(down.qdata),
                      static_cast<const __half*>(down.scales)};
    const auto* coefficients = static_cast<const float*>(routes.coefficients.data);
    const auto* beta         = static_cast<const float*>(shared.coefficients.data);
    const int tokens         = x.ne[1];
    with_output(destination, mode, [&](auto output) {
        if (plan.shared_algorithm == SharedAlgorithm::Vector) {
            if (plan.programmatic) {
                using Output = decltype(output);
                CUDA_CHECK(pdl::launch_dependent({dim3(Intermediate / 4, tokens), 128, 0, stream},
                                                 shared_vector_gate<Intermediate, Output>,
                                                 input, gu,
                                                 static_cast<float*>(storage.shared_activation),
                                                 plan.programmatic));
            } else {
                shared_vector_gate<Intermediate, decltype(output)>
                    <<<dim3(Intermediate / 4, tokens), 128, 0, stream>>>(
                        input, gu, static_cast<float*>(storage.shared_activation),
                        plan.programmatic);
                CUDA_CHECK(cudaGetLastError());
            }
            if (plan.programmatic) {
                using Output = decltype(output);
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(kHidden / 4, tokens), 128, 0, stream},
                    shared_vector_down<Intermediate, Output>,
                    static_cast<const float*>(storage.shared_activation), dn, storage, coefficients,
                    beta, output, plan.programmatic));
            } else {
                shared_vector_down<Intermediate, decltype(output)>
                    <<<dim3(kHidden / 4, tokens), 128, 0, stream>>>(
                        static_cast<const float*>(storage.shared_activation), dn, storage,
                        coefficients, beta, output, plan.programmatic);
                CUDA_CHECK(cudaGetLastError());
            }
        } else {
            const auto launch = [&]<int Columns>() {
                shared_mma<true, Columns, Intermediate, SplitActivation, decltype(output)>
                    <<<dim3(Intermediate / 32, (tokens + Columns - 1) / Columns), 128, 0, stream>>>(
                        input, gu, storage, coefficients, beta, output, tokens);
                CUDA_CHECK(cudaGetLastError());
                shared_mma<false, Columns, Intermediate, SplitActivation, decltype(output)>
                    <<<dim3(kHidden / 64, (tokens + Columns - 1) / Columns), 128, 0, stream>>>(
                        input, dn, storage, coefficients, beta, output, tokens);
            };
            if (plan.shared_columns == 64) {
                launch.template operator()<64>();
            } else {
                launch.template operator()<32>();
            }
        }
        CUDA_CHECK(cudaGetLastError());
    });
}
} // namespace

void launch_shared(const Tensor& x, const ScaledSwiGLUTerm& shared, const ExpertRoutes& routes,
                   MoeEpilogue mode, Tensor& destination, const Storage& storage, const Plan& plan,
                   CudaExecutionView execution) {
    const auto intermediate = shared.weights.down.weight.k;
    if (intermediate != kIntermediate) {
        throw std::invalid_argument("block-scaled MoE: unsupported shared intermediate width");
    }
    if (plan.shared_split_activation) {
        launch_shared_impl<kIntermediate, true>(x, shared, routes, mode, destination, storage, plan,
                                               execution);
    } else {
        launch_shared_impl<kIntermediate, false>(x, shared, routes, mode, destination, storage,
                                                plan, execution);
    }
}
} // namespace ninfer::ops::detail::moe_cuda::block_scaled::h2048_i512_e256_k8
