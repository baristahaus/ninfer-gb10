#include "ops/linear_attention/gated_delta_net/recurrence/launch.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/linear_attention/gated_delta_net/recurrence/recurrent_io.cuh"
#include "ops/linear_attention/gated_delta_net/kernels/recurrent_subgroup.cuh"
#include "core/device.h"
#include <cuda_bf16.h>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail::gated_delta_net {
namespace {
template <bool NormalizeQK>
void launch_recurrent_direct_fixed(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   const Tensor& state_read, Tensor& state_write, Tensor& out,
                                   cudaStream_t stream) {
    const auto heads = HeadMap::of(q.ne[1], v.ne[1]);
    const dim3 grid(static_cast<unsigned>(v.ne[1]), 1, static_cast<unsigned>(kStateDim / kBlockDv));
    const dim3 block(common::kWarpSize, kNumWarps, 1);
    recurrent_bf16_direct_kernel<NormalizeQK><<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const __nv_bfloat16*>(v.data), static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data), static_cast<const float*>(state_read.data),
        static_cast<float*>(state_write.data), static_cast<__nv_bfloat16*>(out.data), q.ne[2],
        heads, scale);
    CUDA_CHECK(cudaGetLastError());
}

template <bool NormalizeInputs>
void launch_recurrent_batch_update_fixed(const Tensor& q, const Tensor& k, const Tensor& v,
                                         const Tensor& g, const Tensor& beta, float scale,
                                         Tensor& ssm_states, const Tensor& source_state_slots,
                                         const Tensor& destination_state_slots, Tensor& out,
                                         cudaStream_t stream) {
    const auto heads = HeadMap::of(q.ne[1], v.ne[1]);
    const dim3 grid(static_cast<unsigned>(v.ne[1]), static_cast<unsigned>(q.ne[3]),
                    static_cast<unsigned>(kStateDim / kBlockDv));
    const dim3 block(common::kWarpSize, kNumWarps, 1);
    const std::int64_t state_slot_stride =
        ssm_states.nb[3] / static_cast<std::int64_t>(sizeof(float));
    const BatchUpdateAccess access{
        static_cast<const __nv_bfloat16*>(q.data),
        static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const __nv_bfloat16*>(v.data),
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        static_cast<const float*>(ssm_states.data),
        static_cast<float*>(ssm_states.data),
        static_cast<const std::int32_t*>(source_state_slots.data),
        static_cast<const std::int32_t*>(destination_state_slots.data),
        static_cast<__nv_bfloat16*>(out.data),
        heads,
        state_slot_stride,
        scale,
    };
    recurrent_batch_update_kernel<NormalizeInputs><<<grid, block, 0, stream>>>(access);
    CUDA_CHECK(cudaGetLastError());
}

// The packed batch update runs the same transition formulation as every other recurrence on
// this target (recurrent_batch_update_kernel, the replay record, the fold, and the fused
// fold-record all share run_recurrent_sequence's per-lane segments and 32-lane XOR tree). The
// desynced speculative rounds route one row's state contribution through this direct path and
// the other rows' through the record/fold commit, so any reduction-order difference between the
// two would surface as a one-ulp row-dependent state drift.
template <int QkHeads, int ValueHeads, bool Normalize>
__global__
__launch_bounds__(128,
                  2) void packed_batch_kernel(PackedBatchUpdateAccess<QkHeads, ValueHeads> access) {
    const RecurrentCoordinates coord = access.coordinates();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    run_recurrent_sequence<Normalize, OutputEffects>(state, access, coord, 1);
    store_state_tile(state, access.state_write_base(coord), coord);
}

// One registered packed-decode geometry. The packed rows are the convolution output width, so the
// instantiation's head counts fix the operand shape the caller must present.
template <int QkHeads, int ValueHeads>
void launch_packed_batch(const Tensor& packed_qkv, const Tensor& g, const Tensor& beta, float scale,
                         Tensor& ssm_states, const Tensor& source_state_slots,
                         const Tensor& destination_state_slots, Tensor& out, cudaStream_t stream) {
    constexpr int kPackedRows = (2 * QkHeads + ValueHeads) * kStateDim;
    if (packed_qkv.ne[0] != kPackedRows || packed_qkv.ne[1] <= 0 || packed_qkv.ne[1] > 8 ||
        !packed_qkv.is_contiguous()) {
        throw std::invalid_argument("packed GDN batch update: unsupported exact geometry");
    }
    using Access = PackedBatchUpdateAccess<QkHeads, ValueHeads>;
    const Access access{static_cast<const __nv_bfloat16*>(packed_qkv.data),
                        static_cast<const float*>(g.data),
                        static_cast<const float*>(beta.data),
                        static_cast<const float*>(ssm_states.data),
                        static_cast<float*>(ssm_states.data),
                        static_cast<const std::int32_t*>(source_state_slots.data),
                        static_cast<const std::int32_t*>(destination_state_slots.data),
                        static_cast<__nv_bfloat16*>(out.data),
                        HeadMap::of(QkHeads, ValueHeads),
                        ssm_states.nb[3] / std::int64_t(sizeof(float)),
                        scale};
    const dim3 grid(ValueHeads, static_cast<unsigned>(packed_qkv.ne[1]), kStateDim / kBlockDv);
    const dim3 block(32, kNumWarps);
    packed_batch_kernel<QkHeads, ValueHeads, true><<<grid, block, 0, stream>>>(access);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

void launch_recurrent_inout(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, bool normalize_qk,
                            const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                            cudaStream_t stream) {
    if (normalize_qk) {
        launch_recurrent_direct_fixed<true>(q, k, v, g, beta, scale, ssm_state_in, ssm_state_out,
                                            out, stream);
    } else {
        launch_recurrent_direct_fixed<false>(q, k, v, g, beta, scale, ssm_state_in, ssm_state_out,
                                             out, stream);
    }
}

void launch_recurrent_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   bool normalize_qk, Tensor& ssm_states,
                                   const Tensor& source_state_slots,
                                   const Tensor& destination_state_slots, Tensor& out,
                                   cudaStream_t stream) {
    if (normalize_qk) {
        launch_recurrent_batch_update_fixed<true>(q, k, v, g, beta, scale, ssm_states,
                                                  source_state_slots, destination_state_slots, out,
                                                  stream);
    } else {
        launch_recurrent_batch_update_fixed<false>(q, k, v, g, beta, scale, ssm_states,
                                                   source_state_slots, destination_state_slots, out,
                                                   stream);
    }
}

void launch_recurrent_batch_update_packed_qkv(const Tensor& packed_qkv, std::int32_t qk_heads,
                                              std::int32_t value_heads, const Tensor& g,
                                              const Tensor& beta, float scale, Tensor& ssm_states,
                                              const Tensor& source_state_slots,
                                              const Tensor& destination_state_slots, Tensor& out,
                                              cudaStream_t stream) {
    // The registered packed-decode geometries: the Flash-Next 125B GDN block and its Qwen4-35B-A3B
    // sibling. Any other head profile takes the unpadded batch-update route.
    if (qk_heads == 16 && value_heads == 48) {
        return launch_packed_batch<16, 48>(packed_qkv, g, beta, scale, ssm_states,
                                           source_state_slots, destination_state_slots, out,
                                           stream);
    }
    if (qk_heads == 16 && value_heads == 32) {
        return launch_packed_batch<16, 32>(packed_qkv, g, beta, scale, ssm_states,
                                           source_state_slots, destination_state_slots, out,
                                           stream);
    }
    throw std::invalid_argument("packed GDN batch update: unsupported exact geometry");
}

} // namespace ninfer::ops::detail::gated_delta_net
