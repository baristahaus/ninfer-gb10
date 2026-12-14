#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ops/launcher/hyperconnection_math.cuh"

#include <cuda_runtime.h>

namespace ninfer::ops::detail::flash_next {

// Row-scaled FP8 counterparts of the fused BF16 Flash-Next projections, on the same routes as the
// exact Linear problems and differing only in their epilogue or output mapping.
// The HyperConnection down projection with its scaled SiLU, at any token count: a geometry's
// [rank, hidden*kStreams] weight times normalized BF16 [hidden*kStreams, T] into BF16 [rank, T].
template <class Hc>
void launch_fp8_hc_down_silu(const Tensor& x, const Weight& weight, Tensor& out,
                             cudaStream_t stream);
// The HyperConnection up projection at 2..64 tokens with the gate mix fused into its epilogue:
// writes block_input BF16 [hidden, T] from low_rank BF16 [rank, T] and normalized BF16
// [hidden*kStreams, T], and, when given, finishes injection BF16 [4, T] from the FP32 partials.
template <class Hc>
void launch_fp8_hc_up_mix(const Tensor& low_rank, const Weight& weight, const Tensor& normalized,
                          const Tensor* injection_partials, Tensor& block_input, Tensor* injection,
                          cudaStream_t stream);
// The HyperConnection T=1 two-launch block schedule: one launch combines the previous block
// into the state and computes the gated RMSNorm and the down projection's partials (when
// `block` is given), and one programmatic-dependent launch stages the up weights, finishes the
// up projection, the gate mix and the injection. Only the 2048/256 geometry is instantiated.
// The state is read but never written by the first launch; the combined residual is staged and
// copied into `state` by the second launch, after its dependency wait.
template <class Hc>
void launch_fp8_hc_stream_block(const Tensor& state, const Tensor* block, const Tensor* previous,
                                const Tensor& gain, const Weight& down, const Weight& up,
                                const Weight& injection, Tensor& normalized, Tensor& block_input,
                                Tensor* next_injection, MemoryArena& workspace,
                                cudaStream_t stream);
extern template void launch_fp8_hc_stream_block<hyperconnection::Hc2048>(
    const Tensor&, const Tensor*, const Tensor*, const Tensor&, const Weight&, const Weight&,
    const Weight&, Tensor&, Tensor&, Tensor*, MemoryArena&, cudaStream_t);

// Instantiated geometries; the launcher dispatches an operand pair onto one of these.
extern template void launch_fp8_hc_down_silu<hyperconnection::Hc2560>(const Tensor&, const Weight&,
                                                                      Tensor&, cudaStream_t);
extern template void launch_fp8_hc_down_silu<hyperconnection::Hc2048>(const Tensor&, const Weight&,
                                                                      Tensor&, cudaStream_t);
extern template void launch_fp8_hc_up_mix<hyperconnection::Hc2560>(const Tensor&, const Weight&,
                                                                   const Tensor&, const Tensor*,
                                                                   Tensor&, Tensor*, cudaStream_t);
extern template void launch_fp8_hc_up_mix<hyperconnection::Hc2048>(const Tensor&, const Weight&,
                                                                   const Tensor&, const Tensor*,
                                                                   Tensor&, Tensor*, cudaStream_t);
// The QSA packed query/gate projection split into query and gate heads at T=1. PackedRows is
// the packed [query+gate] row count (2 * QuerySize), Hidden the model's hidden width. The
// head split in the epilogue is width-generic (256-wide heads for both packaged models).
template <int PackedRows, int Hidden, int QuerySize, bool Pdl = false>
void launch_fp8_query_gate_decode(const Tensor& x, const Weight& weight, Tensor& query,
                                  Tensor& gate, cudaStream_t stream);
// The Qwen4-35B-A3B QSA decode projection set: the four narrow projections (key, value,
// index-query, index-key) are fused into one sliced-K launch over their concatenated parent rows
// (the segmented row policy keeps each row's arithmetic and weight plane), and the packed
// query/gate follows as a programmatic dependent of that launch. The outputs are bitwise the
// separate launches'.
void launch_fp8_qsa_decode_projections(const Tensor& x, const Weight& key_weight,
                                       const Weight& value_weight, const Weight& index_query_weight,
                                       const Weight& index_key_weight,
                                       const Weight& query_gate_weight, Tensor& key, Tensor& value,
                                       Tensor& index_query, Tensor& index_key, Tensor& query,
                                       Tensor& gate, cudaStream_t stream);
extern template void launch_fp8_query_gate_decode<12288, 2560, 6144>(const Tensor&, const Weight&,
                                                                     Tensor&, Tensor&,
                                                                     cudaStream_t);
// The Qwen4-35B-A3B QSA (Flash2048_16x2): packed 8192 rows over hidden 2048, 4096 outputs.
extern template void launch_fp8_query_gate_decode<8192, 2048, 4096>(const Tensor&, const Weight&,
                                                                    Tensor&, Tensor&, cudaStream_t);

} // namespace ninfer::ops::detail::flash_next
