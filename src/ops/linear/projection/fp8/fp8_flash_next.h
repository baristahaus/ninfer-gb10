#pragma once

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
template <int PackedRows, int Hidden, int QuerySize>
void launch_fp8_query_gate_decode(const Tensor& x, const Weight& weight, Tensor& query,
                                  Tensor& gate, cudaStream_t stream);
extern template void launch_fp8_query_gate_decode<12288, 2560, 6144>(const Tensor&, const Weight&,
                                                                     Tensor&, Tensor&,
                                                                     cudaStream_t);
// The Qwen4-35B-A3B QSA (Flash2048_16x2): packed 8192 rows over hidden 2048, 4096 outputs.
extern template void launch_fp8_query_gate_decode<8192, 2048, 4096>(const Tensor&, const Weight&,
                                                                    Tensor&, Tensor&,
                                                                    cudaStream_t);

} // namespace ninfer::ops::detail::flash_next
