#include "ops/linear/projection/fp8/fp8_flash_next.h"

#include "core/device.h"
#include "ops/linear/kernels/fp8/fp8_flash_next_route.cuh"
#include "ops/linear/kernels/fp8/fp8_format.h"
#include "ops/linear/projection/fp8/fp8_dense_route.cuh"
#include "ops/linear/projection/fp8/fp8_hc_stream.cuh"
#include "ops/launcher/hyperconnection_math.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail::flash_next {
namespace {

// The HyperConnection projections of one geometry: [rank, hidden*kStreams] down and
// [hidden*kStreams, rank] up. The schedules are the geometry-independent ones tuned on the
// 125B leaf; the shapes, epilogue row policy and shared-memory tiles come from the geometry.
template <class Hc>
using HcDownGeometry = Fp8Geometry<Hc::kRank, Hc::kHyper>;
template <class Hc>
using HcUpGeometry  = Fp8Geometry<Hc::kHyper, Hc::kRank>;
using HcDownGemv    = Fp8A16GemvSchedule<4, 1, 16, 4, Fp8CodeCache::Streaming, 4, 4>;
using QueryGateGemv = Fp8A16GemvSchedule<8, 2, 16, 4, Fp8CodeCache::Default, 1, 2>;

// The BF16 route rounds the projection to BF16 before the 0.25-scaled SiLU; this epilogue keeps
// that represented boundary.
struct Fp8HcDownSiluEpilogue {
    __device__ __forceinline__ float apply(int, int, float value) const {
        const float represented = __bfloat162float(__float2bfloat16_rn(value)) * 0.25F;
        return represented / (1.0F + expf(-represented));
    }
};

// Packed rows alternate one 256-wide query head and its 256-wide gate head.
struct Fp8QueryGateOutput {
    __nv_bfloat16* query;
    __nv_bfloat16* gate;

    __device__ __forceinline__ void store(int parent_row, int, float value) const {
        constexpr int kHeadWidth       = 256;
        constexpr int kPackedHeadWidth = 2 * kHeadWidth;
        const int head                 = parent_row / kPackedHeadWidth;
        const int within_head          = parent_row - head * kPackedHeadWidth;
        const __nv_bfloat16 stored     = __float2bfloat16_rn(value);
        if (within_head < kHeadWidth) {
            query[head * kHeadWidth + within_head] = stored;
        } else {
            gate[head * kHeadWidth + within_head - kHeadWidth] = stored;
        }
    }
};

// The HyperConnection up projection with the gate mix in its epilogue: the stream-quad row
// policy hands each warp the four stream logits of a position, so the gate logits never round
// trip through memory. The first row CTA of each token tile also finishes the injection from the
// normalization's partials.
struct Fp8NoOutput {};

template <class Hc>
struct Fp8HcUpMixEpilogue {
    const __nv_bfloat16* normalized;
    __nv_bfloat16* block_input;
    const float* injection_partials;
    __nv_bfloat16* injection;

    __device__ __forceinline__ void mix_streams(int position, int token,
                                                const float* logits) const {
        hyperconnection::gate_mix_position<Hc>(logits, normalized, block_input, position, token);
    }

    __device__ __forceinline__ void finish_cta(int token_begin, int live_columns, int tid) const {
        if (injection == nullptr) return;
        for (int item = tid; item < hyperconnection::kStreams * live_columns;
             item += static_cast<int>(blockDim.x)) {
            hyperconnection::finish_injection(injection_partials, injection,
                                              item % hyperconnection::kStreams,
                                              token_begin + item / hyperconnection::kStreams);
        }
    }
};

template <class Geometry>
void validate_input(const Tensor& x, const Weight& weight, const char* label) {
    if (x.dtype != DType::BF16 || !x.is_contiguous() || x.ne[0] != Geometry::kInputRows ||
        x.ne[1] <= 0 || weight.n != Geometry::kOutputRows || weight.k != Geometry::kInputRows) {
        throw std::invalid_argument(std::string(label) + ": invalid exact problem");
    }
    (void)validate_fp8_weight(weight, label);
}

} // namespace

template <class Hc>
void launch_fp8_hc_down_silu(const Tensor& x, const Weight& weight, Tensor& out,
                             cudaStream_t stream) {
    using Down = HcDownGeometry<Hc>;
    validate_input<Down>(x, weight, "FP8 HyperConnection down-SiLU");
    if (out.dtype != DType::BF16 || !out.is_contiguous() ||
        out.numel() != static_cast<std::int64_t>(Down::kOutputRows) * x.ne[1]) {
        throw std::invalid_argument("FP8 HyperConnection down-SiLU: invalid output");
    }
    launch_fp8_dense_a16<Down, HcDownGemv>(
        x, weight, LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), Down::kOutputRows},
        Fp8HcDownSiluEpilogue{}, stream);
}

template <class Hc>
void launch_fp8_hc_up_mix(const Tensor& low_rank, const Weight& weight, const Tensor& normalized,
                          const Tensor* injection_partials, Tensor& block_input, Tensor* injection,
                          cudaStream_t stream) {
    using Up = HcUpGeometry<Hc>;
    validate_input<Up>(low_rank, weight, "FP8 HyperConnection up-mix");
    const int tokens = low_rank.ne[1];
    if (tokens < 2 || tokens > 64 || normalized.dtype != DType::BF16 ||
        !normalized.is_contiguous() ||
        normalized.numel() != static_cast<std::int64_t>(Hc::kHyper) * tokens ||
        block_input.dtype != DType::BF16 || !block_input.is_contiguous() ||
        block_input.numel() != static_cast<std::int64_t>(Hc::kHidden) * tokens ||
        (injection != nullptr) != (injection_partials != nullptr) ||
        (injection != nullptr &&
         (injection->dtype != DType::BF16 || !injection->is_contiguous() ||
          injection->numel() != static_cast<std::int64_t>(Hc::kStreams) * tokens ||
          injection_partials->dtype != DType::FP32 || !injection_partials->is_contiguous() ||
          injection_partials->numel() !=
              static_cast<std::int64_t>(hyperconnection::kInjectionPartialsPerToken) * tokens))) {
        throw std::invalid_argument("FP8 HyperConnection up-mix: invalid operands");
    }
    constexpr int K       = Up::kInputRows;
    constexpr int kWide   = sliced_k_warps<K, 8>();
    constexpr int kNarrow = sliced_k_warps<K, 4>();
    using Rows            = Fp8StreamQuadRows<Hc::kHidden>;
    const Fp8HcUpMixEpilogue<Hc> epilogue{
        static_cast<const __nv_bfloat16*>(normalized.data),
        static_cast<__nv_bfloat16*>(block_input.data),
        injection_partials != nullptr ? static_cast<const float*>(injection_partials->data)
                                      : nullptr,
        injection != nullptr ? static_cast<__nv_bfloat16*>(injection->data) : nullptr};
    const auto operands = fp8_a16_operands(low_rank, weight);
    // The same sliced-K instances as the unfused up projection at these widths.
    if (tokens <= 8) {
        return launch_fp8_a16_sliced_k_mma<Fp8ScheduleInstance<Fp8SlicedInstance<8, kWide, 2>, K>>(
            operands, Fp8NoOutput{}, epilogue, stream, Rows{});
    }
    if (tokens <= 16) {
        return launch_fp8_a16_sliced_k_mma<Fp8ScheduleInstance<Fp8SlicedInstance<16, kWide, 2>, K>>(
            operands, Fp8NoOutput{}, epilogue, stream, Rows{});
    }
    if (tokens <= 32) {
        return launch_fp8_a16_sliced_k_mma<
            Fp8ScheduleInstance<Fp8SlicedInstance<16, kNarrow, 2>, K>>(operands, Fp8NoOutput{},
                                                                       epilogue, stream, Rows{});
    }
    launch_fp8_a16_sliced_k_mma<Fp8ScheduleInstance<Fp8SlicedInstance<32, kNarrow, 1>, K>>(
        operands, Fp8NoOutput{}, epilogue, stream, Rows{});
}

template <class Hc>
void launch_fp8_hc_stream_block(const Tensor& state, const Tensor* block, const Tensor* previous,
                                const Tensor& gain, const Weight& down, const Weight& up,
                                const Weight& injection, Tensor& normalized, Tensor& block_input,
                                Tensor* next_injection, MemoryArena& workspace,
                                cudaStream_t stream) {
    static_assert(hc_stream_geometry<Hc>,
                  "the two-launch HyperConnection block is instantiated for the 2048/256 "
                  "geometry only");
    using Partials  = HcStreamPartials<Hc>;
    constexpr int H = Hc::kHidden, K = Hc::kHyper;
    const bool combine = block != nullptr;
    const bool inject  = next_injection != nullptr;
    if (state.dtype != DType::BF16 || !state.is_contiguous() || state.ne[0] != K ||
        state.ne[1] != 1 || state.ne[2] != 1 || state.ne[3] != 1 || state.data == nullptr ||
        gain.dtype != DType::BF16 || !gain.is_contiguous() || gain.ne[0] != K ||
        normalized.dtype != DType::BF16 || !normalized.is_contiguous() || normalized.numel() != K ||
        block_input.dtype != DType::BF16 || !block_input.is_contiguous() ||
        block_input.numel() != H ||
        (combine && (previous == nullptr || previous->dtype != DType::BF16 ||
                     !previous->is_contiguous() || previous->numel() != Hc::kStreams)) ||
        (block != nullptr &&
         (block->dtype != DType::BF16 || !block->is_contiguous() || block->numel() != H)) ||
        (inject && (next_injection->dtype != DType::BF16 || !next_injection->is_contiguous() ||
                    next_injection->numel() != Hc::kStreams))) {
        throw std::invalid_argument("FP8 HyperConnection stream block: invalid operands");
    }
    validate_fp8_weight(down, "FP8 HyperConnection stream down");
    validate_fp8_weight(up, "FP8 HyperConnection stream up");
    if (inject && (injection.qtype != QType::BF16 || injection.layout != QuantLayout::Contiguous ||
                   injection.n != Hc::kStreams || injection.k != K || injection.qdata == nullptr)) {
        throw std::invalid_argument("FP8 HyperConnection stream block: invalid injection");
    }
    constexpr int Blocks = 170;
    auto* partials       = static_cast<float*>(
        workspace.alloc_bytes(std::size_t(Partials::kFloats) * sizeof(float)).data);
    auto* staged =
        combine ? static_cast<HcBf*>(workspace.alloc_bytes(std::size_t(K) * sizeof(HcBf)).data)
                : nullptr;
    const auto* state_ptr = static_cast<const HcBf*>(state.data);
    const auto* block_ptr = combine ? static_cast<const HcBf*>(block->data) : nullptr;
    const auto* previous_ptr =
        previous != nullptr ? static_cast<const HcBf*>(previous->data) : nullptr;
    const auto* gain_ptr      = static_cast<const HcBf*>(gain.data);
    auto* normalized_ptr      = static_cast<HcBf*>(normalized.data);
    auto* block_input_ptr     = static_cast<HcBf*>(block_input.data);
    auto* next_ptr            = inject ? static_cast<HcBf*>(next_injection->data) : nullptr;
    const auto* down_codes    = static_cast<const std::uint8_t*>(down.qdata);
    const auto* down_scales   = static_cast<const HcBf*>(down.scales);
    const auto* up_codes      = static_cast<const std::uint8_t*>(up.qdata);
    const auto* up_scales     = static_cast<const HcBf*>(up.scales);
    const auto* injection_ptr = inject ? static_cast<const HcBf*>(injection.qdata) : nullptr;
    const auto submit         = [&]<bool Combine, bool Inject>() {
        hc_combine_stream_down_kernel<Hc, Blocks, Combine, Inject><<<Blocks, 256, 0, stream>>>(
            state_ptr, block_ptr, previous_ptr, gain_ptr, normalized_ptr, staged, down_codes,
            injection_ptr, partials);
        CUDA_CHECK(cudaGetLastError());
        // Stage D: the up's acquire is the bare cudaGridDependencySynchronize (the kernel's
        // default); the dedicated stress of this edge (plan/evidence/cycle2d_hc_up_race.cu)
        // measured 0 mismatches without the Stage B fence over 1800 runs x 2 producer shapes and
        // the hoisted-acquire control, for -0.31 us per call.
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(256), dim3(256), 0, stream}, hc_up_stream_mma_kernel<Hc, Combine>, partials,
            down_scales, up_codes, up_scales, normalized_ptr, block_input_ptr, next_ptr, staged,
            const_cast<HcBf*>(state_ptr)));
        CUDA_CHECK(cudaGetLastError());
    };
    if (combine) {
        if (inject) return submit.template operator()<true, true>();
        return submit.template operator()<true, false>();
    }
    if (inject) return submit.template operator()<false, true>();
    submit.template operator()<false, false>();
}

// The instantiated HyperConnection geometries. A new model shape adds its Geometry here,
// the matching launch instantiation in the launcher and the workspace sizing at its call site.
template void launch_fp8_hc_stream_block<hyperconnection::Hc2048>(
    const Tensor&, const Tensor*, const Tensor*, const Tensor&, const Weight&, const Weight&,
    const Weight&, Tensor&, Tensor&, Tensor*, MemoryArena&, cudaStream_t);
template void launch_fp8_hc_down_silu<hyperconnection::Hc2560>(const Tensor&, const Weight&,
                                                               Tensor&, cudaStream_t);
template void launch_fp8_hc_down_silu<hyperconnection::Hc2048>(const Tensor&, const Weight&,
                                                               Tensor&, cudaStream_t);
template void launch_fp8_hc_up_mix<hyperconnection::Hc2560>(const Tensor&, const Weight&,
                                                            const Tensor&, const Tensor*, Tensor&,
                                                            Tensor*, cudaStream_t);
template void launch_fp8_hc_up_mix<hyperconnection::Hc2048>(const Tensor&, const Weight&,
                                                            const Tensor&, const Tensor*, Tensor&,
                                                            Tensor*, cudaStream_t);

template <int PackedRows, int Hidden, int QuerySize, bool Pdl>
void launch_fp8_query_gate_decode(const Tensor& x, const Weight& weight, Tensor& query,
                                  Tensor& gate, cudaStream_t stream) {
    using QueryGateGeometry = Fp8Geometry<PackedRows, Hidden>;
    validate_input<QueryGateGeometry>(x, weight, "FP8 query/gate decode");
    if (x.ne[1] != 1 || query.dtype != DType::BF16 || gate.dtype != DType::BF16 ||
        !query.is_contiguous() || !gate.is_contiguous() || query.numel() != QuerySize ||
        gate.numel() != QuerySize) {
        throw std::invalid_argument("FP8 query/gate decode: invalid outputs");
    }
    launch_fp8_a16_gemv<Fp8ScheduleInstance<QueryGateGemv, QueryGateGeometry::kInputRows>,
                        Fp8QueryGateOutput, LinearIdentityEpilogue, Fp8IdentityRows, Pdl>(
        fp8_a16_operands(x, weight),
        Fp8QueryGateOutput{static_cast<__nv_bfloat16*>(query.data),
                           static_cast<__nv_bfloat16*>(gate.data)},
        LinearIdentityEpilogue{}, stream);
}

// The instantiated QSA query/gate geometries: the 125B lane and the Qwen4-35B-A3B lane. The
// 35B lane also carries the programmatic-dependent form the QSA decode projection set uses.
template void launch_fp8_query_gate_decode<12288, 2560, 6144, false>(const Tensor&, const Weight&,
                                                                     Tensor&, Tensor&,
                                                                     cudaStream_t);
template void launch_fp8_query_gate_decode<8192, 2048, 4096, false>(const Tensor&, const Weight&,
                                                                    Tensor&, Tensor&, cudaStream_t);
template void launch_fp8_query_gate_decode<8192, 2048, 4096, true>(const Tensor&, const Weight&,
                                                                   Tensor&, Tensor&, cudaStream_t);

// The Qwen4-35B-A3B QSA decode projection set. The four narrow projections (key, value,
// index-query, index-key) are mutually independent and run the same sliced-K MMA schedule, so
// they are fused into ONE launch over their concatenated parent rows: the segmented row policy
// supplies each segment's own weight planes, and every row is computed exactly as its separate
// launch computed it (bitwise). One grid removes the dependent-launch dispatch chain between the
// four slots. The packed query/gate is then a programmatic dependent of that launch (it starts on
// the fused grid's entry trigger); every output is bitwise the serial launch's.
void launch_fp8_qsa_decode_projections(const Tensor& x, const Weight& key_weight,
                                       const Weight& value_weight, const Weight& index_query_weight,
                                       const Weight& index_key_weight,
                                       const Weight& query_gate_weight, Tensor& key, Tensor& value,
                                       Tensor& index_query, Tensor& index_key, Tensor& query,
                                       Tensor& gate, cudaStream_t stream) {
    constexpr int kKeyRows   = 512;
    constexpr int kIndexRows = 128;
    using Segmented          = LinearBf16SegmentedOutput<kKeyRows, kKeyRows, kKeyRows, kIndexRows>;
    using NarrowRows         = Fp8SegmentedRows<kKeyRows, kKeyRows, kKeyRows, kIndexRows>;
    const NarrowRows rows{{static_cast<const std::uint8_t*>(key_weight.qdata),
                           static_cast<const std::uint8_t*>(value_weight.qdata),
                           static_cast<const std::uint8_t*>(index_query_weight.qdata),
                           static_cast<const std::uint8_t*>(index_key_weight.qdata)},
                          {static_cast<const __nv_bfloat16*>(key_weight.scales),
                           static_cast<const __nv_bfloat16*>(value_weight.scales),
                           static_cast<const __nv_bfloat16*>(index_query_weight.scales),
                           static_cast<const __nv_bfloat16*>(index_key_weight.scales)},
                          2048};
    const Fp8A16Operands operands{static_cast<const __nv_bfloat16*>(x.data),
                                  rows.codes[0],
                                  rows.scales[0],
                                  3 * kKeyRows + kIndexRows,
                                  2048,
                                  x.ne[1]};
    launch_fp8_a16_sliced_k_mma<Fp8ScheduleInstance<Fp8SlicedInstance<8, 8, 2>, 2048>, Segmented,
                                LinearIdentityEpilogue, NarrowRows>(
        operands,
        Segmented{static_cast<__nv_bfloat16*>(key.data), static_cast<__nv_bfloat16*>(value.data),
                  static_cast<__nv_bfloat16*>(index_query.data),
                  static_cast<__nv_bfloat16*>(index_key.data)},
        LinearIdentityEpilogue{}, stream, rows);
    launch_fp8_query_gate_decode<8192, 2048, 4096, true>(x, query_gate_weight, query, gate, stream);
}


} // namespace ninfer::ops::detail::flash_next
