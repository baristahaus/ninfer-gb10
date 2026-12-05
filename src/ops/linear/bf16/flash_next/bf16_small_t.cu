#include "ops/linear/bf16/flash_next/bf16_launch.h"

#include "core/device.h"
#include "ops/linear/bf16/flash_next/bf16_config.h"
#include "ops/linear/bf16/flash_next/bf16_small_t.cuh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::ops::detail::flash_next {
namespace {

template <class Geometry, int ActiveTokens>
void launch_exact(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Schedule = typename Bf16LinearSmallTProductionSchedule<Geometry, ActiveTokens>::Type;
    static_assert((Geometry::kOutputRows % Schedule::kRowsPerCta) == 0);

    const Bf16SmallTContiguousOutput output{static_cast<__nv_bfloat16*>(out.data),
                                            Geometry::kOutputRows};
    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    bf16_small_t_inner_kernel<Geometry, ActiveTokens, Schedule>
        <<<kBlocks, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.qdata), output);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, std::size_t... Offsets>
constexpr auto make_launchers(std::index_sequence<Offsets...>) {
    return std::array<Bf16Launch, sizeof...(Offsets)>{
        &launch_exact<Geometry, kBf16SmallTMinTokens + static_cast<int>(Offsets)>...};
}

constexpr int kFlashNextSmallTMax = 16;

template <class Geometry>
constexpr auto make_flash_launchers() {
    return make_launchers<Geometry>(
        std::make_index_sequence<kFlashNextSmallTMax - kBf16SmallTMinTokens + 1>{});
}

#define NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(NAME, N, K)                                            \
    using NAME##Geometry              = Bf16GemvGeometry<(N), (K)>;                                \
    constexpr auto k##NAME##Launchers = make_flash_launchers<NAME##Geometry>();
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(HcDown, 320, 10240)
// The Qwen4-35B-A3B HyperConnection pair: [rank, hidden*kStreams] and its transpose.
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(HcDown2048, 256, 8192)
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(HcUp2048, 8192, 256)
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(HcUp, 10240, 320)
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(PleProjection, 10240, 2048)
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(QsaQueryGate, 12288, 2560)
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(NarrowProjection, 512, 2560)
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(IndexKey, 128, 2560)
// The Qwen4-35B-A3B QSA narrow projections on the same schedules (the packed query/gate
// shape 8192x2048 is the Gdn35BQkv instantiation above). These two shapes satisfy the same
// divisibility as their 2560-column siblings.
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(NarrowProjection2048, 512, 2048)
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(IndexKey2048, 128, 2048)
// DFlash2 draft: the selector's rank projection and the layer context key/value projections.
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(SelectorRank, 256, 2560)
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(ContextKV, 1024, 2560)
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(DraftFeature, 2560, 12800)
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(AttentionOutput, 2560, 6144)
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(SharedGateUp, 640, 2560)
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(GdnQkv, 10240, 2560)
// The Qwen4-35B-A3B GDN block: 8192-channel input convolution projection, 4096-row output gate,
// and the 2048-row block output projection.
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(Gdn35BQkv, 8192, 2048)
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(Gdn35BOutputGate, 4096, 2048)
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(Gdn35BOutput, 2048, 4096)
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(MtpQuery, 6144, 2560)
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(SharedDown, 2560, 640)
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(HiddenProjection, 2560, 2560)
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(LmHead, 248320, 2560)
// The 2048-hidden vocabulary projection: the 35B-class package's LM head.
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(LmHeadK2048, 248320, 2048)
NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS(ProposalTail, 117248, 2560)
#undef NINFER_FLASH_NEXT_SMALL_T_LAUNCHERS

template <class Geometry>
struct HcDownSiluOutput {
    __nv_bfloat16* data;

    __device__ __forceinline__ void store(std::int32_t row, std::int32_t token, float value) const {
        // Preserve the explicit BF16 projection boundary owned by HyperConnection before
        // applying its scaled SiLU activation.
        const float represented = __bfloat162float(__float2bfloat16_rn(value)) * 0.25F;
        data[static_cast<std::int64_t>(token) * Geometry::kOutputRows + row] =
            __float2bfloat16_rn(represented / (1.0F + expf(-represented)));
    }
};

template <class Geometry, int ActiveTokens>
void launch_hc_down_silu_exact(const Tensor& x, const Weight& weight, Tensor& out,
                               cudaStream_t stream) {
    using Schedule = typename Bf16LinearSmallTProductionSchedule<Geometry, ActiveTokens>::Type;
    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    bf16_small_t_inner_kernel<Geometry, ActiveTokens, Schedule>
        <<<kBlocks, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.qdata),
            HcDownSiluOutput<Geometry>{static_cast<__nv_bfloat16*>(out.data)});
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, std::size_t... Offsets>
constexpr auto make_hc_down_silu_launchers(std::index_sequence<Offsets...>) {
    return std::array<Bf16Launch, sizeof...(Offsets)>{
        &launch_hc_down_silu_exact<Geometry, kBf16SmallTMinTokens + static_cast<int>(Offsets)>...};
}

// The fused down+SiLU family follows the state geometry, so each instantiated HyperConnection
// down projection has its own T=1..16 table.
constexpr auto kHcDownSiluLaunchers = make_hc_down_silu_launchers<HcDownGeometry>(
    std::make_index_sequence<kFlashNextSmallTMax - kBf16SmallTMinTokens + 1>{});
constexpr auto kHcDown2048SiluLaunchers = make_hc_down_silu_launchers<HcDown2048Geometry>(
    std::make_index_sequence<kFlashNextSmallTMax - kBf16SmallTMinTokens + 1>{});

template <class Geometry, int ActiveTokens>
void launch_narrow_triple_exact(const Tensor& x, const Weight* const (&weights)[3],
                                Tensor* const (&outs)[3], cudaStream_t stream) {
    using Schedule = typename Bf16LinearSmallTProductionSchedule<Geometry, ActiveTokens>::Type;
    Bf16SmallTProjections<3> projections{};
    for (int i = 0; i < 3; ++i) {
        projections.weight[i] = static_cast<const __nv_bfloat16*>(weights[i]->qdata);
        projections.out[i]    = static_cast<__nv_bfloat16*>(outs[i]->data);
    }
    const dim3 grid(Geometry::kOutputRows / Schedule::kRowsPerCta, 3);
    bf16_small_t_group_kernel<Geometry, ActiveTokens, Schedule, 3>
        <<<grid, Schedule::kThreads, 0, stream>>>(static_cast<const __nv_bfloat16*>(x.data),
                                                  projections);
    CUDA_CHECK(cudaGetLastError());
}

using NarrowTripleLaunch = void (*)(const Tensor&, const Weight* const (&)[3], Tensor* const (&)[3],
                                    cudaStream_t);

template <class Geometry, std::size_t... Offsets>
constexpr auto make_narrow_triple_launchers(std::index_sequence<Offsets...>) {
    return std::array<NarrowTripleLaunch, sizeof...(Offsets)>{
        &launch_narrow_triple_exact<Geometry, kBf16SmallTMinTokens + static_cast<int>(Offsets)>...};
}

constexpr auto kNarrowTripleLaunchers = make_narrow_triple_launchers<NarrowProjectionGeometry>(
    std::make_index_sequence<kFlashNextSmallTMax - kBf16SmallTMinTokens + 1>{});
constexpr auto kNarrowTriple2048Launchers =
    make_narrow_triple_launchers<NarrowProjection2048Geometry>(
        std::make_index_sequence<kFlashNextSmallTMax - kBf16SmallTMinTokens + 1>{});

} // namespace

bool launch_bf16_narrow_triple_small_t(const Tensor& x, const Weight& first, const Weight& second,
                                       const Weight& third, Tensor& first_out, Tensor& second_out,
                                       Tensor& third_out, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens < kBf16SmallTMinTokens || tokens > kFlashNextSmallTMax) return false;
    const Weight* const weights[3]{&first, &second, &third};
    Tensor* const outs[3]{&first_out, &second_out, &third_out};
    // One narrow-triple geometry per registered QSA narrow width: the 125B 512x2560 and the
    // 35B 512x2048 key/value/index-query triple.
    const bool is_2560 = first.qtype == QType::BF16 &&
                         first.n == NarrowProjectionGeometry::kOutputRows &&
                         first.k == NarrowProjectionGeometry::kInputRows;
    const bool is_2048 = first.qtype == QType::BF16 &&
                         first.n == NarrowProjection2048Geometry::kOutputRows &&
                         first.k == NarrowProjection2048Geometry::kInputRows;
    if (!is_2560 && !is_2048) return false;
    const std::int32_t rows =
        is_2560 ? NarrowProjectionGeometry::kOutputRows : NarrowProjection2048Geometry::kOutputRows;
    const std::int32_t cols =
        is_2560 ? NarrowProjectionGeometry::kInputRows : NarrowProjection2048Geometry::kInputRows;
    for (int i = 0; i < 3; ++i) {
        const Weight& w = *weights[i];
        if (w.qtype != QType::BF16 || w.layout != QuantLayout::Contiguous || w.n != rows ||
            w.k != cols || outs[i]->ne[1] != tokens) {
            return false;
        }
    }
    const auto& table = is_2560 ? kNarrowTripleLaunchers : kNarrowTriple2048Launchers;
    table[static_cast<std::size_t>(tokens - kBf16SmallTMinTokens)](x, weights, outs, stream);
    return true;
}

void launch_bf16_small_t(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const std::size_t index = static_cast<std::size_t>(x.ne[1] - kBf16SmallTMinTokens);


#define NINFER_FLASH_NEXT_SMALL_T_DISPATCH(NAME)                                                   \
    if (weight.n == NAME##Geometry::kOutputRows && weight.k == NAME##Geometry::kInputRows) {       \
        k##NAME##Launchers[index](x, weight, out, stream);                                         \
        return;                                                                                    \
    }
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(HcDown)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(HcDown2048)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(HcUp2048)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(HcUp)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(PleProjection)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(QsaQueryGate)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(NarrowProjection)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(NarrowProjection2048)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(IndexKey)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(IndexKey2048)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(SelectorRank)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(ContextKV)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(DraftFeature)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(AttentionOutput)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(SharedGateUp)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(GdnQkv)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(Gdn35BQkv)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(Gdn35BOutputGate)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(Gdn35BOutput)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(MtpQuery)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(SharedDown)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(HiddenProjection)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(LmHead)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(LmHeadK2048)
    NINFER_FLASH_NEXT_SMALL_T_DISPATCH(ProposalTail)
#undef NINFER_FLASH_NEXT_SMALL_T_DISPATCH
    throw std::invalid_argument(
        "bf16 linear small-T: unsupported exact problem (n=" + std::to_string(weight.n) +
        ", k=" + std::to_string(weight.k) + ", t=" + std::to_string(x.ne[1]) + ")");
}

void launch_bf16_hc_down_silu_small_t(const Tensor& x, const Weight& weight, Tensor& out,
                                      cudaStream_t stream) {
    if (x.ne[1] < kBf16SmallTMinTokens || x.ne[1] > kFlashNextSmallTMax) {
        throw std::invalid_argument("BF16 HyperConnection down-SiLU: unsupported exact problem");
    }
    const std::size_t index = static_cast<std::size_t>(x.ne[1] - kBf16SmallTMinTokens);
    if (weight.n == HcDownGeometry::kOutputRows && weight.k == HcDownGeometry::kInputRows) {
        return kHcDownSiluLaunchers[index](x, weight, out, stream);
    }
    if (weight.n == HcDown2048Geometry::kOutputRows && weight.k == HcDown2048Geometry::kInputRows) {
        return kHcDown2048SiluLaunchers[index](x, weight, out, stream);
    }
    throw std::invalid_argument(
        "BF16 HyperConnection down-SiLU: unsupported exact problem (n=" + std::to_string(weight.n) +
        ", k=" + std::to_string(weight.k) + "); this route has (320, 10240) and (256, 8192)");
}

} // namespace ninfer::ops::detail::flash_next
