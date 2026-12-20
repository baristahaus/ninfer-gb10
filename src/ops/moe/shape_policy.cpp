#include "ops/moe/shape_policy.h"

#include "core/platform.h"
#include "ops/moe/nvfp4_h2048_policy.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::detail::moe_shape {
namespace {

using kernel::ExpertImplementation;
using kernel::block_scaled::Nvfp4CachePolicy;
using kernel::block_scaled::Nvfp4Pipeline;
using kernel::block_scaled::SharedAlgorithm;
using kernel::routing::RouterAlgorithm;

// Router TokenTile->MMA boundaries. The standalone route op keeps 33 tokens for
// h2048 while the NVFP4 h2048 shape policy keeps 47; both are measured values
// and changing either changes routing scores/tie order in the 33..46 band.
template <Family F>
void select_integer_router(kernel::routing::RouterPlan& router, int tokens, bool grouped,
                           ExpertSubsetKind subset) {
    if constexpr (F == Family::Complete) {
        router = {.algorithm         = tokens == 1            ? RouterAlgorithm::Vector
                                        : grouped             ? RouterAlgorithm::Mma
                                                              : RouterAlgorithm::TokenTile,
                  .programmatic      = !grouped,
                  .count_assignments = grouped && subset == ExpertSubsetKind::All};
    }
}

// q4_q5 and q4_q6 differ only in the middle output-row width and the complete
// family's adaptive ceiling; the routed-only family keeps the 128-token ceiling.
template <Family F>
Plan select_q4(int tokens, int shared_intermediate, ExpertSubsetKind subset, int row_split,
               int complete_adaptive) {
    constexpr bool complete = F == Family::Complete;
    constexpr int kGroupedFirst = 47;
    const bool shared = complete || shared_intermediate != 0;
    Plan plan;
    plan.integer.grouped = tokens >= kGroupedFirst;
    select_integer_router<F>(plan.router, tokens, plan.integer.grouped, subset);
    plan.integer.token = {.paths_per_block    = tokens == 1 ? (shared ? 9 : 8)
                                                            : (shared ? 3 : 4),
                          .output_rows        = tokens <= 2     ? 1
                                                : tokens <= row_split ? 2
                                                                      : 4,
                          .single_token       = tokens == 1,
                          .programmatic_input = complete};
    plan.integer.group = {.columns            = tokens >= 768 ? 64 : 32,
                          .adaptive           = false,
                          .spread_numerator   = 7,
                          .spread_denominator = 4,
                          .queued_ctas_per_sm = 32,
                          .shared_columns     = 64,
                          .direct_numerator   = 7,
                          .direct_denominator = 16};
    plan.integer.group.adaptive =
        plan.integer.grouped && tokens <= (complete ? complete_adaptive : 128);
    if (plan.integer.group.adaptive) {
        plan.integer.token = {.paths_per_block    = shared ? 3 : 4,
                              .output_rows        = 4,
                              .single_token       = false,
                              .programmatic_input = false};
    }
    plan.integer.shared = {.token   = {.paths_per_block    = 1,
                                       .output_rows        = tokens == 1 ? 1 : 4,
                                       .single_token       = tokens == 1,
                                       .programmatic_input = false},
                           .columns = tokens >= 16 ? 64 : 0};
    return plan;
}

template <Family F>
Plan select_q4_q5(const SwiGLUProfile&, int tokens, int shared_intermediate,
                  ExpertSubsetKind subset) {
    return select_q4<F>(tokens, shared_intermediate, subset, 17, 51);
}

template <Family F>
Plan select_q4_q6(const SwiGLUProfile&, int tokens, int shared_intermediate,
                  ExpertSubsetKind subset) {
    return select_q4<F>(tokens, shared_intermediate, subset, 11, 52);
}

template <Family F>
Plan select_q8_q8(const SwiGLUProfile&, int tokens, int shared_intermediate,
                  ExpertSubsetKind subset) {
    constexpr bool complete = F == Family::Complete;
    constexpr int kGroupedFirst = 20;
    constexpr int kWideFirst    = 384;
    const bool shared = complete || shared_intermediate != 0;
    Plan plan;
    plan.integer.grouped = tokens >= kGroupedFirst;
    select_integer_router<F>(plan.router, tokens, plan.integer.grouped, subset);
    plan.integer.token = {.paths_per_block    = tokens == 1 ? (shared ? 9 : 8)
                                                           : tokens <= 5 ? 1
                                                                         : (shared ? 9 : 8),
                          .output_rows        = tokens <= 8 ? 1 : 4,
                          .single_token       = tokens == 1,
                          .programmatic_input = complete};
    plan.integer.group = {.columns            = tokens >= kWideFirst ? 64 : 32,
                          .adaptive           = false,
                          .spread_numerator   = 7,
                          .spread_denominator = 4,
                          .queued_ctas_per_sm = 32,
                          .shared_columns     = 64,
                          .direct_numerator   = 7,
                          .direct_denominator = 16};
    plan.integer.shared = {.token   = {.paths_per_block    = 1,
                                       .output_rows        = tokens == 1 ? 1 : 4,
                                       .single_token       = tokens == 1,
                                       .programmatic_input = false},
                           .columns = tokens >= 16 ? 64 : 0};
    return plan;
}

template <Family F>
Plan select_nvfp4_h2048(const SwiGLUProfile&, int tokens, int, ExpertSubsetKind) {
    Plan plan;
    plan.implementation = ExpertImplementation::BlockScaledH2048;
    moe_nvfp4_h2048::select_block_scaled(plan.block_scaled_h2048, tokens);
    if constexpr (F == Family::Complete) {
        moe_nvfp4_h2048::select_router(plan.router, tokens);
    }
    return plan;
}

template <Family F>
Plan select_nvfp4_h2560(const SwiGLUProfile&, int tokens, int shared_intermediate,
                        ExpertSubsetKind) {
    constexpr bool complete = F == Family::Complete;
    Plan plan;
    plan.implementation = ExpertImplementation::BlockScaled;
    // Complete keeps network_topk unconditional on the h2560 shapes while the
    // standalone route op enables it from 129 tokens (topk_softmax_route/bf16/
    // dgx_spark/shapes/h2560_e512_k10.cpp). The difference is preserved.
#if NINFER_TARGET_SPARK
    plan.block_scaled = {.format                 = QType::NVFP4,
                         .gate_columns           = 8,
                         .down_columns           = 8,
                         .vector                 = tokens == 1,
                         .atomic_output          = tokens >= 128,
                         .single_block_grouping  = tokens <= 64,
                         .column_major_down      = tokens >= 1024,
                         .preserve_balanced_down = true,
                         .shared_algorithm =
                             tokens < 8 ? SharedAlgorithm::Vector : SharedAlgorithm::Mma,
                         .shared_split_activation = shared_intermediate != 320 || tokens < 128,
                         .network_topk            = complete,
                         .shared_columns =
                             complete ? (tokens >= 512 ? 64 : 32)
                                      : (shared_intermediate == 320 && tokens >= 512 ? 64 : 32),
                         .queued_ctas_per_sm = 6};
    auto& p             = plan.block_scaled;
    p.nvfp4.pipeline    = Nvfp4Pipeline::K256Deep;
    p.nvfp4.cache       = Nvfp4CachePolicy::BypassWeightL1;
    if (tokens > 16 && tokens <= 64) {
        p.gate_columns = 32;
        p.down_columns = 16;
    } else if (tokens > 64 && tokens < 512) {
        p.gate_columns       = 16;
        p.down_columns       = 32;
        p.nvfp4.cache        = Nvfp4CachePolicy::StreamingAll;
        p.queued_ctas_per_sm = 12;
    } else if (tokens >= 512 && tokens <= 1024) {
        p.gate_columns   = 128;
        p.down_columns   = 32;
        p.nvfp4.pipeline = Nvfp4Pipeline::K512;
        p.nvfp4.cache =
            tokens <= 768 ? Nvfp4CachePolicy::RetainInputs : Nvfp4CachePolicy::StreamingAll;
        p.nvfp4.down_row_window = tokens <= 768 ? 0 : 4;
        p.queued_ctas_per_sm    = tokens <= 768 ? 12 : 6;
    } else if (tokens > 1024 && tokens <= 2048) {
        p.gate_columns          = 128;
        p.down_columns          = 64;
        p.nvfp4.pipeline        = Nvfp4Pipeline::K128;
        p.nvfp4.cache           = Nvfp4CachePolicy::StreamingWeights;
        p.nvfp4.down_row_window = 4;
        p.queued_ctas_per_sm    = 4;
    } else if (tokens > 2048) {
        p.gate_columns = p.down_columns = 128;
        p.nvfp4.pipeline                = Nvfp4Pipeline::K128;
        p.nvfp4.cache                   = Nvfp4CachePolicy::StreamingAll;
        p.nvfp4.down_row_window         = 4;
        // Match the measured two-CTA residency of this tile.
        p.queued_ctas_per_sm = tokens <= 4096 ? 2 : 6;
    }
    if (tokens > 16) {
        p.dense.gate_columns       = tokens <= 64 ? 32 : tokens < 512 ? 64 : 128;
        p.dense.tuning.pipeline    = tokens <= 32 ? Nvfp4Pipeline::K256Deep : Nvfp4Pipeline::K128;
        p.dense.queued_ctas_per_sm = tokens > 128 && tokens <= 512 ? 12 : 6;
        p.small_expert_limit = tokens < 512 ? 16 : tokens <= 1024 ? 32 : tokens <= 2048 ? 64 : 128;
        if (tokens >= 512) {
            p.medium.gate_columns           = 128;
            p.medium.down_columns           = tokens <= 1024 ? 64 : tokens <= 2048 ? 128 : 32;
            p.medium.max_load               = tokens <= 1024 ? 128 : 512;
            p.medium.tuning.cache           = tokens <= 1024   ? Nvfp4CachePolicy::StreamingWeights
                                              : tokens <= 2048 ? Nvfp4CachePolicy::StreamingAll
                                                               : Nvfp4CachePolicy::BypassL1;
            p.medium.tuning.down_row_window = tokens <= 2048 ? 4 : 2;
        }
        p.dense.down_columns = p.dense.gate_columns;
        p.group_columns = tokens > 4096 ? 256 : std::max(p.job_columns(), p.dense.gate_columns);
    }
#else
    const int columns = tokens <= 16 ? 8 : tokens <= 128 ? 32 : 64;
    plan.block_scaled = {.format                = QType::NVFP4,
                         .gate_columns          = tokens >= 3584 ? 128 : columns,
                         .down_columns          = columns,
                         .vector                = tokens == 1,
                         .atomic_output         = tokens >= 128,
                         .single_block_grouping = tokens <= 64,
                         .shared_algorithm   = tokens < 8 ? SharedAlgorithm::Vector
                                                          : SharedAlgorithm::Mma,
                         .queued_ctas_per_sm = 6};
#endif
    return plan;
}

template <Family F>
Plan select_fp8_h2560(const SwiGLUProfile&, int tokens, int shared_intermediate,
                      ExpertSubsetKind) {
    constexpr bool complete = F == Family::Complete;
    Plan plan;
    plan.implementation = ExpertImplementation::BlockScaled;
    const int columns   = tokens <= 16 ? 8 : tokens <= 32 ? 16 : tokens <= 64 ? 32 : 64;
#if NINFER_TARGET_SPARK
    plan.block_scaled = {.format                 = QType::FP8_E4M3FN_BLOCK128X128_BF16,
                         .gate_columns           = tokens >= 257 ? 128 : columns,
                         .down_columns           = columns,
                         .vector                 = tokens <= 2,
                         .atomic_output          = tokens >= 128,
                         .single_block_grouping  = tokens <= 64,
                         .column_major_down      = tokens >= 3072,
                         .preserve_balanced_down = true,
                         .shared_algorithm =
                             tokens < 8 ? SharedAlgorithm::Vector : SharedAlgorithm::Mma,
                         .shared_split_activation = shared_intermediate != 320 || tokens < 128,
                         .network_topk            = complete,
                         .shared_columns =
                             complete ? (tokens >= 512 ? 64 : 32)
                                      : (shared_intermediate == 320 && tokens >= 512 ? 64 : 32),
                         .queued_ctas_per_sm = 6};
#else
    plan.block_scaled = {.format                = QType::FP8_E4M3FN_BLOCK128X128_BF16,
                         .gate_columns          = tokens >= 257 ? 128 : columns,
                         .down_columns          = columns,
                         .vector                = tokens <= 2,
                         .atomic_output         = tokens >= 128,
                         .single_block_grouping = tokens <= 64,
                         .shared_algorithm   = tokens < 8 ? SharedAlgorithm::Vector
                                                          : SharedAlgorithm::Mma,
                         .queued_ctas_per_sm = 6};
#endif
    return plan;
}

#if NINFER_TARGET_SPARK
template <Family F>
Plan select_nvfp4_h4096(const SwiGLUProfile& ffn, int t, int, ExpertSubsetKind) {
    Plan plan;
    plan.implementation = ExpertImplementation::ClampedBlockScaled;
    const int columns   = t <= 16 ? 8 : t <= 128 ? 32 : t < 512 ? 64 : 128;
    plan.clamped        = {.format                 = ffn.gate_up_type,
                           .gate_columns           = columns,
                           .down_columns           = columns,
                           .vector                 = t == 1,
                           .atomic_output          = t >= 128,
                           .single_block_grouping  = t <= 64,
                           .column_major_down      = t >= 1024,
                           .preserve_balanced_down = true,
                           .queued_ctas_per_sm     = 6,
                           .clamp_limit            = *ffn.clamp_limit};
    return plan;
}

template <Family F>
Plan select_fp8_h4096(const SwiGLUProfile& ffn, int t, int, ExpertSubsetKind) {
    Plan plan;
    plan.implementation = ExpertImplementation::ClampedBlockScaled;
    const int c         = t <= 16 ? 8 : t <= 32 ? 16 : t <= 64 ? 32 : 64;
    plan.clamped        = {.format                 = ffn.gate_up_type,
                           .gate_columns           = t >= 257 ? 128 : c,
                           .down_columns           = c,
                           .vector                 = t <= 2,
                           .atomic_output          = t >= 128,
                           .single_block_grouping  = t <= 64,
                           .column_major_down      = false,
                           .preserve_balanced_down = true,
                           .queued_ctas_per_sm     = 6,
                           .clamp_limit            = *ffn.clamp_limit};
    return plan;
}
#endif

constexpr int kQ4RoutedBoundaries[]{47, 768};
constexpr int kQ4CompleteBoundaries[]{2, 47, 768};
constexpr int kQ8RoutedBoundaries[]{20, 384};
constexpr int kQ8CompleteBoundaries[]{2, 20, 384};
constexpr int kNvfp4H2048Boundaries[]{2, 17, 65, 128, 129, 3584};
#if NINFER_TARGET_SPARK
constexpr int kNvfp4H2560Boundaries[]{2, 17, 33, 65, 128, 129, 512, 769, 1025, 2049, 4097};
constexpr int kNvfp4H2560MaskedSlice = 8192;
constexpr int kFp8H2560RoutedBoundaries[]{3, 17, 33, 65, 128, 257, 3072};
constexpr int kFp8H2560CompleteBoundaries[]{3, 17, 33, 65, 128, 257, 512, 3072};
#else
constexpr int kNvfp4H2560Boundaries[]{2, 17, 65, 128, 129, 3584};
constexpr int kNvfp4H2560MaskedSlice = 4096;
constexpr int kFp8H2560RoutedBoundaries[]{3, 17, 33, 65, 128, 257};
constexpr int kFp8H2560CompleteBoundaries[]{3, 17, 33, 65, 128, 257};
#endif
#if NINFER_TARGET_SPARK
constexpr int kH4096Boundaries[]{2, 3, 17, 33, 65, 128, 129, 257, 512, 1024};
#endif

const ShapePolicy& q4_q5_policy(Family family) {
    static const ShapePolicy routed{.select = select_q4_q5<Family::Routed>,
                                    .allocation_boundaries = kQ4RoutedBoundaries};
    static const ShapePolicy complete{.select = select_q4_q5<Family::Complete>,
                                      .allocation_boundaries = kQ4CompleteBoundaries};
    return family == Family::Complete ? complete : routed;
}

const ShapePolicy& q4_q6_policy(Family family) {
    static const ShapePolicy routed{.select = select_q4_q6<Family::Routed>,
                                    .allocation_boundaries = kQ4RoutedBoundaries};
    static const ShapePolicy complete{.select = select_q4_q6<Family::Complete>,
                                      .allocation_boundaries = kQ4CompleteBoundaries};
    return family == Family::Complete ? complete : routed;
}

const ShapePolicy& q8_q8_policy(Family family) {
    static const ShapePolicy routed{.select = select_q8_q8<Family::Routed>,
                                    .allocation_boundaries = kQ8RoutedBoundaries};
    static const ShapePolicy complete{.select = select_q8_q8<Family::Complete>,
                                      .allocation_boundaries = kQ8CompleteBoundaries};
    return family == Family::Complete ? complete : routed;
}

const ShapePolicy& nvfp4_h2048_policy(Family family) {
    static const ShapePolicy routed{.select                = select_nvfp4_h2048<Family::Routed>,
                                    .allocation_boundaries = kNvfp4H2048Boundaries,
                                    .all_slice_tokens      = 65536};
    static const ShapePolicy complete{.select = select_nvfp4_h2048<Family::Complete>,
                                      .allocation_boundaries = kNvfp4H2048Boundaries,
                                      .all_slice_tokens      = 65536};
    return family == Family::Complete ? complete : routed;
}

const ShapePolicy& nvfp4_h2560_policy(Family family) {
    static const ShapePolicy routed{.select                = select_nvfp4_h2560<Family::Routed>,
                                    .allocation_boundaries = kNvfp4H2560Boundaries,
                                    .masked_slice_tokens   = kNvfp4H2560MaskedSlice};
    static const ShapePolicy complete{.select = select_nvfp4_h2560<Family::Complete>,
                                      .allocation_boundaries = kNvfp4H2560Boundaries,
                                      .masked_slice_tokens   = kNvfp4H2560MaskedSlice};
    return family == Family::Complete ? complete : routed;
}

const ShapePolicy& fp8_h2560_policy(Family family) {
    static const ShapePolicy routed{.select                = select_fp8_h2560<Family::Routed>,
                                    .allocation_boundaries = kFp8H2560RoutedBoundaries};
    static const ShapePolicy complete{.select                = select_fp8_h2560<Family::Complete>,
                                      .allocation_boundaries = kFp8H2560CompleteBoundaries};
    return family == Family::Complete ? complete : routed;
}

#if NINFER_TARGET_SPARK
const ShapePolicy& nvfp4_h4096_policy(Family family) {
    static const ShapePolicy routed{.select                = select_nvfp4_h4096<Family::Routed>,
                                    .allocation_boundaries = kH4096Boundaries,
                                    .scaled_shared         = false,
                                    .accumulate            = false};
    static const ShapePolicy complete{.select = select_nvfp4_h4096<Family::Complete>,
                                      .allocation_boundaries = kH4096Boundaries,
                                      .scaled_shared         = false,
                                      .accumulate            = false};
    return family == Family::Complete ? complete : routed;
}

const ShapePolicy& fp8_h4096_policy(Family family) {
    static const ShapePolicy routed{.select                = select_fp8_h4096<Family::Routed>,
                                    .allocation_boundaries = kH4096Boundaries,
                                    .scaled_shared         = false,
                                    .accumulate            = false};
    static const ShapePolicy complete{.select = select_fp8_h4096<Family::Complete>,
                                      .allocation_boundaries = kH4096Boundaries,
                                      .scaled_shared         = false,
                                      .accumulate            = false};
    return family == Family::Complete ? complete : routed;
}
#endif

struct GeometryRow {
    QType format;
    int intermediate; // zero matches any intermediate
    const ShapePolicy& (*policy)(Family);
};

constexpr GeometryRow kGeometryTable[]{
    {QType::NVFP4, 512, nvfp4_h2048_policy},
    {QType::NVFP4, 0, nvfp4_h2560_policy},
    {QType::FP8_E4M3FN_BLOCK128X128_BF16, 0, fp8_h2560_policy},
    {QType::Q5_G64_FP16, 0, q4_q5_policy},
    {QType::Q6_G64_FP16, 0, q4_q6_policy},
    {QType::Q8_G32_FP16, 0, q8_q8_policy},
};

} // namespace

const ShapePolicy& shape_dispatch(const RoutedSwiGLUProfile& profile, Family family) {
    const auto& ffn = profile.ffn;
#if NINFER_TARGET_SPARK
    if (family == Family::Routed && ffn.hidden == 4096)
        return ffn.down_type == QType::NVFP4 ? nvfp4_h4096_policy(family)
                                             : fp8_h4096_policy(family);
#endif
    for (const auto& row : kGeometryTable) {
        if (row.format != ffn.down_type) { continue; }
        if (row.intermediate && row.intermediate != ffn.intermediate) { continue; }
        return row.policy(family);
    }
    throw std::invalid_argument("unsupported MoE expert format");
}

} // namespace ninfer::ops::detail::moe_shape
