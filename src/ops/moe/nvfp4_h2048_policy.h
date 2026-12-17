inline constexpr int kGroupedRouterFirst = 47;

inline void select_block_scaled(kernel::block_scaled::h2048_i512_e256_k8::Plan& plan, int tokens) {
    const int columns = tokens <= 16 ? 8 : tokens <= 128 ? 32 : 64;
    plan = {.format       = QType::NVFP4,
            .gate_columns = tokens >= 3584 ? 128 : columns,
            .down_columns = columns,
            // The decode and the multi-token verify must produce the same per-token MoE
            // numerics: the vector path is the W4A16 class the one-token decode uses, and it
            // processes assignments/tokens independently, so extending it over the decode and
            // verify widths (<= 16) keeps every token bitwise the width-1 result. Larger
            // token counts (prefill, batched serving) keep the grouped A4 path.
            .vector       = tokens <= 16,
            // The down product writes one row per (assignment, output) and the combine folds
            // the top-k coefficients in assignment order. Per-output atomicAdd was 8-way
            // contended on the same line and its arrival order was schedule-dependent; this
            // path is a streaming write and is bit-stable.
            .atomic_output         = false,
            .bf16_pairs            = tokens > 128,
            .single_block_grouping = tokens <= 64,
            .shared_algorithm      = tokens <= 16 ? kernel::block_scaled::SharedAlgorithm::Vector
                                                  : kernel::block_scaled::SharedAlgorithm::Mma,
            .queued_ctas_per_sm    = 6};
}
