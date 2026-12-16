#pragma once

#include "ops/moe/kernels/cuda/block_scaled/h2048_i512_e256_k8/launch.h"

namespace ninfer::ops::detail::moe_cuda::block_scaled::h2048_i512_e256_k8 {

// Sizes every buffer with this shape's constants. The shared term is the Q8
// row-split FFN the 35B loader builds, so its intermediate width is a parameter.
template <class Arena>
Storage allocate(Arena& arena, const Plan& plan, int tokens, bool routed, int shared_intermediate,
                 bool needs_inverse) {
    Storage out;
    if (routed && plan.vector) {
        out.vector_activation =
            static_cast<float*>(arena.alloc(DType::FP32, {kIntermediate, kTopK * tokens}).data);
        if (shared_intermediate) {
            out.routed_sum = static_cast<float*>(arena.alloc(DType::FP32, {kHidden, tokens}).data);
        }
    } else if (routed) {
        const int assignments = tokens * kTopK;
        const auto bytes      = [&](std::size_t size) {
            return static_cast<std::uint8_t*>(arena.alloc_bytes(size).data);
        };
        const auto integers = [&](int count) {
            return static_cast<int*>(arena.alloc(DType::I32, {count}).data);
        };
        out.input_codes    = bytes(std::size_t(tokens) * kHidden / 2);
        out.input_scales   = bytes(std::size_t(tokens) * (kHidden / 16));
        out.product_codes  = bytes(std::size_t(assignments) * kIntermediate / 2);
        out.product_scales = bytes(std::size_t(assignments) * (kIntermediate / 16));
        if (plan.atomic_output) {
            out.routed_sum = static_cast<float*>(arena.alloc(DType::FP32, {kHidden, tokens}).data);
        } else if (plan.bf16_pairs) {
            // Per-pair rows in BF16: the down product's values are already the
            // reference BF16 slot rows, and the combine reads them in assignment
            // order. Halving the row width halves the prefill pair traffic.
            out.contributions_bf16 =
                static_cast<void*>(arena.alloc(DType::BF16, {kHidden, assignments}).data);
        } else {
            out.contributions =
                static_cast<float*>(arena.alloc(DType::FP32, {kHidden, assignments}).data);
        }
        auto& g = out.groups;
        if (!plan.single_block_grouping) { g.counts = integers(kExperts); }
        g.offsets = integers(kExperts + 1);
        if (!plan.single_block_grouping) { g.cursors = integers(kExperts); }
        const int max_jobs = assignments / plan.job_columns() + kExperts;
        g.job_experts      = integers(max_jobs);
        g.job_columns      = integers(max_jobs);
        g.jobs             = integers(1);
        if (plan.dense.gate_columns) g.load_range = integers(2);
        g.assignments = integers(assignments);
        // The combine reads the pair rows by assignment; `inverse` is only the
        // membership flag a masked subset needs, so the All prefill path does
        // not allocate or test it.
        if (!plan.atomic_output && needs_inverse) { g.inverse = integers(assignments); }
    }
    if (shared_intermediate) {
        const bool vector     = plan.shared_algorithm == SharedAlgorithm::Vector;
        const auto type       = vector ? DType::FP32 : DType::BF16;
        const int planes      = vector || !plan.shared_split_activation ? 1 : 2;
        out.shared_activation = arena.alloc(type, {shared_intermediate, tokens, planes}).data;
    }
    return out;
}

} // namespace ninfer::ops::detail::moe_cuda::block_scaled::h2048_i512_e256_k8
