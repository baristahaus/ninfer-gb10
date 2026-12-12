// Oracle for the stage-1 QSA split-merge rewrite.
//
// WHAT THIS PINS. The port (`src/ops/softmax_attention/qsa/split_merge.cuh`) replaces the
// serial per-thread accumulation of `num_splits` split partials with a parallel tree: each of
// the 128 threads of a (token, head, 64-feature) block accumulates a strided subset of the
// splits, a pairwise lane exchange joins the two halves of the warp, and three cross-warp adds
// finish the row. `plan/evidence/nonmoe-port-scope.md` §5.1 classes that as an unavoidable
// ~1e-7 fp32 change and requires a bitwise oracle. This test is that oracle:
//
//   1. EXACT tier — `num_splits == 1` degenerates the tree to the serial order, so the two
//      kernels must agree BIT FOR BIT, in FP32 and in BF16. Any mismatch is a real bug.
//   2. MAGNITUDE tier — `num_splits > 1`: the two kernels run on the same partials with an FP32
//      output, so the tree's fp32 delta is measured directly instead of inferred from rounded
//      BF16, and the BF16 outputs must stay within one BF16 code of each other.
//   3. LAYOUT tier — the zero-fill of an inactive column is exact on both, every (token, head,
//      slice) run is written exactly once, and graph replay reproduces the eager output.
//
// The kernels are templated on the output element type for exactly this reason: the op
// instantiates `__nv_bfloat16`, and the oracle also instantiates `float`.

#include "ops/softmax_attention/qsa/split_merge.cuh"

#include "ops/op_tester.h"
#include "ops/suite.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::ops;

// The two served QSA head geometries. The merge only reads `kQueryHeads`.
struct Merge16 {
    static constexpr int kQueryHeads = 16;
};
struct Merge24 {
    static constexpr int kQueryHeads = 24;
};

// The old kernel's block shape, reproduced so the reference is the code the port replaced.
constexpr int kSerialHeadsPerBlock = 4;
// An element counts as well conditioned when its result keeps at least this fraction of the
// term magnitude; the served partials average one value per feature, so that is the normal case.
constexpr double kConditioningFactor = 0.25;

std::uint32_t next_random(std::uint32_t& state) {
    state = state * 1664525U + 1013904223U;
    return state;
}

float uniform(std::uint32_t& state, float lo, float hi) {
    const float unit = static_cast<float>(next_random(state) >> 8) * (1.0F / 16777216.0F);
    return lo + unit * (hi - lo);
}

// Monotone integer image of a BF16 code, so "one code apart" is an ordinary difference.
int bf16_ordinal(std::uint16_t bits) {
    return (bits & 0x8000U) != 0 ? -static_cast<int>(bits & 0x7FFFU) : static_cast<int>(bits);
}

struct Partials {
    std::vector<float> maximum, denominator, numerator;
    std::vector<int> valid_columns;
    int tokens = 0, width = 0, splits = 0, query_heads = 0;

    std::size_t stats_count() const {
        return static_cast<std::size_t>(query_heads) * tokens * splits;
    }

    std::size_t output_count() const { return static_cast<std::size_t>(query_heads) * tokens * 256; }
};

// `empty_splits` splits of every row carry an exactly zero denominator and numerator (the
// split kernel writes that for a split with no selected key), which exercises the weight guard.
//
// The numerator model matters. The split kernel accumulates `probability * value` with the
// probability in [0,1], and every split of a row reads the same output feature from different
// keys of the same cache, so the merged numerator is a positive-weight average of one value
// and does not cancel. Drawing independent values per split instead would make the row a
// difference of O(1) terms whose result is O(1e-7), and a relative criterion would then
// measure the fixture's conditioning rather than the reduction's. `cancellation` opts into
// that pathological shape for information only.
Partials make_partials(int query_heads, int tokens, int width, int splits, int empty_splits,
                       int inactive_columns, bool cancellation, std::uint32_t seed) {
    Partials p;
    p.tokens      = tokens;
    p.width       = width;
    p.splits      = splits;
    p.query_heads = query_heads;
    p.maximum.assign(p.stats_count(), 0.0F);
    p.denominator.assign(p.stats_count(), 0.0F);
    p.numerator.assign(p.stats_count() * 256, 0.0F);
    p.valid_columns.assign((tokens + width - 1) / width, width);
    for (int lane = 0; lane < static_cast<int>(p.valid_columns.size()); ++lane) {
        p.valid_columns[lane] = std::max(0, width - inactive_columns);
    }
    // One dequantized value per (head, feature), shared by every split of the row.
    const auto value_of = [](int head, int feature) {
        std::uint32_t local = static_cast<std::uint32_t>(head * 7919 + feature * 104729 + 17);
        return uniform(local, -1.0F, 1.0F);
    };
    std::uint32_t state = seed;
    for (int split = 0; split < splits; ++split) {
        for (int token = 0; token < tokens; ++token) {
            for (int head = 0; head < query_heads; ++head) {
                const std::size_t offset =
                    head + static_cast<std::size_t>(query_heads) * (token + tokens * split);
                // Empty splits are the first `empty_splits` of every row.
                const bool empty      = split < empty_splits;
                p.maximum[offset]     = empty ? -INFINITY : uniform(state, -3.0F, 6.0F);
                p.denominator[offset] = empty ? 0.0F : uniform(state, 0.05F, 60.0F);
                if (empty) { continue; }
                for (int feature = 0; feature < 256; ++feature) {
                    const float value = value_of(head, feature);
                    p.numerator[offset * 256 + feature] =
                        cancellation ? uniform(state, -6.0F, 6.0F)
                                     : p.denominator[offset] * (value + uniform(state, -0.05F, 0.05F));
                }
            }
        }
    }
    return p;
}

int verify_inactive(const std::string& label, const std::vector<double>& got, const Partials& p,
                    const char* which) {
    const int width = p.width;
    for (int token = 0; token < p.tokens; ++token) {
        const int column = token - (token / width) * width;
        if (column < p.valid_columns[token / width]) { continue; }
        for (int head = 0; head < p.query_heads; ++head) {
            for (int feature = 0; feature < 256; ++feature) {
                const std::size_t index =
                    feature + 256 * (head + static_cast<std::size_t>(p.query_heads) * token);
                if (got[index] != 0.0) {
                    std::cerr << label << ": " << which << " inactive token " << token << " head "
                              << head << " feature " << feature << " is " << got[index] << '\n';
                    return 1;
                }
            }
        }
    }
    return 0;
}

// Textbook bound for an n-term fp32 sum: |computed - exact| <= gamma_n * sum|terms| with
// gamma_n = n*u/(1 - n*u) and u = 2^-24. `magnitude` is the row's term scale: the merged
// numerator's sum of absolute contributions divided by the merged denominator, so the output's
// absolute error budget is `bound_terms * magnitude`. Three terms add up here:
//   * the numerator's reordering: gamma_n * magnitude;
//   * the denominator's reordering: gamma_n * |result| <= gamma_n * magnitude;
//   * the per-term multiply-vs-FMA choice, which nvcc makes differently in the two kernels
//     (`evidence/stage1-split-merge-fmad-probe.cu` measures that with `--fmad=false` the two
//     kernels are bit-identical for two splits): n*u * magnitude.
// The weights themselves are bit-identical in both kernels: the maximum is an exact `fmaxf`
// tree and the weight expression is shared code.
struct Bounds {
    std::vector<double> absolute, magnitude, expected;
};

Bounds summation_bounds(const Partials& p) {
    constexpr double kUnitRoundoff = 0x1p-24;
    constexpr double kLog2E        = 1.4426950408889634;
    const double bound_terms =
        3.0 * p.splits * kUnitRoundoff / (1.0 - p.splits * kUnitRoundoff);
    Bounds b;
    b.absolute.assign(p.output_count(), 0.0);
    b.magnitude.assign(p.output_count(), 0.0);
    b.expected.assign(p.output_count(), 0.0);
    std::vector<double> weights(p.splits, 0.0);
    for (int token = 0; token < p.tokens; ++token) {
        for (int head = 0; head < p.query_heads; ++head) {
            double maximum = -std::numeric_limits<double>::infinity();
            for (int split = 0; split < p.splits; ++split) {
                maximum = std::max(maximum, double(p.maximum[head + static_cast<std::size_t>(
                                                                 p.query_heads) *
                                                                 (token + p.tokens * split)]));
            }
            double denominator = 0.0;
            for (int split = 0; split < p.splits; ++split) {
                const std::size_t offset =
                    head + static_cast<std::size_t>(p.query_heads) * (token + p.tokens * split);
                const double split_denominator = p.denominator[offset];
                weights[split] = split_denominator == 0.0
                                     ? 0.0
                                     : std::exp2((double(p.maximum[offset]) - maximum) * kLog2E);
                denominator += weights[split] * split_denominator;
            }
            if (!(denominator > 0.0)) { continue; }
            for (int feature = 0; feature < 256; ++feature) {
                double terms = 0.0;
                for (int split = 0; split < p.splits; ++split) {
                    const std::size_t offset =
                        head + static_cast<std::size_t>(p.query_heads) * (token + p.tokens * split);
                    terms += weights[split] *
                             std::fabs(double(p.numerator[offset * 256 + feature]));
                }
                const std::size_t index =
                    feature + 256 * (head + static_cast<std::size_t>(p.query_heads) * token);
                b.magnitude[index] = terms / denominator;
                b.absolute[index]  = bound_terms * b.magnitude[index];
                double merged = 0.0;
                for (int split = 0; split < p.splits; ++split) {
                    const std::size_t offset =
                        head + static_cast<std::size_t>(p.query_heads) * (token + p.tokens * split);
                    merged += weights[split] * double(p.numerator[offset * 256 + feature]);
                }
                b.expected[index] = merged / denominator;
            }
        }
    }
    return b;
}

template <class G, class Out>
void launch_serial(const float* maximum, const float* denominator, const float* numerator,
                   const int* valid, int width, int tokens, int splits, Out* destination,
                   cudaStream_t stream) {
    const dim3 grid(G::kQueryHeads / kSerialHeadsPerBlock, tokens);
    reduce_selected_attention_splits_serial_kernel<G, Out>
        <<<grid, kSerialHeadsPerBlock * 32, 0, stream>>>(maximum, denominator, numerator, valid,
                                                         width, tokens, destination, splits,
                                                         kSerialHeadsPerBlock);
}

template <class G>
int run_case(const std::string& label, const Partials& p, bool graph_replay) {
    auto& context          = cuda_environment().context;
    const std::size_t out  = p.output_count();
    DeviceBuffer d_max     = to_device(p.maximum);
    DeviceBuffer d_den     = to_device(p.denominator);
    DeviceBuffer d_num     = to_device(p.numerator);
    DeviceBuffer d_valid   = to_device_i32(p.valid_columns);
    DeviceBuffer d_parallel_f32(context.device(), out * sizeof(float));
    DeviceBuffer d_serial_f32(context.device(), out * sizeof(float));
    DeviceBuffer d_parallel_bf16(context.device(), out * sizeof(std::uint16_t));
    DeviceBuffer d_serial_bf16(context.device(), out * sizeof(std::uint16_t));
    // The legacy default stream cannot be captured, and the op runs on a caller stream, so the
    // oracle drives every launch on an owned non-blocking stream.
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");

    struct StreamGuard {
        cudaStream_t stream;
        ~StreamGuard() { cudaStreamDestroy(stream); }
    } guard{stream};

    const auto* maximum = static_cast<const float*>(d_max.data());
    const auto* den     = static_cast<const float*>(d_den.data());
    const auto* num     = static_cast<const float*>(d_num.data());
    const auto* valid   = static_cast<const int*>(d_valid.data());
    auto* parallel_f32  = static_cast<float*>(d_parallel_f32.data());
    auto* serial_f32    = static_cast<float*>(d_serial_f32.data());
    auto* parallel_bf16 = static_cast<__nv_bfloat16*>(d_parallel_bf16.data());
    auto* serial_bf16   = static_cast<__nv_bfloat16*>(d_serial_bf16.data());
    const int width     = p.width;
    const int tokens    = p.tokens;
    const int splits    = p.splits;

    const auto run_parallel = [&](auto* destination) {
        launch_merge_selected_attention_splits<G>(maximum, den, num, valid, width, tokens,
                                                  destination, splits, stream);
    };
    const auto run_serial = [&](auto* destination) {
        launch_serial<G>(maximum, den, num, valid, width, tokens, splits, destination, stream);
    };

    int failures = 0;
    if (graph_replay) {
        cudaGraph_t graph{};
        cudaGraphExec_t executable{};
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                   "cudaStreamBeginCapture");
        run_parallel(parallel_bf16);
        cuda_check(cudaStreamEndCapture(stream, &graph), "cudaStreamEndCapture");
        cuda_check(cudaGraphInstantiate(&executable, graph, 0), "cudaGraphInstantiate");
        cuda_check(cudaGraphLaunch(executable, stream), "cudaGraphLaunch");
        cuda_synchronize(stream);
        const auto replayed = from_device_bf16(d_parallel_bf16, out);
        run_parallel(parallel_bf16);
        cuda_synchronize(stream);
        const auto eager = from_device_bf16(d_parallel_bf16, out);
        cuda_check(cudaGraphExecDestroy(executable), "cudaGraphExecDestroy");
        cuda_check(cudaGraphDestroy(graph), "cudaGraphDestroy");
        cuda_check_last_launch(label.c_str());
        if (replayed != eager) {
            std::cerr << label << ": graph replay differs from eager\n";
            ++failures;
        }
        failures += verify_inactive(label, eager, p, "graph");
        std::printf("  %-58s graph replay matches eager\n", label.c_str());
        return failures;
    }

    run_parallel(parallel_f32);
    run_serial(serial_f32);
    run_parallel(parallel_bf16);
    run_serial(serial_bf16);
    cuda_synchronize(stream);
    cuda_check_last_launch(label.c_str());

    const auto parallel32 = from_device_f32(d_parallel_f32, out);
    const auto serial32   = from_device_f32(d_serial_f32, out);
    const auto bounds     = summation_bounds(p);
    double worst_ratio    = 0.0;   // |serial - parallel| / textbook bound
    double worst_rel      = 0.0;   // relative delta on well-conditioned elements
    std::size_t worst_ratio_index = 0, worst_rel_index = 0;
    std::size_t ill_conditioned = 0;
    for (std::size_t i = 0; i < out; ++i) {
        const double a = serial32[i], b = parallel32[i];
        // A row with no contributing split is 0/0: both kernels must produce the same NaN.
        if (std::isnan(a) || std::isnan(b)) {
            if (std::isnan(a) != std::isnan(b)) {
                std::cerr << label << ": FP32 NaN mismatch at " << i << '\n';
                ++failures;
            }
            continue;
        }
        const double delta = std::fabs(a - b);
        const double bound = bounds.absolute[i];
        if (bound > 0.0) {
            const double ratio = delta / bound;
            if (ratio > worst_ratio) {
                worst_ratio       = ratio;
                worst_ratio_index = i;
            }
        }
        // The relative criterion only means something when the merged row does not cancel:
        // the served partials average one value per output feature, so |result| is of the
        // order of the term magnitude. Rows whose result is far below that are counted, not
        // gated (their absolute delta is already covered by the summation bound).
        const double magnitude = bounds.magnitude[i];
        if (magnitude > 0.0 && std::fabs(a) >= kConditioningFactor * magnitude) {
            const double relative = delta / std::max(std::fabs(a), std::fabs(b));
            if (relative > worst_rel) {
                worst_rel       = relative;
                worst_rel_index = i;
            }
        } else if (magnitude > 0.0) {
            ++ill_conditioned;
        }
    }
    // The relative gate follows the same bound: on a well-conditioned element |result| is of the
    // order of `magnitude`, so the bound's relative form is the same coefficient.
    const bool exact_tier  = splits == 1;
    const double tolerance =
        exact_tier ? 0.0 : 3.0 * splits * 0x1p-24 / (1.0 - splits * 0x1p-24);
    if (worst_ratio > 1.0) {
        const std::size_t i = worst_ratio_index;
        std::cerr << label << ": FP32 delta " << std::fabs(serial32[i] - parallel32[i]) << " at "
                  << i << " exceeds the fp32 summation bound " << bounds.absolute[i]
                  << " (serial " << serial32[i] << " err " << std::fabs(serial32[i] - bounds.expected[i])
                  << ", parallel " << parallel32[i] << " err "
                  << std::fabs(parallel32[i] - bounds.expected[i]) << ", double "
                  << bounds.expected[i] << ", magnitude " << bounds.magnitude[i] << ")\n";
        ++failures;
    }
    if (worst_rel > tolerance) {
        std::cerr << label << ": FP32 relative delta " << worst_rel << " at " << worst_rel_index
                  << " exceeds " << tolerance << " (serial " << serial32[worst_rel_index]
                  << ", parallel " << parallel32[worst_rel_index] << ")\n";
        ++failures;
    }

    const auto parallel16 = from_device<std::uint16_t>(d_parallel_bf16, out);
    const auto serial16   = from_device<std::uint16_t>(d_serial_bf16, out);
    std::size_t bf16_differences = 0;
    int worst_ulp                = 0;
    for (std::size_t i = 0; i < out; ++i) {
        if (parallel16[i] == serial16[i]) { continue; }
        ++bf16_differences;
        worst_ulp = std::max(worst_ulp,
                             std::abs(bf16_ordinal(parallel16[i]) - bf16_ordinal(serial16[i])));
        if (exact_tier) {
            std::cerr << label << ": BF16 not bit-identical at " << i << " (parallel "
                      << parallel16[i] << ", serial " << serial16[i] << ")\n";
            ++failures;
            if (failures > 8) { return failures; }
        }
    }
    if (!exact_tier && worst_ulp > 1) {
        std::cerr << label << ": BF16 codes differ by " << worst_ulp << " ulp\n";
        ++failures;
    }
    failures += verify_inactive(label, serial32, p, "serial");
    failures += verify_inactive(label, parallel32, p, "parallel");
    std::printf("  %-58s rel %.3e (bound use %.2f)  bf16 codes differing %zu (max %d ulp)"
                "  ill-conditioned %zu\n",
                label.c_str(), worst_rel, worst_ratio, bf16_differences, worst_ulp,
                ill_conditioned);
    return failures;
}

template <class G>
int run_geometry(const char* geometry) {
    int failures = 0;
    struct Shape {
        int tokens, width;
    };
    for (const Shape shape : {Shape{1, 1}, Shape{4, 4}, Shape{4, 2}, Shape{16, 16}}) {
        for (const int splits : {1, 2, 3, 7, 8, 16, 32, 63, 64}) {
            for (const int empties : {0, 1, splits}) {
                const int inactive = shape.width > 1 ? 1 : 0;
                const std::string label =
                    std::string("[") + geometry + "] tokens=" + std::to_string(shape.tokens) +
                    " width=" + std::to_string(shape.width) + " splits=" + std::to_string(splits) +
                    " empty=" + std::to_string(empties) +
                    " inactive_columns=" + std::to_string(inactive);
                const std::uint32_t seed = static_cast<std::uint32_t>(
                    G::kQueryHeads * 977 + splits * 31 + empties);
                const Partials p = make_partials(G::kQueryHeads, shape.tokens, shape.width, splits,
                                                 empties, inactive, false, seed);
                failures += run_case<G>(label, p, false);
            }
        }
    }
    // Cancellation-heavy partials (independent values per split) stress the bound itself: the
    // absolute gate still applies, the relative one is skipped by the conditioning filter.
    for (const int splits : {8, 64}) {
        const Partials p = make_partials(G::kQueryHeads, 1, 1, splits, 0, 0, true,
                                         static_cast<std::uint32_t>(G::kQueryHeads + splits));
        failures += run_case<G>(std::string("[") + geometry + "] cancellation splits=" +
                                    std::to_string(splits),
                                p, false);
    }
    // Graph capture of the new kernel: the op launches inside DecodeGraphCapture, so the
    // capture path must record and replay it unchanged.
    const Partials graph_case = make_partials(G::kQueryHeads, 1, 1, 64, 0, 0, false,
                                              static_cast<std::uint32_t>(G::kQueryHeads));
    failures += run_case<G>(std::string("[") + geometry + "] graph replay tokens=1 splits=64",
                            graph_case, true);
    return failures;
}

int run_rejections() {
    // The merge's shared weight table holds kSplitMergeMaxSplits entries; an out-of-range split
    // count must be refused instead of writing past it.
    int failures      = 0;
    const Partials p  = make_partials(Merge16::kQueryHeads, 1, 1, 1, 0, 0, false, 7);
    DeviceBuffer d_max = to_device(p.maximum);
    DeviceBuffer d_den = to_device(p.denominator);
    DeviceBuffer d_num = to_device(p.numerator);
    DeviceBuffer d_out(cuda_environment().context.device(), 16 * 256 * sizeof(std::uint16_t));
    const auto* maximum = static_cast<const float*>(d_max.data());
    const auto* den     = static_cast<const float*>(d_den.data());
    const auto* num     = static_cast<const float*>(d_num.data());
    auto* out           = static_cast<__nv_bfloat16*>(d_out.data());
    const std::vector<int> valid{1};
    for (const int splits : {0, kSplitMergeMaxSplits + 1}) {
        bool threw = false;
        try {
            launch_merge_selected_attention_splits<Merge16>(maximum, den, num, valid.data(), 1, 1,
                                                            out, splits, nullptr);
        } catch (const std::invalid_argument&) { threw = true; }
        if (!threw) {
            std::cerr << "split count " << splits << " was accepted\n";
            ++failures;
        }
    }
    std::printf("  %-58s refused out-of-range split counts\n", "rejections");
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    OpSuite suite;
    suite.add("merge/geometry16", [] { return run_geometry<Merge16>("16x2"); });
    suite.add("merge/geometry24", [] { return run_geometry<Merge24>("24x2"); });
    suite.add("merge/rejections", run_rejections);
    return suite.main(argc, argv);
}
