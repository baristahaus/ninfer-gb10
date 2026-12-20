#include "evaluation.h"
#include "support/expect.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using ninfer::test::check;

int check_partition(std::size_t tokens, std::uint32_t context, std::uint32_t stride) {
    const auto windows   = ninfer::perplexity::plan_windows(tokens, context, stride);
    int failures         = 0;
    std::size_t frontier = 1;
    for (const auto& window : windows) {
        failures += check(window.input_begin < window.input_end, "window input is nonempty");
        failures +=
            check(window.input_end - window.input_begin <= context, "window respects context");
        failures += check(window.target_begin == frontier, "target ranges are contiguous");
        failures += check(window.target_end <= window.input_end, "targets are inside input window");
        failures += check(window.first_target == window.target_begin - window.input_begin,
                          "local target matches global range");
        frontier = window.target_end;
    }
    failures += check(frontier == tokens, "targets cover every token after the first");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += check_partition(2, 4096, 2048);
    failures += check_partition(4096, 4096, 2048);
    failures += check_partition(4097, 4096, 2048);
    failures += check_partition(12001, 4096, 2048);

    const std::array<ninfer::perplexity::WindowPlan, 3> expected{{
        {.input_begin = 0, .input_end = 6, .target_begin = 1, .target_end = 6, .first_target = 1},
        {.input_begin = 2, .input_end = 8, .target_begin = 6, .target_end = 8, .first_target = 4},
        {.input_begin = 4, .input_end = 10, .target_begin = 8, .target_end = 10, .first_target = 4},
    }};
    const auto planned = ninfer::perplexity::plan_windows(10, 6, 2);
    failures += check(planned.size() == expected.size(), "window count matches the protocol");
    for (std::size_t index = 0; index < std::min(planned.size(), expected.size()); ++index) {
        const auto& actual = planned[index];
        const auto& wanted = expected[index];
        failures += check(actual.input_begin == wanted.input_begin &&
                              actual.input_end == wanted.input_end &&
                              actual.target_begin == wanted.target_begin &&
                              actual.target_end == wanted.target_end &&
                              actual.first_target == wanted.first_target,
                          "window boundaries match the protocol");
    }

    const std::vector<float> first{-1.0F, -2.0F};
    const std::vector<float> second{-3.0F};
    ninfer::perplexity::ScoreAggregate a;
    ninfer::perplexity::ScoreAggregate b;
    a.add(first);
    b.add(second);
    a.add(b);
    failures += check(a.scored_tokens == 3, "aggregate counts target tokens");
    failures += check(std::abs(a.total_nll - 6.0) < 1e-12, "aggregate accumulates FP64 NLL");
    failures += check(std::abs(a.mean_nll() - 2.0) < 1e-12, "aggregate computes mean NLL");
    failures += check(std::abs(a.ppl() - std::exp(2.0)) < 1e-12, "aggregate computes perplexity");

    std::cout << (failures == 0 ? "OK" : "FAIL") << " perplexity_evaluation\n";
    return failures == 0 ? 0 : 1;
}
