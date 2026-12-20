#include "ops/linear/split/runner.h"
#include "ops/linear/bank_cases.h"
#include "ninfer/ops/linear_split.h"
#include "support/expect.h"

#include <array>

namespace ninfer::test::linear_split {

void add_bank_cases(Suite& suite) {
    constexpr int n = 14336, k = 5120, output_rows = 14336;
    linear_suite::run_bank_cases(
        suite, n, k, output_rows, {6144, 1024, 6144, 1024}, 129, false,
        [](const Weight& weight, ops::LinearPolicy policy, int t) {
            static constexpr std::array<std::int32_t, 4> segments{6144, 1024, 6144, 1024};
            return ops::linear_split_workspace_capacity_bytes(
                ops::SingleProjectionWeight{weight, policy}, segments, t, t);
        },
        [](Tensor input, const Weight& weight, const std::vector<Tensor>& outputs,
           ops::LinearPolicy policy, MemoryArena& workspace, CudaExecutionView cuda) {
            ops::linear_split(input, ops::SingleProjectionWeight{weight, policy}, outputs,
                              workspace, cuda);
        },
        [](double projection, double, double) { return projection; },
        [](ops::LinearPolicy policy) {
            return policy == ops::LinearPolicy::AllowA4
                       ? ReductionCriterion{0.16, 1.0 / 256.0, 0.16}
                       : ReductionCriterion{0.02, 1.0 / 256.0, 0.02};
        });
}
} // namespace ninfer::test::linear_split
