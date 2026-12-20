#include "ops/linear/projection/runner.h"
#include "ops/linear/bank_cases.h"
#include "ninfer/ops/linear.h"
#include "support/expect.h"

namespace ninfer::test::linear {

void add_bank_cases(Suite& suite) {
    constexpr int n = 14336, k = 5120, output_rows = 14336;
    linear_suite::run_bank_cases(
        suite, n, k, output_rows, {14336}, 129, false,
        [&](const Weight&, ops::LinearPolicy policy, int t) {
            return ops::linear_workspace_capacity_bytes(QType::NVFP4, n, k, policy, t, t);
        },
        [](Tensor input, const Weight& weight, const std::vector<Tensor>& outputs,
           ops::LinearPolicy policy, MemoryArena& workspace, CudaExecutionView cuda) {
            ops::linear(input, weight, outputs[0], policy, workspace, cuda);
        },
        [](double projection, double, double) { return projection; },
        [](ops::LinearPolicy policy) {
            return policy == ops::LinearPolicy::AllowA4
                       ? ReductionCriterion{0.16, 1.0 / 256.0, 0.16}
                       : ReductionCriterion{0.02, 1.0 / 256.0, 0.02};
        });
}
} // namespace ninfer::test::linear
