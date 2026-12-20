#include "ops/linear/add/runner.h"
#include "ops/linear/bank_cases.h"
#include "ninfer/ops/linear_add.h"
#include "support/expect.h"

namespace ninfer::test::linear_add {

void add_bank_cases(Suite& suite) {
    constexpr int n = 5120, k = 6144, output_rows = 5120;
    linear_suite::run_bank_cases(
        suite, n, k, output_rows, {5120}, 129, true,
        [&](const Weight&, ops::LinearPolicy policy, int t) {
            return ops::linear_add_workspace_capacity_bytes(QType::NVFP4, n, k, policy, t, t);
        },
        [](Tensor input, const Weight& weight, const std::vector<Tensor>& outputs,
           ops::LinearPolicy policy, MemoryArena& workspace, CudaExecutionView cuda) {
            ops::linear_add(input, weight, outputs[0], policy, workspace, cuda);
        },
        [](double projection, double, double) { return projection + 0.5; },
        [](ops::LinearPolicy policy) {
            return policy == ops::LinearPolicy::AllowA4
                       ? ReductionCriterion{0.16, 1.0 / 256.0, 0.16}
                       : ReductionCriterion{0.02, 1.0 / 256.0, 0.02};
        });
}
} // namespace ninfer::test::linear_add
