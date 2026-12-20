#include "ops/linear/swiglu/runner.h"
#include "ops/linear/bank_cases.h"
#include "ninfer/ops/linear_swiglu.h"
#include "support/expect.h"

namespace ninfer::test::linear_swiglu {

void add_bank_cases(Suite& suite) {
    constexpr int n = 34816, k = 5120, output_rows = 17408;
    linear_suite::run_bank_cases(
        suite, n, k, output_rows, {17408}, 16, false,
        [&](const Weight&, ops::LinearPolicy policy, int t) {
            return ops::linear_swiglu_workspace_capacity_bytes(QType::NVFP4, n, k, policy, t, t);
        },
        [](Tensor input, const Weight& weight, const std::vector<Tensor>& outputs,
           ops::LinearPolicy policy, MemoryArena& workspace, CudaExecutionView cuda) {
            ops::linear_swiglu(input, weight, outputs[0], policy, workspace, cuda);
        },
        [](double projection, double up, double x) {
            return projection / (1.0 + std::exp(-projection)) * up * x;
        },
        [](ops::LinearPolicy policy) {
            return policy == ops::LinearPolicy::AllowA4
                       ? ReductionCriterion{0.16, 0.01, 0.16}
                       : ReductionCriterion{0.02, 1.0 / 256.0, 0.02};
        });
}
} // namespace ninfer::test::linear_swiglu
