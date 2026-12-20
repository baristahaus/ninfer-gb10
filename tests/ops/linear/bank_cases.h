#pragma once

#include "ops/linear/support.h"
#include "ops/linear/weights.h"
#include "ops/input_projection_test_common.h"
#include "ninfer/ops/linear.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::test::linear_suite {

// The four public Linear family bank checks share one fixture recipe and sampling pattern; only
// the Op, output layout, residual seed and expected formula differ.
template <class Capacity, class Launch, class Expected, class Tolerance>
void run_bank_cases(Suite& suite, int n, int k, int output_rows, std::vector<int> segments,
                    int a16_tokens, bool seeded_output, Capacity capacity, Launch launch,
                    Expected expected, Tolerance tolerance) {
    struct BankCall {
        int t;
        ops::LinearPolicy policy;
    };

    std::vector<BankCall> calls;
    std::vector<Case> cases;
    for (auto policy : {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA4}) {
        for (int t : {1, policy == ops::LinearPolicy::A16Only ? a16_tokens : 257}) {
            calls.push_back({t, policy});
            cases.push_back(make_case("nvfp4", n, k, t, policy, Execution::Eager,
                                      "bank/s701/expert1-row128/div128"));
        }
    }
    suite.add(std::move(cases), [=](auto selected, auto declared) {
        linear_weights::BankFixture bank(n, k);
        const auto rows = input_projection::sampled_rows(output_rows, 17);
        std::vector<double> sums, up_sums;
        for (int row : rows) {
            double sum = 0, up = 0;
            for (int column = 0; column < k; ++column) {
                sum += quantized_weight::logical_weight_fp64(bank.packed, row, column);
                if (n > output_rows)
                    up += quantized_weight::logical_weight_fp64(bank.packed, row + output_rows,
                                                                column);
            }
            sums.push_back(sum);
            up_sums.push_back(up);
        }
        int failures = 0;
        for (auto index : selected) {
            const auto call   = calls[index];
            const auto& label = declared[index].id;
            std::vector<std::uint16_t> bits(std::size_t(k) * call.t);
            for (int token = 0; token < call.t; ++token)
                std::fill_n(bits.data() + std::size_t(token) * k, k,
                            f32_to_bf16(token % 2 ? -6.0F : 6.0F));
            auto input_storage = to_device(bits);
            Tensor input(input_storage.span(), DType::BF16, {k, call.t});
            std::vector<input_projection::GuardedBf16Tensor> outputs;
            for (int count : segments) outputs.emplace_back(count, call.t);
            std::vector<Tensor> tensors;
            for (auto& output : outputs) tensors.push_back(output.tensor());
            if (seeded_output)
                outputs[0].copy_from_bits(std::vector<std::uint16_t>(
                    std::size_t(output_rows) * call.t, f32_to_bf16(0.5F)));
            const auto bytes = capacity(bank.weight, call.policy, call.t);
            GuardedDeviceBuffer scratch(bytes);
            MemoryArena workspace(scratch.span());
            launch(input, bank.weight, tensors, call.policy, workspace,
                   cuda_environment().default_execution);
            cuda_synchronize();
            std::vector<std::vector<double>> downloaded;
            for (auto& output : outputs) {
                failures += output.verify_guards(label) + output.verify_fully_written(label);
                downloaded.push_back(output.values());
            }
            std::vector<double> actual, expected_values;
            for (std::size_t i = 0; i < rows.size(); ++i) {
                int row             = rows[i];
                std::size_t segment = 0;
                while (row >= segments[segment]) row -= segments[segment++];
                for (int token : input_projection::sampled_rows(call.t, 7)) {
                    const double x                = token % 2 ? -6.0 : 6.0;
                    const double projection_value = sums[i] * x;
                    expected_values.push_back(expected(projection_value, up_sums[i], x));
                    actual.push_back(
                        downloaded[segment][std::size_t(token) * segments[segment] + row]);
                }
            }
            failures += verify_reduction(label, actual, expected_values, tolerance(call.policy));
            failures += scratch.verify_guards(label);
            failures += linear_common::verify_preserved(input_storage.data(),
                                                        std::as_bytes(std::span(bits)), label);
            if (workspace.used() != 0 || workspace.peak_used() > bytes) ++failures;
        }
        return failures + bank.verify_preserved();
    });
}

} // namespace ninfer::test::linear_suite
