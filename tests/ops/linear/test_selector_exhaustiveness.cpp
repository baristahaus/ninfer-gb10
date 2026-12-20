#include "ops/linear/projection/bf16/bf16_dispatch.h"
#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "ops/linear/projection/fp8/fp8_dispatch.h"
#include "ops/linear/projection/fp8/fp8_shapes.h"
#include "ops/linear/projection/nvfp4/nvfp4_dispatch.h"
#include "ops/linear/projection/nvfp4/nvfp4_shapes.h"
#include "ops/linear/projection/q4/q4_dispatch.h"
#include "ops/linear/projection/q4/q4_shapes.h"
#include "ops/linear/projection/q5/q5_dispatch.h"
#include "ops/linear/projection/q5/q5_shapes.h"
#include "ops/linear/projection/q6/q6_dispatch.h"
#include "ops/linear/projection/q6/q6_shapes.h"
#include "ops/linear/projection/q8/q8_dispatch.h"
#include "ops/linear/projection/q8/shapes.h"
#include "ops/linear/projection/runner.h"
#include "ops/linear/support.h"

#include <cstdint>
#include <exception>
#include <iostream>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace ninfer::ops::detail;
using ninfer::test::linear::Suite;
using ShapeKey = std::pair<std::int32_t, std::int32_t>;

std::map<std::string, std::set<ShapeKey>> catalogue_cases() {
    Suite suite;
    ninfer::test::linear::add_bf16_cases(suite);
    ninfer::test::linear::add_q4_cases(suite);
    ninfer::test::linear::add_q5_cases(suite);
    ninfer::test::linear::add_q6_cases(suite);
    ninfer::test::linear::add_q8_cases(suite);
    ninfer::test::linear::add_fp8_cases(suite);
    ninfer::test::linear::add_nvfp4_cases(suite);
    std::map<std::string, std::set<ShapeKey>> covered;
    for (const auto& test : suite.cases()) {
        if (test.n > 0 && test.k > 0) covered[test.format].emplace(test.n, test.k);
    }
    return covered;
}

template <class Selector>
int check_table(const char* format, std::span<const LinearShapeRow<Selector>> rows,
                const std::set<ShapeKey>& covered, const char* resolve_family) {
    int failures = 0;
    LinearShapeTable<Selector> table{rows};
    std::set<ShapeKey> seen;
    for (const auto& row : rows) {
        const ShapeKey key{row.n, row.k};
        if (!seen.insert(key).second) {
            std::cerr << format << " duplicate shape N" << row.n << "K" << row.k << '\n';
            ++failures;
        }
        if (covered.find(key) == covered.end()) {
            std::cerr << format << " shape N" << row.n << "K" << row.k
                      << " has no case in the projection suite\n";
            ++failures;
        }
        if (row.value == nullptr) {
            std::cerr << format << " shape N" << row.n << "K" << row.k << " has no selector\n";
            ++failures;
        }
        bool small_ok = false;
        bool large_ok = false;
        for (const std::int32_t tokens : {1, 4, 4096, 32768}) {
            try {
                if (resolve_shape(table, row.n, row.k, tokens, resolve_family) == nullptr) {
                    std::cerr << format << " shape N" << row.n << "K" << row.k << " T" << tokens
                              << " resolved to a null launcher\n";
                    ++failures;
                } else if (tokens <= 4) {
                    small_ok = true;
                } else {
                    large_ok = true;
                }
            } catch (const std::invalid_argument&) {
                // A selector may declare a narrower token domain (multiple of 4, max extent).
            }
        }
        if (!small_ok || !large_ok) {
            std::cerr << format << " shape N" << row.n << "K" << row.k
                      << " does not resolve across its token domain\n";
            ++failures;
        }
    }
    try {
        (void)resolve_shape(table, 0, 0, 1, resolve_family);
        std::cerr << format << " accepted an unregistered shape\n";
        ++failures;
    } catch (const std::invalid_argument& error) {
        const std::string message = error.what();
        if (message.find(resolve_family) == std::string::npos ||
            message.find("N0K0") == std::string::npos) {
            std::cerr << format << " refusal does not name the shape: " << message << '\n';
            ++failures;
        }
    }
    return failures;
}

template <class Shape>
int check_descriptor_table(const char* format, std::span<const LinearShapeRow<const Shape*>> rows,
                           const std::set<ShapeKey>& covered) {
    int failures = 0;
    LinearShapeTable<const Shape*> table{rows};
    std::set<ShapeKey> seen;
    for (const auto& row : rows) {
        const ShapeKey key{row.n, row.k};
        if (!seen.insert(key).second) {
            std::cerr << format << " duplicate shape N" << row.n << "K" << row.k << '\n';
            ++failures;
        }
        if (covered.find(key) == covered.end()) {
            std::cerr << format << " shape N" << row.n << "K" << row.k
                      << " has no case in the projection suite\n";
            ++failures;
        }
        if (row.value == nullptr || row.value->n != row.n || row.value->k != row.k ||
            row.value->a16 == nullptr) {
            std::cerr << format << " shape N" << row.n << "K" << row.k
                      << " has an invalid descriptor\n";
            ++failures;
        } else if constexpr (requires { row.value->uses_a8; }) {
            if (row.value->uses_a8 == nullptr) {
                std::cerr << format << " shape N" << row.n << "K" << row.k
                          << " has no A8 policy predicate\n";
                ++failures;
            }
        } else {
            if (row.value->a4 == nullptr || row.value->uses_a4 == nullptr) {
                std::cerr << format << " shape N" << row.n << "K" << row.k
                          << " has no A4 route\n";
                ++failures;
            }
        }
    }
    try {
        (void)resolve_shape_entry(table, 0, 0, format);
        std::cerr << format << " accepted an unregistered shape\n";
        ++failures;
    } catch (const std::invalid_argument& error) {
        const std::string message = error.what();
        if (message.find(format) == std::string::npos ||
            message.find("N0K0") == std::string::npos) {
            std::cerr << format << " refusal does not name the shape: " << message << '\n';
            ++failures;
        }
    }
    return failures;
}

} // namespace

int main() {
    const auto covered = catalogue_cases();
    auto cases = [&](const char* format) -> const std::set<ShapeKey>& {
        static const std::set<ShapeKey> empty;
        const auto it = covered.find(format);
        return it == covered.end() ? empty : it->second;
    };
    int failures = 0;
    failures += check_table("q4", q4_shape_rows(), cases("q4"), "q4");
    failures += check_table("q5", q5_shape_rows(), cases("q5"), "q5");
    failures += check_table("q6", q6_shape_rows(), cases("q6"), "q6");
    failures += check_table("q8", q8_shape_rows(), cases("q8"), "q8");
    failures += check_table("bf16", bf16_shape_rows(), cases("bf16"), "bf16");
    failures += check_descriptor_table("fp8", fp8_shape_rows(), cases("fp8"));
    failures += check_descriptor_table("nvfp4", nvfp4_shape_rows(), cases("nvfp4"));
    if (failures != 0) {
        std::cerr << "selector exhaustiveness: " << failures << " failure(s)\n";
        return 1;
    }
    return 0;
}
