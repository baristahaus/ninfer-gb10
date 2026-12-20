#pragma once

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace ninfer::ops::detail {

template <class Value>
struct LinearShapeRow {
    std::int32_t n;
    std::int32_t k;
    Value value;
};

template <class Value>
class LinearShapeTable {
public:
    using Row = LinearShapeRow<Value>;

    constexpr explicit LinearShapeTable(std::span<const Row> rows) : rows_(rows) {}

    [[nodiscard]] constexpr std::span<const Row> rows() const { return rows_; }

    [[nodiscard]] const Row* find(std::int32_t n, std::int32_t k) const {
        for (const auto& row : rows_) {
            if (row.n == n && row.k == k) return &row;
        }
        return nullptr;
    }

private:
    std::span<const Row> rows_;
};

template <class Launch>
struct LinearShapeBand {
    std::int32_t max_tokens;
    Launch launch;
};

template <class Launch, const LinearShapeBand<Launch>* Bands>
Launch select_linear_band(std::int32_t tokens) {
    for (const auto* band = Bands;; ++band) {
        if (band->max_tokens == 0 || tokens <= band->max_tokens) return band->launch;
    }
}

[[noreturn]] inline void throw_unsupported_shape(const char* family, std::int32_t n,
                                                 std::int32_t k, std::int32_t tokens = 0,
                                                 std::string_view detail = {}) {
    std::string message = std::string(family) + " linear: unsupported shape N" +
                          std::to_string(n) + "K" + std::to_string(k);
    if (tokens > 0) message += " T" + std::to_string(tokens);
    if (!detail.empty()) message += " " + std::string(detail);
    throw std::invalid_argument(std::move(message));
}

template <class Selector>
std::invoke_result_t<Selector, std::int32_t>
resolve_shape(const LinearShapeTable<Selector>& table, std::int32_t n, std::int32_t k,
              std::int32_t tokens, const char* family) {
    if (const auto* row = table.find(n, k)) return row->value(tokens);
    throw_unsupported_shape(family, n, k, tokens);
}

template <class Shape>
const Shape& resolve_shape_entry(const LinearShapeTable<const Shape*>& table, std::int32_t n,
                                 std::int32_t k, const char* family,
                                 std::string_view detail = {}) {
    if (const auto* row = table.find(n, k)) return *row->value;
    throw_unsupported_shape(family, n, k, 0, detail);
}

} // namespace ninfer::ops::detail
