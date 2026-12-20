#include "ops/linear/add/dispatch.h"
#include <stdexcept>

namespace ninfer::ops::detail {
LinearAddLaunch select_q5_linear_add(std::int32_t rows, std::int32_t k, std::int32_t tokens) {
    if (tokens > 0) {
        const LinearShapeTable<LinearAddSelector> table{q5_add_shape_rows()};
        if (const auto* row = table.find(rows, k)) return row->value(tokens);
    }
    throw std::invalid_argument("q5 linear_add: unsupported shape or token extent");
}

LinearAddLaunch select_q8_linear_add(std::int32_t rows, std::int32_t k, std::int32_t tokens) {
    if (tokens > 0) {
        const LinearShapeTable<LinearAddSelector> table{q8_add_shape_rows()};
        if (const auto* row = table.find(rows, k)) return row->value(tokens);
    }
    throw std::invalid_argument("q8 linear_add: unsupported shape or token extent");
}
} // namespace ninfer::ops::detail
