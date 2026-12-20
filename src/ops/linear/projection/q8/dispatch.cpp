#include "ops/linear/projection/q8/q8_dispatch.h"
#include <stdexcept>

namespace ninfer::ops::detail {
Q8Launch select_q8_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
    if (t <= 0) throw std::invalid_argument("q8 linear: T must be positive");
    const LinearShapeTable<Q8LaunchSelector> table{q8_shape_rows()};
    return resolve_shape(table, n, k, t, "q8");
}
} // namespace ninfer::ops::detail
