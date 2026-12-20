#include "ops/linear/projection/bf16/bf16_dispatch.h"
#include "ops/linear/bf16/flash_next/bf16_dispatch.h"
#include <stdexcept>

namespace ninfer::ops::detail {
Bf16Launch select_bf16_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
    if (t <= 0) throw std::invalid_argument("bf16 linear: T must be positive");
    const LinearShapeTable<Bf16LaunchSelector> table{bf16_shape_rows()};
    if (const auto* row = table.find(n, k)) return row->value(t);
    // Flash-Next family shapes (GDN block, QSA projections, ...) are registered in the
    // Flash-Next BF16 bank dispatch.
    return flash_next::select_bf16_a16_launch(n, k, t);
}

Bf16Launch select_bf16_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    if (!valid_linear_policy(policy))
        throw std::invalid_argument("bf16 linear: unsupported policy");
    return select_bf16_a16_launch(n, k, t);
}

void bf16_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                   cudaStream_t stream) {
    select_bf16_launch(weight.n, weight.k, x.ne[1], policy)(x, weight, out, stream);
}
} // namespace ninfer::ops::detail
