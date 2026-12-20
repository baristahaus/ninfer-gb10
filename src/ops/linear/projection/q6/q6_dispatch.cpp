#include "ops/linear/projection/q6/q6_dispatch.h"
#include "ops/linear/projection/q6/q6_shapes.h"
#include <array>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
constexpr std::array<LinearShapeRow<Q6LaunchSelector>, 3> kShapeRows{{
    {248320, 5120, select_q6_n248320_k5120},
    {248320, 2048, select_q6_n248320_k2048},
    {1152, 1536, select_q6_n1152_k1536},
}};
constexpr LinearShapeTable<Q6LaunchSelector> kShapes{kShapeRows};
} // namespace

std::span<const LinearShapeRow<Q6LaunchSelector>> q6_shape_rows() { return kShapeRows; }

Q6Launch select_q6_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
    if (t <= 0) throw std::invalid_argument("q6 linear: T must be positive");
    return resolve_shape(kShapes, n, k, t, "q6");
}

Q6Launch select_q6_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    if (!valid_linear_policy(policy)) throw std::invalid_argument("q6 linear: unsupported policy");
    return select_q6_a16_launch(n, k, t);
}

void q6_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                 cudaStream_t stream) {
    select_q6_launch(weight.n, weight.k, x.ne[1], policy)(x, weight, out, stream);
}
} // namespace ninfer::ops::detail
