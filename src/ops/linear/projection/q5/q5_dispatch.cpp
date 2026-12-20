#include "ops/linear/projection/q5/q5_dispatch.h"
#include "ops/linear/projection/q5/q5_shapes.h"
#include <array>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
constexpr std::array<LinearShapeRow<Q5LaunchSelector>, 8> kShapeRows{{
    {1024, 5120, select_q5_n1024_k5120},
    {6144, 5120, select_q5_n6144_k5120},
    {17408, 5120, select_q5_n17408_k5120},
    {7168, 5120, select_q5_n7168_k5120},
    {5120, 6144, select_q5_n5120_k6144},
    {5120, 17408, select_q5_n5120_k17408},
    {1152, 1152, select_q5_n1152_k1152},
    {1152, 4304, select_q5_n1152_k4304},
}};
constexpr LinearShapeTable<Q5LaunchSelector> kShapes{kShapeRows};
} // namespace

std::span<const LinearShapeRow<Q5LaunchSelector>> q5_shape_rows() { return kShapeRows; }

Q5Launch select_q5_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
    if (t <= 0) throw std::invalid_argument("q5 linear: T must be positive");
    return resolve_shape(kShapes, n, k, t, "q5");
}

Q5Launch select_q5_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    if (!valid_linear_policy(policy)) throw std::invalid_argument("q5 linear: unsupported policy");
    return select_q5_a16_launch(n, k, t);
}

void q5_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                 cudaStream_t stream) {
    select_q5_launch(weight.n, weight.k, x.ne[1], policy)(x, weight, out, stream);
}
} // namespace ninfer::ops::detail
