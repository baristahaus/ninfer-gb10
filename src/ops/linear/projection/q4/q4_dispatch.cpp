#include "ops/linear/projection/q4/q4_dispatch.h"
#include "ops/linear/projection/q4/q4_shapes.h"
#include <array>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
constexpr std::array<LinearShapeRow<Q4LaunchSelector>, 15> kShapeRows{{
    {1024, 5120, select_q4_n1024_k5120},
    {4096, 5120, select_q4_n4096_k5120},
    {10240, 5120, select_q4_n10240_k5120},
    {5120, 6144, select_q4_n5120_k6144},
    {6144, 5120, select_q4_n6144_k5120},
    {7168, 5120, select_q4_n7168_k5120},
    {34816, 5120, select_q4_n34816_k5120},
    {131072, 5120, select_q4_n131072_k5120},
    {17408, 5120, select_q4_n17408_k5120},
    {131072, 2048, select_q4_n131072_k2048},
    {248320, 2560, select_q4_n248320_k2560},
    {124160, 2560, select_q4_n124160_k2560},
    {147456, 2560, select_q4_n147456_k2560},
    {3456, 1152, select_q4_n3456_k1152},
    {4304, 1152, select_q4_n4304_k1152},
}};
constexpr LinearShapeTable<Q4LaunchSelector> kShapes{kShapeRows};
} // namespace

std::span<const LinearShapeRow<Q4LaunchSelector>> q4_shape_rows() { return kShapeRows; }

Q4Launch select_q4_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
    if (t <= 0) throw std::invalid_argument("q4 linear: T must be positive");
    return resolve_shape(kShapes, n, k, t, "q4");
}

Q4Launch select_q4_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    if (!valid_linear_policy(policy)) throw std::invalid_argument("q4 linear: unsupported policy");
    return select_q4_a16_launch(n, k, t);
}

void q4_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                 cudaStream_t stream) {
    select_q4_launch(weight.n, weight.k, x.ne[1], policy)(x, weight, out, stream);
}
} // namespace ninfer::ops::detail
