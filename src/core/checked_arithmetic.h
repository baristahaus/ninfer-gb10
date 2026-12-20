#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::core {

[[nodiscard]] constexpr bool is_power_of_two(std::size_t value) noexcept {
    return value != 0 && (value & (value - 1)) == 0;
}

// size_t checked arithmetic throwing std::overflow_error(label) on overflow. Non-power-of-two
// alignment throws std::invalid_argument.
[[nodiscard]] inline std::size_t checked_add(std::size_t a, std::size_t b, const char* label) {
    if (b > std::numeric_limits<std::size_t>::max() - a) { throw std::overflow_error(label); }
    return a + b;
}

[[nodiscard]] inline std::size_t checked_mul(std::size_t a, std::size_t b, const char* label) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(label);
    }
    return a * b;
}

[[nodiscard]] inline std::size_t align_up(std::size_t value, std::size_t alignment,
                                          const char* label) {
    if (!is_power_of_two(alignment)) {
        throw std::invalid_argument(std::string(label) + " alignment must be a power of two");
    }
    const std::size_t mask = alignment - 1;
    if (value > std::numeric_limits<std::size_t>::max() - mask) {
        throw std::overflow_error(std::string(label) + " alignment overflow");
    }
    return (value + mask) & ~mask;
}

// Shared by the two Vision frontends; the "Vision " prefix is part of their error contract.
namespace vision {

[[nodiscard]] inline std::size_t checked_mul(std::size_t a, std::size_t b, const char* label) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(std::string("Vision ") + label + " overflows size_t");
    }
    return a * b;
}

[[nodiscard]] inline std::size_t checked_add(std::size_t a, std::size_t b, const char* label) {
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        throw std::overflow_error(std::string("Vision ") + label + " overflows size_t");
    }
    return a + b;
}

[[nodiscard]] inline std::size_t align_up(std::size_t value, std::size_t alignment,
                                          const char* label) {
    if (!is_power_of_two(alignment)) {
        throw std::invalid_argument(std::string("Vision ") + label +
                                    " alignment must be a power of two");
    }
    return checked_add(value, alignment - 1, label) & ~(alignment - 1);
}

} // namespace vision

namespace vision_control {

[[nodiscard]] inline std::size_t checked_mul(std::size_t left, std::size_t right,
                                             const char* label) {
    if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
        throw std::overflow_error(std::string("vision control ") + label + " exceeds size_t");
    }
    return left * right;
}

} // namespace vision_control

} // namespace ninfer::core
