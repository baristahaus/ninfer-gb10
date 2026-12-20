#pragma once

#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::test {

// Throw on failure; the message is the test's own.
inline void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

inline void require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

inline void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

inline void expect(bool condition, const char* message) { require(condition, message); }

inline void expect(bool condition, std::string_view message) { require(condition, message); }

// Return 0 on success and 1 on failure, reporting the failed assertion once.
inline int check(bool condition, const char* message) {
    if (condition) return 0;
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

inline int check(bool condition, std::string_view message) {
    if (condition) return 0;
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

inline int check(bool condition, const std::string& message) {
    if (condition) return 0;
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

inline int fail(const char* message) {
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

inline int fail(std::string_view message) {
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

// Require the callable to throw Exception; any other exception propagates.
template <class Exception = std::invalid_argument, class Function>
void rejects(Function&& function, std::string_view message = "invalid input accepted") {
    try {
        function();
    } catch (const Exception&) { return; }
    throw std::runtime_error(std::string(message));
}

} // namespace ninfer::test
