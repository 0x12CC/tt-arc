#pragma once

// Catch2 for the device test suites.
//
// arc++ compiles a test source once for the host and once for each device
// pass, and a suite's kernels live inside its test cases. The host build uses
// Catch2. The device passes do not link Catch2, so in them each TEST_CASE is a
// plain function and each check only evaluates its expression:
//
// - A [[gnu::used]] pointer to the function makes Clang emit the body, so
//   every kernel that the body creates reaches the device catalogue. Without
//   it, the host's capture-schema check fails for each kernel the catalogue
//   lacks. Marking the function itself [[gnu::used]] also keeps the kernels,
//   but Clang then emits them in another order, which moves them within the
//   device images. Through a pointer, Clang emits them in the order that a
//   table of pointers to plain test functions gives.
// - A check evaluates its expression instead of dropping it, because the
//   expression can create a kernel, as in REQUIRE_THROWS_MATCHES(q.submit(...)).
//
// The plugin keeps only the kernels from a device pass, so none of this code
// reaches a device image.

#ifdef ARC_COMPILING_DEVICE

#define ARC_CATCH_CONCAT_(a, b) a##b
#define ARC_CATCH_CONCAT(a, b) ARC_CATCH_CONCAT_(a, b)

#define ARC_CATCH_TEST_CASE(function)                                                              \
  static void function();                                                                          \
  [[gnu::used]] static void (*const ARC_CATCH_CONCAT(function, _root))() = function;               \
  static void function()
#define TEST_CASE(...) ARC_CATCH_TEST_CASE(ARC_CATCH_CONCAT(arc_test_case_, __COUNTER__))

#define REQUIRE(...) static_cast<void>(__VA_ARGS__)
#define CHECK(...) static_cast<void>(__VA_ARGS__)
#define CHECK_FALSE(...) static_cast<void>(__VA_ARGS__)
#define REQUIRE_THROWS_MATCHES(expression, exception, matcher) static_cast<void>(expression)
#define CHECK_THROWS_MATCHES(expression, exception, matcher) static_cast<void>(expression)
#define REQUIRE_NOTHROW(...) static_cast<void>(__VA_ARGS__)
#define FAIL(...) static_cast<void>(0)
#define FAIL_CHECK(...) static_cast<void>(0)
#define INFO(...) static_cast<void>(0)

#else

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <string>
#include <string_view>

namespace arc_test {

// Matches an exception whose what() contains `text`.
inline auto message_contains(std::string_view text) {
  return Catch::Matchers::MessageMatches(Catch::Matchers::ContainsSubstring(std::string(text)));
}

} // namespace arc_test

#endif
