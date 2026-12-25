#pragma once

// Host code shared by the ports of tt-metal's programming examples. Each
// port's kernels and the order of its host steps follow upstream's.

#include <arc/arc.hpp>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <print>
#include <span>
#include <string_view>
#include <vector>

namespace example {

// Rounds to nearest, ties to even, as tt-metal's bfloat16(float) does. The
// inputs here are finite, so NaN needs no special case.
inline arc::bfloat16 to_bfloat16(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  const std::uint32_t rounding = 0x7fff + ((bits >> 16) & 1);
  return static_cast<arc::bfloat16>((bits + rounding) >> 16);
}

inline float to_float(arc::bfloat16 value) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16);
}

constexpr std::size_t elements_per_tile = 32 * 32;

// An interleaved DRAM buffer of `element_count` bfloat16 values in pages of
// one 32x32 tile.
inline arc::buffer_config dram_tiles(std::size_t element_count) {
  return {
      .element_count = element_count,
      .page_element_count = elements_per_tile,
      .location = arc::address_space::dram,
      .layout = arc::layout::interleaved,
  };
}

// Copies NaN to every element of `buffer` and returns the host vector, which
// the caller then downloads into. An element the kernels do not write fails
// the check, whatever an earlier run left in DRAM. q.copy reads the vector
// asynchronously, so it must outlive the queue's work.
inline std::vector<arc::bfloat16> nan_filled(arc::queue &q, arc::buffer<arc::bfloat16> &buffer) {
  std::vector<arc::bfloat16> values(buffer.size(), 0xffff);
  q.copy(std::span<const arc::bfloat16>(values), buffer);
  return values;
}

// Checks each element of `result` against expected(i) to within `eps`,
// prints each mismatch and the verdict for `test`, and returns the exit
// code.
template <typename Expected>
int check_close(std::string_view test, const std::vector<arc::bfloat16> &result, float eps,
                Expected expected) {
  bool pass = true;
  for (std::size_t i = 0; i < result.size(); ++i) {
    const float want = expected(i);
    const float actual = to_float(result[i]);
    // Written so that a NaN fails.
    if (!(std::abs(want - actual) <= eps)) {
      std::println(stderr, "Result mismatch at index {}: expected {}, got {}", i, want, actual);
      pass = false;
    }
  }
  std::println("{} test {}!", test, pass ? "passed" : "failed");
  return pass ? EXIT_SUCCESS : EXIT_FAILURE;
}

// The matmul ports' report: the output size, the PCC against the golden
// output, and the verdict for `test`. Returns the exit code. The PCC is NaN
// if any element is NaN, and NaN fails the check.
inline int check_pcc(std::string_view test, std::size_t size, float pearson, float threshold) {
  std::println("Output vector of size {}", size);
  std::println("ARC vs golden -- PCC = {}", pearson);
  const bool pass = pearson > threshold;
  std::println("{} test {}!", test, pass ? "passed" : "failed");
  return pass ? EXIT_SUCCESS : EXIT_FAILURE;
}

} // namespace example
