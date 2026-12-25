#pragma once

#include "abi.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace arc {

// A worker core's logical coordinates. Logical coordinates skip harvested
// cores, so the workers fill the grid that queue::compute_grid_size returns.
// The fields have the same width on the host and the device, so a kernel can
// capture a core_coord or a core_range.
struct core_coord {
  std::uint32_t x;
  std::uint32_t y;

  friend bool operator==(const core_coord &, const core_coord &) = default;
};

namespace detail {
// Names a core in an error message, as "(x, y)".
inline std::string describe(const core_coord &core) {
  return "(" + std::to_string(core.x) + ", " + std::to_string(core.y) + ")";
}
} // namespace detail

// The logical cores from `start` to `end`, both corners included, like
// tt-metal's CoreRange. Device code names multicast destinations with it.
struct core_range {
  core_coord start;
  core_coord end;
};

inline bool contains(const core_range &r, std::uint32_t x, std::uint32_t y) {
  return r.start.x <= x && x <= r.end.x && r.start.y <= y && y <= r.end.y;
}

// The cores a kernel runs on, in the order that this_core().index follows. It
// is a std::vector, so a brace list of cores builds one, and it adds only a
// constructor from a core_range.
struct core_set : std::vector<core_coord> {
  using std::vector<core_coord>::vector;
  core_set() = default;

  // The cores of `range`, row by row with x varying fastest, as tt-metal
  // iterates a CoreRange.
  explicit core_set(const core_range &range) {
    if (range.end.x < range.start.x || range.end.y < range.start.y) {
      throw std::invalid_argument("core_set needs a core_range with start <= end in x and y");
    }
    for (auto y = range.start.y; y <= range.end.y; ++y) {
      for (auto x = range.start.x; x <= range.end.x; ++x) {
        push_back({x, y});
      }
    }
  }
};

namespace detail {
extern "C" const core_identity *arc_device_this_core();
} // namespace detail

// Returns the calling kernel's core_identity. Every core runs the same kernel
// with the same captures, so a kernel uses this to pick its share of the
// work. Device code only: host code that calls it fails to link.
inline core_identity this_core() { return *detail::arc_device_this_core(); }

} // namespace arc
