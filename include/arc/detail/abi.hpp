#pragma once

#include <cstdint>

// Types that host code, kernels, ARC's device support, and arc++ share. Device
// support and arc++ include this header freestanding, through
// src/compiler/blackhole_target.hpp, so it holds only plain types.

namespace arc {

// Where a kernel runs: its core's position in the kernel's core_set, the size
// of that set, and the core's logical coordinates. The launch packet carries
// it, and arc::this_core returns it.
struct core_identity {
  std::uint32_t index;
  std::uint32_t count;
  std::uint32_t x;
  std::uint32_t y;
};

// What DST holds, as tt-metal's ComputeConfig::fp32_dest_acc_en.
//
// With bfloat16, the default, DST holds bfloat16: matmul_tiles and mul_tiles
// narrow their running sum to bfloat16 at every step, and an SFPU store
// truncates to bfloat16. Each half of DST holds 8 tiles.
//
// With float32, DST holds float32: the FPU accumulates in float32, an SFPU
// store keeps its float32 value, and pack_tile rounds each value to bfloat16
// once, to nearest with ties away from zero. Each half of DST holds 4 tiles,
// so DST tile indices run from 0 to 3, and a larger one fails the launch.
enum struct dst_accumulation : std::uint32_t {
  bfloat16 = 0,
  float32 = 1,
};

namespace detail {
// Which processors run a kernel. A data-movement kernel runs on one of BRISC
// and NCRISC. A compute kernel runs on all three TRISCs.
enum kernel_kind : std::uint32_t {
  kernel_data_movement = 0,
  kernel_compute = 1,
};

// FPU elementwise operations on two tiles.
enum binary_operation : std::uint32_t {
  binary_add = 0,
  binary_subtract = 1,
  binary_multiply = 2,
};
} // namespace detail

} // namespace arc
