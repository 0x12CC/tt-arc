#pragma once

#include <cstdint>
#include <type_traits>

// Tile formats for circular buffers. Device code includes this header, so it
// holds only constants and plain types.

namespace arc {

// The format of the 32x32 tile in each page of a circular buffer, which
// compute operations unpack and pack. Numbered as tt-metal's DataFormat.
//
// float16_b is bfloat16: 1024 two-byte values, 2048 bytes. bfp8_b is
// block float with 8-bit shared exponents (tt-metal's Bfp8_b): 1088 bytes,
// see bfp8_b_tile. Compute operations unpack either format, and pack only
// float16_b.
enum struct data_format : std::uint32_t {
  float16_b = 5,
  bfp8_b = 6,
};

// One 32x32 tile in Bfp8_b, laid out as tt-metal's pack_as_bfp8_tiles writes
// it: 64 shared exponents, then 1024 one-byte values. The exponents come one
// per 16-value row of a face, faces in order (top-left, top-right,
// bottom-left, bottom-right) and rows in order within each face. The values
// follow in the same face and row order, each a sign bit over a 7-bit
// magnitude m, for (-1)^sign * m * 2^(exponent - 127 - 6). bfp8.hpp converts
// floats to and from this layout.
//
// A buffer or circular buffer of bfp8_b_tile holds one tile per element, and
// a circular buffer of them defaults to data_format::bfp8_b.
struct bfp8_b_tile {
  static constexpr std::uint32_t exponent_bytes = 64;
  static constexpr std::uint32_t value_bytes = 1024;
  std::uint8_t bytes[exponent_bytes + value_bytes];
};
static_assert(sizeof(bfp8_b_tile) == 1088);

// The bytes of one tile in `format`.
constexpr std::uint32_t tile_bytes(data_format format) {
  return format == data_format::bfp8_b ? sizeof(bfp8_b_tile) : 2 * 32 * 32;
}

namespace detail {
// A circular buffer descriptor's format when its pages hold no tile format
// that compute operations accept (tt-metal's DataFormat::Invalid).
inline constexpr std::uint32_t no_data_format = 0xff;

// The format a circular_buffer<DataT> has when its config names none: bfp8_b
// for bfp8_b_tile, float16_b for any 2-byte type (arc::bfloat16 is
// std::uint16_t, so a 2-byte integer type gets it too), and none otherwise.
template <typename DataT> constexpr std::uint32_t default_format() {
  if constexpr (std::is_same_v<DataT, bfp8_b_tile>) {
    return static_cast<std::uint32_t>(data_format::bfp8_b);
  } else if constexpr (sizeof(DataT) == 2) {
    return static_cast<std::uint32_t>(data_format::float16_b);
  } else {
    return no_data_format;
  }
}
} // namespace detail

} // namespace arc
