#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "data_format.hpp"

// Host conversion between floats and Bfp8_b tiles, bit for bit as tt-metal's
// pack_as_bfp8_tiles does with tiled input and convert_bfp_to_u32 does per
// value (tt_metal/impl/data_format/blockfloat_common.cpp). The values are
// in tiled order: 1024 per tile, as four 16x16 faces (top-left, top-right,
// bottom-left, bottom-right), each row-major.

namespace arc {

namespace detail {
// Each row of 16 values shares one exponent.
inline constexpr std::size_t bfp8_row_values =
    bfp8_b_tile::value_bytes / bfp8_b_tile::exponent_bytes;
inline constexpr std::size_t bfp8_tile_values = bfp8_b_tile::value_bytes;

// One float's 8-bit Bfp8_b value against its row's shared exponent
// (convert_u32_to_bfp<Bfp8_b, false> with is_exp_a = false). The significand,
// hidden bit included, shifts right to the shared exponent, then rounds to 7
// bits, to nearest with ties to even, from the bits left after that shift.
// Zero and denormals become 0, and a zero magnitude drops its sign.
constexpr std::uint8_t bfp8_b_value(std::uint32_t bits, std::uint32_t shared_exponent) {
  const std::uint32_t exponent = (bits >> 23) & 0xff;
  if (exponent == 0) {
    return 0;
  }
  std::uint32_t significand = (1u << 23) | (bits & 0x7fffff);
  const std::uint32_t shift = shared_exponent - exponent;
  significand = shift >= 32 ? 0 : significand >> shift;
  const std::uint32_t round_bits = significand & 0x1ffff;
  significand >>= 17;
  if (round_bits > 0x10000 || (round_bits == 0x10000 && (significand & 1) != 0)) {
    ++significand;
  }
  significand = significand < 0x7f ? significand : 0x7f;
  const std::uint32_t sign = significand == 0 ? 0 : bits >> 31;
  return static_cast<std::uint8_t>(sign << 7 | significand);
}

// The float bits of an 8-bit Bfp8_b value (convert_bfp_to_u32 for Bfp8_b):
// the magnitude normalizes to a hidden bit, lowering the exponent. A result
// below the smallest normal float becomes zero, which tt-metal leaves
// undefined.
constexpr std::uint32_t bfp8_b_float_bits(std::uint8_t value, std::uint32_t shared_exponent) {
  std::uint32_t magnitude = value & 0x7fu;
  if (magnitude == 0) {
    return 0;
  }
  std::uint32_t exponent = shared_exponent;
  while ((magnitude & 0x40) == 0) {
    magnitude <<= 1;
    if (exponent <= 1) {
      return 0;
    }
    --exponent;
  }
  return std::uint32_t{value} >> 7 << 31 | exponent << 23 | (magnitude & 0x3f) << 17;
}

template <typename Bits>
std::vector<bfp8_b_tile> to_bfp8_b_tiles(std::size_t count, const Bits &float_bits) {
  if (count % bfp8_tile_values != 0) {
    throw std::invalid_argument("Bfp8_b conversion takes whole 32x32 tiles of 1024 values");
  }
  std::vector<bfp8_b_tile> tiles(count / bfp8_tile_values);
  for (std::size_t tile = 0; tile < tiles.size(); ++tile) {
    auto &bytes = tiles[tile].bytes;
    // 16 rows per face, faces in order.
    for (std::size_t row = 0; row < bfp8_b_tile::exponent_bytes; ++row) {
      const auto first = tile * bfp8_tile_values + row * bfp8_row_values;
      std::uint32_t shared_exponent = 0;
      for (std::size_t i = 0; i < bfp8_row_values; ++i) {
        shared_exponent = std::max(shared_exponent, (float_bits(first + i) >> 23) & 0xff);
      }
      bytes[row] = static_cast<std::uint8_t>(shared_exponent);
      for (std::size_t i = 0; i < bfp8_row_values; ++i) {
        bytes[bfp8_b_tile::exponent_bytes + row * bfp8_row_values + i] =
            bfp8_b_value(float_bits(first + i), shared_exponent);
      }
    }
  }
  return tiles;
}
} // namespace detail

// Converts tiled floats to Bfp8_b tiles. Each row of 16 values in a face
// shares the largest exponent among them, so a value much smaller than its
// row's largest loses its low bits or becomes zero.
inline std::vector<bfp8_b_tile> to_bfp8_b_tiles(std::span<const float> tiled) {
  return detail::to_bfp8_b_tiles(
      tiled.size(), [&](std::size_t i) { return std::bit_cast<std::uint32_t>(tiled[i]); });
}

// The same for tiled bfloat16 values, given by their bits as arc::bfloat16
// holds them.
inline std::vector<bfp8_b_tile> to_bfp8_b_tiles(std::span<const std::uint16_t> tiled) {
  return detail::to_bfp8_b_tiles(tiled.size(),
                                 [&](std::size_t i) { return std::uint32_t{tiled[i]} << 16; });
}

// The tiled floats that Bfp8_b tiles hold. Each is exact in bfloat16, so it is
// also what the unpacker writes into a source register.
inline std::vector<float> from_bfp8_b_tiles(std::span<const bfp8_b_tile> tiles) {
  std::vector<float> values(tiles.size() * detail::bfp8_tile_values);
  for (std::size_t tile = 0; tile < tiles.size(); ++tile) {
    const auto &bytes = tiles[tile].bytes;
    for (std::size_t i = 0; i < detail::bfp8_tile_values; ++i) {
      values[tile * detail::bfp8_tile_values + i] = std::bit_cast<float>(detail::bfp8_b_float_bits(
          bytes[bfp8_b_tile::exponent_bytes + i], bytes[i / detail::bfp8_row_values]));
    }
  }
  return values;
}

} // namespace arc
