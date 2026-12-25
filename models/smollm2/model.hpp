#pragma once

// SmolLM2-135M constants and the page orders of DESIGN.md "Files" and
// "KV cache". The host and the kernels both use these, so the two sides
// cannot disagree on an index.

#include "ops.hpp"

#include <cstdint>

// ops.hpp defines hidden (576) and rms_norm_eps in this namespace.
namespace smollm2 {

inline constexpr std::uint32_t layers = 30;
inline constexpr std::uint32_t hidden_tiles = 18;
inline constexpr std::uint32_t intermediate_tiles = 48;
inline constexpr std::uint32_t kv_heads = 3;
inline constexpr std::uint32_t head_tiles = 2;
inline constexpr std::uint32_t qkv_tiles = 30;
inline constexpr std::uint32_t vocab = 49152;
inline constexpr std::uint32_t vocab_tiles = 1536;
inline constexpr std::uint32_t max_positions = 1024;
inline constexpr std::uint32_t position_tiles = 32;

inline constexpr std::uint32_t tile_elements = 32 * 32;
inline constexpr std::uint32_t tile_bytes = tile_elements * 2;

// Pages per file, in tiles except embed.bin, which has one token per page.
inline constexpr std::uint32_t wqkv_pages = layers * qkv_tiles * hidden_tiles;
inline constexpr std::uint32_t wo_pages = layers * hidden_tiles * hidden_tiles;
inline constexpr std::uint32_t wgu_pages = layers * intermediate_tiles * 2 * hidden_tiles;
inline constexpr std::uint32_t wd_pages = layers * hidden_tiles * intermediate_tiles;
inline constexpr std::uint32_t lm_head_pages = vocab_tiles * hidden_tiles;
inline constexpr std::uint32_t embed_pages = vocab;
inline constexpr std::uint32_t rope_pages = max_positions * 3;
inline constexpr std::uint32_t ones_pages = 1;
inline constexpr std::uint32_t cache_pages = layers * kv_heads * head_tiles * position_tiles;

constexpr std::uint32_t wqkv_page(std::uint32_t l, std::uint32_t n, std::uint32_t k) {
  return (l * qkv_tiles + n) * hidden_tiles + k;
}
constexpr std::uint32_t wo_page(std::uint32_t l, std::uint32_t n, std::uint32_t k) {
  return (l * hidden_tiles + n) * hidden_tiles + k;
}
constexpr std::uint32_t wgu_page(std::uint32_t l, std::uint32_t j, std::uint32_t w,
                                 std::uint32_t k) {
  return ((l * intermediate_tiles + j) * 2 + w) * hidden_tiles + k;
}
constexpr std::uint32_t wd_page(std::uint32_t l, std::uint32_t n, std::uint32_t k) {
  return (l * hidden_tiles + n) * intermediate_tiles + k;
}
constexpr std::uint32_t lm_head_page(std::uint32_t n, std::uint32_t k) {
  return n * hidden_tiles + k;
}
constexpr std::uint32_t rope_page(std::uint32_t p, std::uint32_t j) { return p * 3 + j; }

// K is stored transposed: per (l, g), tiles [dt][st] of the 64 x P matrix.
constexpr std::uint32_t k_cache_page(std::uint32_t l, std::uint32_t g, std::uint32_t dt,
                                     std::uint32_t st) {
  return ((l * kv_heads + g) * head_tiles + dt) * position_tiles + st;
}
// V: per (l, g), tiles [st][dt] of the P x 64 matrix.
constexpr std::uint32_t v_cache_page(std::uint32_t l, std::uint32_t g, std::uint32_t st,
                                     std::uint32_t dt) {
  return ((l * kv_heads + g) * position_tiles + st) * head_tiles + dt;
}

// Index of element (row, col) inside one tile: four 16x16 faces (top-left,
// top-right, bottom-left, bottom-right), each row-major.
constexpr std::uint32_t tile_index(std::uint32_t row, std::uint32_t col) {
  return (row / 16 * 2 + col / 16) * 256 + row % 16 * 16 + col % 16;
}

// The word of row 0 that holds columns 2w and 2w + 1, for w = 0..15. Row 0
// is the first row of faces 0 and 1, eight words each.
constexpr std::uint32_t row0_word(std::uint32_t w) { return w < 8 ? w : 128 + w - 8; }

// Orders bf16 bit patterns as their values: bf16 is sign-magnitude, so a set
// sign bit negates the magnitude. +0 and -0 compare equal. NaN would compare
// above infinity; logits are never NaN.
constexpr std::int32_t bf16_order_key(std::uint32_t bits) {
  const auto magnitude = static_cast<std::int32_t>(bits & 0x7fff);
  return (bits & 0x8000) != 0 ? -magnitude : magnitude;
}

} // namespace smollm2
