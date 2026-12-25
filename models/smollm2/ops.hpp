#pragma once

// Device op helpers for the SmolLM2-135M decode megakernel, on ARC's compute
// and data-movement APIs.
//
// Compute helpers run inside a tile_regs_acquire section and name DST tiles of
// the current half (0 to 7). SFPU helpers need no live arc::sfpu::vfloat when
// called, and run on the math TRISC only, as every SFPU operation does.
// Data-movement helpers use integer arithmetic only: the data-movement RISCs
// are rv32im and have no FPU.
//
// Every activation is a row vector (DESIGN.md, "Tiles and row vectors"): only
// row 0 of each tile matters. The helpers keep rows independent, so rows 1-31
// may hold anything.
//
// The helpers work with either arc::dst_accumulation. With bfloat16 DST an
// SFPU store truncates to bf16, so SFPU code that wants the nearest bf16
// rounds first (detail::round_to_bf16). With float32 DST the store keeps
// float32 and pack_tile rounds; the extra rounding then changes nothing.
// Float32 DST holds 4 tiles per section, so callers must pass DST indices 0
// to 3 there.

#include <arc/arc.hpp>
#include <cstdint>

namespace smollm2 {

using bf16 = arc::bfloat16;
using cb_t = arc::circular_buffer<bf16>;

inline constexpr std::uint32_t hidden = 576;
inline constexpr float rms_norm_eps = 1e-5f;

// ---------------------------------------------------------------------------
// Data movement.

// Index of element (0, column) in a tile: row 0 spans face 0 and face 1.
constexpr std::uint32_t row0_index(std::uint32_t column) {
  return column < 16 ? column : 256 + column - 16;
}

// Writes `value` into columns [0, columns) of row 0 of `page`, and 0 into the
// rest of row 0. Leaves rows 1-31 as they were.
inline void write_row0(bf16 *page, bf16 value, std::uint32_t columns = 32) {
  for (std::uint32_t c = 0; c < 32; ++c) {
    page[row0_index(c)] = c < columns ? value : bf16{0};
  }
}

// Produces one page of `mask` whose row 0 is 1.0 in columns 0 to pos % 32 and
// 0 after: the causal mask for the last score tile at position `pos`.
inline void write_causal_mask(const cb_t &mask, std::uint32_t pos) {
  arc::cb_reserve_back(mask, 1);
  write_row0(arc::get_write_ptr(mask), 0x3f80, pos % 32 + 1);
  arc::cb_push_back(mask, 1);
}

// ---------------------------------------------------------------------------
// Compute: FPU sequences. Each needs the named init current and the named
// pages received (cb_wait_front) by the caller, and pops nothing.

// Reserves one page of `cb`, packs DST tile `dst` into it, and pushes it.
// Call after tile_regs_wait. Packing a tile does not clear it, so a tile can
// go to several buffers.
inline void pack_to(std::uint32_t dst, const cb_t &cb) {
  arc::cb_reserve_back(cb, 1);
  arc::pack_tile(dst, cb);
  arc::cb_push_back(cb, 1);
}

// Adds a_k x b_(first_b + k * stride_b) for k in [0, count) to DST tile `dst`,
// with a_k the tile first_a + k past the front of `a`. Needs matmul_init(a, b).
// The running sum stays in bf16, so the result can be several bf16 ulps of its
// magnitude off: attention scores near 7 come out up to 0.06 off after 2
// tiles, and an 18-tile row about 1.5% of its RMS.
inline void matmul_row(const cb_t &a, std::uint32_t first_a, const cb_t &b, std::uint32_t first_b,
                       std::uint32_t stride_b, std::uint32_t count, std::uint32_t dst) {
  for (std::uint32_t k = 0; k < count; ++k) {
    arc::matmul_tiles(a, b, first_a + k, first_b + k * stride_b, dst);
  }
}

// Adds the sum of row 0 of tiles [first, first + count) of `in` to every
// column of row 0 of DST tile `dst`, by matmul with the all-ones tile at the
// front of `ones`. Needs matmul_init(in, ones).
inline void row_sum(const cb_t &in, std::uint32_t first, std::uint32_t count, const cb_t &ones,
                    std::uint32_t dst) {
  matmul_row(in, first, ones, 0, 0, count, dst);
}

// Adds tile `tile` of `x` to DST tile `dst`, as x * 1.0 (mul_tiles
// accumulates). Use it for the residual after a matmul into `dst`. Calls
// mul_init(x, ones), so call matmul_init again before the next matmul.
inline void add_residual(const cb_t &x, std::uint32_t tile, const cb_t &ones, std::uint32_t dst) {
  arc::mul_init(x, ones);
  arc::mul_tiles(x, ones, tile, 0, dst);
}

// RoPE on one head: tiles t, t + 1 of `qk`, and the position's cos, -sin, sin
// tiles at rope_first, + 1, + 2 of `rope`. Writes
//   DST dst     = t0 * cos + t1 * (-sin)
//   DST dst + 1 = t1 * cos + t0 * sin
// as two accumulating mul_tiles each. Needs mul_init(qk, rope) and both DST
// tiles zero (fresh from tile_regs_acquire).
inline void rope_head(const cb_t &qk, std::uint32_t t, const cb_t &rope, std::uint32_t rope_first,
                      std::uint32_t dst) {
  arc::mul_tiles(qk, rope, t, rope_first, dst);
  arc::mul_tiles(qk, rope, t + 1, rope_first + 1, dst);
  arc::mul_tiles(qk, rope, t + 1, rope_first, dst + 1);
  arc::mul_tiles(qk, rope, t, rope_first + 2, dst + 1);
}

// ---------------------------------------------------------------------------
// Compute: SFPU recipes on DST tiles.
//
// Each SFPU helper computes tile row 0 by default, which is all a row vector
// holds, or every row with tile_rows::all. An SFPU row (one dst_reg row) is
// 32 lanes: tile rows 4k to 4k + 3 at the even or the odd columns of one
// face. Tile row 0 therefore lies in SFPU rows 0 (even columns) and 1 (odd
// columns) of faces 0 and 1, 4 of a tile's 32 SFPU rows, as the sfpu_layout
// case in test/test_smollm2_ops.cpp shows on hardware. The row-0 path also
// computes tile rows 1 to 3.

enum struct tile_rows {
  first, // tile row 0 (and rows 1 to 3)
  all,
};

namespace detail {
// Calls row(a_row, b_row, c_row) for each SFPU row of DST tiles a, b, and c
// that `which` covers, as dst_reg indices.
template <typename Row>
void for_each_row(std::uint32_t a, std::uint32_t b, std::uint32_t c, tile_rows which, Row row) {
  const bool all = which == tile_rows::all;
  std::uint32_t face = 0;
  arc::sfpu::for_each_face(
      a, b, c, [&](std::uint32_t a_row, std::uint32_t b_row, std::uint32_t c_row) noexcept {
        if (all || face < 2) {
          const std::uint32_t rows = all ? arc::sfpu::rows_per_face : 2;
          for (std::uint32_t i = 0; i < rows; ++i) {
            row(a_row + i, b_row + i, c_row + i);
          }
        }
        ++face;
      });
}

// x rounded to the nearest bf16, which a store then keeps exactly: Veltkamp's
// split with 2^16 + 1 leaves the high 8 significant bits of fp32's 24.
// SFPSTORE alone truncates. Needs |x| below 5e33, where x * 65537 stays
// finite. Ties do not matter here.
inline arc::sfpu::vfloat round_to_bf16(const arc::sfpu::vfloat &x) noexcept {
  const arc::sfpu::vfloat c = x * 65537.0f;
  return c - (c - x);
}
} // namespace detail

// DST tile `x` *= DST tile `y`, elementwise, truncated to bf16. Use it for
// the attention mask, where y is 0 or 1 and the product is exact. It does not
// round, because unmasked e can exceed what round_to_bf16 handles.
inline void multiply(std::uint32_t x, std::uint32_t y, tile_rows which = tile_rows::first) {
  using arc::sfpu::dst_reg;
  using arc::sfpu::vfloat;
  detail::for_each_row(x, y, x, which,
                       [](std::uint32_t x_row, std::uint32_t y_row, std::uint32_t) noexcept {
                         const vfloat a = dst_reg[x_row];
                         dst_reg[x_row] = a * vfloat(dst_reg[y_row]);
                       });
}

} // namespace smollm2
