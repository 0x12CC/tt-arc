#pragma once

// Host helpers for the matmul ports, after tt-metal's bfloat16,
// tilize_utils, work_split, and matmul_common/bmm_op.hpp.

#include "example.hpp"

#include <algorithm>
#include <arc/arc.hpp>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

namespace matmul_host {

using example::to_bfloat16;
using example::to_float;

constexpr std::size_t tile_dim = 32;
constexpr std::size_t face_dim = 16;
constexpr std::size_t tile_elements = tile_dim * tile_dim;

// Where row-major element (row, col) of a matrix with `cols` columns goes in
// tiled order: tiles in row-major order, each tile as four 16x16 faces
// (top-left, top-right, bottom-left, bottom-right), each face row-major.
// tt-metal's tilize_nfaces uses the same order.
inline std::size_t tiled_index(std::size_t row, std::size_t col, std::size_t cols) {
  const auto tile = row / tile_dim * (cols / tile_dim) + col / tile_dim;
  const auto face = row % tile_dim / face_dim * 2 + col % tile_dim / face_dim;
  return tile * tile_elements + face * face_dim * face_dim + row % face_dim * face_dim +
         col % face_dim;
}

// tt-metal's tilize_nfaces and untilize_nfaces for a rows x cols matrix.
inline std::vector<arc::bfloat16> tilize(const std::vector<arc::bfloat16> &row_major,
                                         std::size_t rows, std::size_t cols) {
  std::vector<arc::bfloat16> tiled(row_major.size());
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t c = 0; c < cols; ++c) {
      tiled[tiled_index(r, c, cols)] = row_major[r * cols + c];
    }
  }
  return tiled;
}

inline std::vector<arc::bfloat16> untilize(const std::vector<arc::bfloat16> &tiled,
                                           std::size_t rows, std::size_t cols) {
  std::vector<arc::bfloat16> row_major(tiled.size());
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t c = 0; c < cols; ++c) {
      row_major[r * cols + c] = tiled[tiled_index(r, c, cols)];
    }
  }
  return row_major;
}

// C = A x B for row-major A (m x k) and B (k x n), accumulated in float in k
// order and rounded once to bfloat16, as the examples' golden_matmul does.
inline std::vector<arc::bfloat16> golden_matmul(const std::vector<arc::bfloat16> &a,
                                                const std::vector<arc::bfloat16> &b, std::size_t m,
                                                std::size_t n, std::size_t k) {
  std::vector<arc::bfloat16> c(m * n);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      float sum = 0;
      for (std::size_t x = 0; x < k; ++x) {
        sum += to_float(a[i * k + x]) * to_float(b[x * n + j]);
      }
      c[i * n + j] = to_bfloat16(sum);
    }
  }
  return c;
}

// C = A x B in double for row-major A (m x k) and B (k x n), B of bfloat16 or
// float: the reference that an output's error in bfloat16 steps is measured
// against.
template <typename B>
std::vector<double> exact_matmul(const std::vector<arc::bfloat16> &a, const std::vector<B> &b,
                                 std::size_t m, std::size_t n, std::size_t k) {
  std::vector<double> c(m * n, 0.0);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t x = 0; x < k; ++x) {
      const double a_ix = to_float(a[i * k + x]);
      for (std::size_t j = 0; j < n; ++j) {
        if constexpr (std::is_same_v<B, float>) {
          c[i * n + j] += a_ix * b[x * n + j];
        } else {
          c[i * n + j] += a_ix * to_float(b[x * n + j]);
        }
      }
    }
  }
  return c;
}

// Pearson correlation coefficient of two equal-length vectors, computed in
// float as bmm_op.hpp's check_bfloat16_vector_pcc does. NaN in either vector
// gives NaN.
inline float pcc(const std::vector<arc::bfloat16> &x, const std::vector<arc::bfloat16> &y) {
  const auto count = static_cast<float>(x.size());
  float x_mean = 0;
  float y_mean = 0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    x_mean += to_float(x[i]);
    y_mean += to_float(y[i]);
  }
  x_mean /= count;
  y_mean /= count;
  float covariance = 0;
  float x_variance = 0;
  float y_variance = 0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    const float dx = to_float(x[i]) - x_mean;
    const float dy = to_float(y[i]) - y_mean;
    covariance += dx * dy;
    x_variance += dx * dx;
    y_variance += dy * dy;
  }
  covariance /= count;
  x_variance /= count;
  y_variance /= count;
  return covariance / (std::sqrt(x_variance) * std::sqrt(y_variance));
}

// tt-metal's num_cores_to_corerangeset with row_wise = false: `count` cores in
// column-major order from `start`, as up to three rectangles.
inline std::vector<arc::core_range> column_ranges(arc::core_coord start, std::uint32_t count,
                                                  arc::core_coord grid) {
  std::vector<arc::core_range> ranges;
  auto left = count;
  auto at = start;
  if (at.y != 0 && left > grid.y - at.y) {
    ranges.push_back({at, {at.x, grid.y - 1}});
    left -= grid.y - at.y;
    at = {at.x + 1, 0};
  }
  if (left > grid.y) {
    const auto columns = left / grid.y;
    ranges.push_back({at, {at.x + columns - 1, grid.y - 1}});
    left -= columns * grid.y;
    at = {at.x + columns, 0};
  }
  if (left > 0) {
    ranges.push_back({at, {at.x, at.y + left - 1}});
  }
  return ranges;
}

// The cores that tt-metal's split_work_to_cores(grid, units) uses, in the
// order the matmul examples hand out work: core group 1's ranges, then core
// group 2's, each range row by row as tt-metal iterates a CoreRange. Group 1's
// cores take one more unit than group 2's, so core i of the result takes the
// same units as in tt-metal when the first `units % size` cores take one
// extra.
inline arc::core_set split_work_cores(arc::core_coord grid, std::size_t units) {
  const auto max_cores = grid.x * grid.y;
  if (units == 0) {
    return {};
  }
  // At most max_cores, so it fits a coordinate.
  const auto target = static_cast<std::uint32_t>(std::min<std::size_t>(units, max_cores));
  const auto extra = static_cast<std::uint32_t>(units % target);
  std::vector<arc::core_range> ranges;
  if (extra == 0) {
    ranges = units >= max_cores ? decltype(ranges){{{0, 0}, {grid.x - 1, grid.y - 1}}}
                                : column_ranges({0, 0}, target, grid);
  } else {
    // units > max_cores here, so every core takes part.
    ranges = column_ranges({0, 0}, extra, grid);
    const auto last = ranges.back().end;
    const arc::core_coord next =
        last.y != grid.y - 1 ? arc::core_coord{last.x, last.y + 1} : arc::core_coord{last.x + 1, 0};
    const auto group_2 = column_ranges(next, target - extra, grid);
    ranges.insert(ranges.end(), group_2.begin(), group_2.end());
  }
  arc::core_set cores;
  for (const auto &range : ranges) {
    const arc::core_set range_cores(range);
    cores.insert(cores.end(), range_cores.begin(), range_cores.end());
  }
  return cores;
}

struct tile_range {
  std::uint32_t begin;
  std::uint32_t end;
};

// The output tiles [begin, end) that core `me` computes. The first
// `tiles % me.count` cores take one extra tile, as tt-metal's core group 1
// does.
inline tile_range output_tiles(std::uint32_t tiles, const arc::core_identity &me) {
  const std::uint32_t base = tiles / me.count, extra = tiles % me.count;
  const std::uint32_t begin = me.index * base + std::min(me.index, extra);
  return {begin, begin + base + (me.index < extra ? 1 : 0)};
}

// The prime factors of n in ascending order, with repeats.
inline std::vector<std::uint32_t> prime_factors(std::uint32_t n) {
  std::vector<std::uint32_t> factors;
  for (std::uint32_t i = 2; i * i <= n;) {
    if (n % i == 0) {
      n /= i;
      factors.push_back(i);
    } else {
      ++i;
    }
  }
  if (n > 1) {
    factors.push_back(n);
  }
  return factors;
}

// bmm_op.hpp's get_possible_products: the distinct products of nonempty
// subsets of `factors`, ascending, or {1} for no factors.
inline std::vector<std::uint32_t> possible_products(const std::vector<std::uint32_t> &factors) {
  if (factors.empty()) {
    return {1};
  }
  std::vector<std::uint32_t> products;
  for (const auto factor : factors) {
    std::vector<std::uint32_t> added;
    if (std::find(products.begin(), products.end(), factor) == products.end()) {
      added.push_back(factor);
    }
    for (const auto product : products) {
      if (std::find(products.begin(), products.end(), factor * product) == products.end()) {
        added.push_back(factor * product);
      }
    }
    products.insert(products.end(), added.begin(), added.end());
  }
  std::sort(products.begin(), products.end());
  return products;
}

// bmm_op.hpp's get_maximum_block_dim: the largest other block dimension that
// keeps the in0, in1, and output buffers within 400 tiles.
inline std::uint32_t maximum_block_dim(std::int32_t block_dim, std::int32_t in0_block_w) {
  const std::int32_t other = (400 - 2 * in0_block_w * block_dim) / (2 * in0_block_w + block_dim);
  return other > 0 ? static_cast<std::uint32_t>(other) : 0;
}

// Each core's share of the output, in tiles, and the subblock that one DST
// acquire computes. All zero if no blocking fits the grid.
struct matmul_blocking {
  std::uint32_t per_core_M = 0;
  std::uint32_t per_core_N = 0;
  std::uint32_t out_subblock_h = 0;
  std::uint32_t out_subblock_w = 0;

  bool operator==(const matmul_blocking &) const = default;
};

// bmm_op.hpp's get_large_matmul_params, which matmul_multicore_reuse and
// matmul_multicore_reuse_mcast use to block an Mt x Nt tile output over a
// num_cores_x x num_cores_y grid.
inline matmul_blocking get_large_matmul_params(std::uint32_t Mt, std::uint32_t Nt,
                                               std::uint32_t num_cores_y, std::uint32_t num_cores_x,
                                               std::uint32_t in0_block_w) {
  // The first subblock shape that divides the block. Each fits in one half
  // of DST, eight bfloat16 tiles.
  constexpr std::array<std::pair<std::uint32_t, std::uint32_t>, 20> subblock_hw_choices{{
      {4, 2}, {2, 4}, {8, 1}, {1, 8}, {7, 1}, {1, 7}, {3, 2}, {2, 3}, {6, 1}, {1, 6},
      {5, 1}, {1, 5}, {2, 2}, {4, 1}, {1, 4}, {3, 1}, {1, 3}, {2, 1}, {1, 2}, {1, 1},
  }};
  const auto with_subblock = [&](std::uint32_t Mpc, std::uint32_t Npc) {
    for (const auto &[h, w] : subblock_hw_choices) {
      if (Mpc % h == 0 && Npc % w == 0) {
        return matmul_blocking{Mpc, Npc, h, w};
      }
    }
    return matmul_blocking{};
  };
  const auto fits = [&](std::uint32_t Mpc, std::uint32_t Npc) {
    return Mt / Mpc <= num_cores_y && Nt / Npc <= num_cores_x;
  };
  // A prime factor larger than the grid cannot be split over cores, so it
  // stays in every core's block.
  const auto split = [](std::vector<std::uint32_t> &factors, std::uint32_t cores) {
    std::uint32_t kept = 1;
    std::erase_if(factors, [&](std::uint32_t factor) {
      if (factor > cores) {
        kept *= factor;
        return true;
      }
      return false;
    });
    return kept;
  };
  auto Nt_factors = prime_factors(Nt);
  auto Mt_factors = prime_factors(Mt);
  const auto Npc_min = split(Nt_factors, num_cores_x);
  const auto Mpc_min = split(Mt_factors, num_cores_y);
  if (Npc_min > maximum_block_dim(Mpc_min, in0_block_w)) {
    return {};
  }
  // The largest multiple of `minimum` by one of `products` up to `limit`,
  // trying products in ascending order.
  const auto largest = [](std::uint32_t minimum, const std::vector<std::uint32_t> &products,
                          std::uint32_t limit) {
    auto result = minimum;
    for (const auto product : products) {
      if (product * minimum > limit) {
        break;
      }
      result = product * minimum;
    }
    return result;
  };
  if (Mpc_min > 1) {
    const auto Npc =
        largest(Npc_min, possible_products(Nt_factors), maximum_block_dim(Mpc_min, in0_block_w));
    return fits(Mpc_min, Npc) ? with_subblock(Mpc_min, Npc) : matmul_blocking{};
  }
  if (Npc_min > 1) {
    const auto Mpc =
        largest(Mpc_min, possible_products(Mt_factors), maximum_block_dim(Npc_min, in0_block_w));
    return fits(Mpc, Npc_min) ? with_subblock(Mpc, Npc_min) : matmul_blocking{};
  }
  // Neither has a factor larger than the grid: take the narrowest block
  // column that fits, with the tallest block row for it.
  const auto Mpc_choices = possible_products(Mt_factors);
  std::uint32_t Mpc = 1;
  for (const auto Npc : possible_products(Nt_factors)) {
    const auto Mpc_max = maximum_block_dim(static_cast<std::int32_t>(Npc), in0_block_w);
    for (const auto choice : Mpc_choices) {
      if (choice <= Mpc_max) {
        Mpc = choice;
      }
    }
    if (fits(Mpc, Npc)) {
      return with_subblock(Mpc, Npc);
    }
  }
  return {};
}

// tt-metal's create_random_vector_of_bfloat16_native: `count` values drawn
// uniformly from [0, 1) with an mt19937 seeded with `seed`, each shifted by
// `offset` and rounded to bfloat16.
inline std::vector<arc::bfloat16> random_vector(std::size_t count, int seed, float offset) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  std::vector<arc::bfloat16> values(count);
  for (auto &value : values) {
    value = to_bfloat16(dist(rng) + offset);
  }
  return values;
}

// The compile-time arguments of tt-metal's bmm_large_block_zm compute kernel,
// in its order.
struct bmm_large_block_args {
  std::uint32_t in0_block_w;
  std::uint32_t in0_num_subblocks;
  std::uint32_t in0_block_num_tiles;
  std::uint32_t in0_subblock_num_tiles;
  std::uint32_t in1_num_subblocks;
  std::uint32_t in1_block_num_tiles;
  std::uint32_t in1_per_core_w;
  std::uint32_t num_blocks;
  std::uint32_t out_subblock_h;
  std::uint32_t out_subblock_w;
  std::uint32_t out_subblock_num_tiles;
  std::uint32_t batch;
};

// The body of tt-metal's bmm_large_block_zm compute kernel, which
// matmul_multicore_reuse and matmul_multicore_reuse_mcast share. Device code:
// call it from a compute kernel. tt-metal builds the kernel with
// MathFidelity::HiFi4, which is what matmul_tiles runs. After the first K
// block, each subblock reloads its partial sums from cb_interm0 into DST,
// then accumulates the block's products onto them. Partial sums go back to
// cb_interm0, and the last block's sums to cb_out0, at the same pages.
inline void bmm_large_block_zm(const bmm_large_block_args &a,
                               const arc::circular_buffer<arc::bfloat16> &cb_in0,
                               const arc::circular_buffer<arc::bfloat16> &cb_in1,
                               const arc::circular_buffer<arc::bfloat16> &cb_out0,
                               const arc::circular_buffer<arc::bfloat16> &cb_interm0) {
  arc::compute_kernel_hw_startup<arc::src_order::reverse>(cb_in0, cb_in1, cb_out0);
  arc::matmul_init(cb_in0, cb_in1);

  for (std::uint32_t b = 0; b < a.batch; ++b) {
    const bool spill = a.num_blocks > 1;
    bool enable_reload = false;
    std::uint32_t out_num_tiles_to_wait = a.out_subblock_num_tiles;

    for (std::uint32_t block = 0; block < a.num_blocks; ++block) {
      const bool last_out = block == a.num_blocks - 1;

      arc::cb_wait_front(cb_in0, a.in0_block_num_tiles);
      arc::cb_wait_front(cb_in1, a.in1_block_num_tiles);
      std::uint32_t in0_index_subblock_offset = 0;
      for (std::uint32_t in0_subblock = 0; in0_subblock < a.in0_num_subblocks; ++in0_subblock) {
        std::uint32_t in1_index_subblock_offset = 0;
        for (std::uint32_t in1_subblock = 0; in1_subblock < a.in1_num_subblocks; ++in1_subblock) {
          arc::tile_regs_acquire();

          if (enable_reload) {
            arc::copy_init(cb_interm0);
            arc::cb_wait_front(cb_interm0, a.out_subblock_num_tiles);
            for (std::uint32_t i = 0; i < a.out_subblock_num_tiles; ++i) {
              arc::copy_tile(cb_interm0, i, i);
            }
            arc::cb_pop_front(cb_interm0, a.out_subblock_num_tiles);
            arc::matmul_init(cb_in0, cb_in1);
          }

          // Compute the output subblock from in0_subblock x in1_subblock.
          std::uint32_t dst_index = 0;
          std::uint32_t in0_index_h_offset = 0;
          for (std::uint32_t h = 0; h < a.out_subblock_h; ++h) {
            for (std::uint32_t w = 0; w < a.out_subblock_w; ++w) {
              std::uint32_t in1_index_inner_dim_offset = 0;
              for (std::uint32_t inner_dim = 0; inner_dim < a.in0_block_w; ++inner_dim) {
                const std::uint32_t in0_index =
                    in0_index_subblock_offset + in0_index_h_offset + inner_dim;
                const std::uint32_t in1_index =
                    in1_index_subblock_offset + in1_index_inner_dim_offset + w;
                arc::matmul_tiles(cb_in0, cb_in1, in0_index, in1_index, dst_index);
                in1_index_inner_dim_offset += a.in1_per_core_w;
              }
              ++dst_index;
            }
            in0_index_h_offset += a.in0_block_w;
          }

          arc::tile_regs_commit();
          arc::tile_regs_wait();

          if (last_out) {
            arc::cb_reserve_back(cb_out0, a.out_subblock_num_tiles);
            for (std::uint32_t i = 0; i < a.out_subblock_num_tiles; ++i) {
              arc::pack_tile(i, cb_out0);
            }
            arc::cb_push_back(cb_out0, a.out_subblock_num_tiles);
          } else {
            // The output and partial results share pages, so wait for
            // the writer to drain the previous batch's output.
            if (block == 0) {
              arc::cb_reserve_back(cb_out0, out_num_tiles_to_wait);
              out_num_tiles_to_wait += a.out_subblock_num_tiles;
            }
            arc::cb_reserve_back(cb_interm0, a.out_subblock_num_tiles);
            for (std::uint32_t i = 0; i < a.out_subblock_num_tiles; ++i) {
              arc::pack_tile(i, cb_interm0);
            }
            arc::cb_push_back(cb_interm0, a.out_subblock_num_tiles);
          }

          arc::tile_regs_release();
          in1_index_subblock_offset += a.out_subblock_w;
        }
        in0_index_subblock_offset += a.in0_subblock_num_tiles;
      }

      if (spill) {
        enable_reload = true;
      }

      arc::cb_pop_front(cb_in0, a.in0_block_num_tiles);
      arc::cb_pop_front(cb_in1, a.in1_block_num_tiles);
    }
  }
}

} // namespace matmul_host
