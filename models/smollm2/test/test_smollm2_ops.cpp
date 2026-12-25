// Runs the RoPE and matmul + residual helpers in ../ops.hpp on core (0, 0)
// against a float host reference, and checks the SFPU row layout and the ARC
// compute semantics the decode kernels rely on. Each case runs with a
// bfloat16 DST, then a float32 one. A failed comparison reports its PCC, max
// abs/rel error, and the bad elements; -s shows them for passes too.
//
// Activations are row vectors: row 0 holds the data, and the host fills rows
// 1-31 with random values, so a helper that mixes rows fails. Only row 0 is
// checked, except in the semantics case, whose every element is data.

#include "../ops.hpp"

#include "../../../test/common/arc_catch.hpp"
#include "../../../test/common/matmul_host.hpp"

#include <algorithm>
#include <arc/arc.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

using smollm2::bf16;
using smollm2::cb_t;

namespace kernels {
struct rope_reader;
struct rope_writer;
struct rope_compute;
struct residual_reader;
struct residual_writer;
struct residual_compute;
struct semantics_reader;
struct semantics_writer;
struct semantics_compute;
struct layout_reader;
struct layout_writer;
struct layout_compute;
} // namespace kernels

namespace {

using matmul_host::to_bfloat16;
using matmul_host::to_float;
using accessor_t = arc::accessor<bf16>;

constexpr arc::core_coord core{0, 0};
constexpr std::uint32_t tile_elements = 1024;

const arc::data_movement_config reader_config{
    .cores = {core}, .processor = arc::data_movement_processor::riscv_0, .noc = arc::noc::noc_0};
const arc::data_movement_config writer_config{
    .cores = {core}, .processor = arc::data_movement_processor::riscv_1, .noc = arc::noc::noc_1};
const arc::compute_config compute_config{.cores = {core}};

arc::circular_buffer_config cb_pages(std::size_t pages) {
  return {.page_element_count = tile_elements, .page_count = pages, .cores = {core}};
}

// Device helpers for the test's data-movement kernels.

// Reads pages [first, first + count) of `src` into `count` pages of `cb`.
void read_pages(const accessor_t &src, std::uint32_t first, std::uint32_t count, const cb_t &cb) {
  arc::cb_reserve_back(cb, count);
  for (std::uint32_t i = 0; i < count; ++i) {
    arc::noc_async_read_page(first + i, src, cb, i);
  }
  arc::noc_async_read_barrier();
  arc::cb_push_back(cb, count);
}

// Writes the next `count` pages of `cb`, one at a time, to pages
// [first, first + count) of `dst`.
void write_pages(const accessor_t &dst, std::uint32_t first, std::uint32_t count, const cb_t &cb) {
  for (std::uint32_t i = 0; i < count; ++i) {
    arc::cb_wait_front(cb, 1);
    arc::noc_async_write_page(first + i, dst, cb);
    arc::noc_async_write_barrier();
    arc::cb_pop_front(cb, 1);
  }
}

// Runs compute_kernel_hw_startup with float32 DST when `fp32` is set. Every
// compute kernel captures the flag, so all three TRISCs agree.
template <arc::src_order order = arc::src_order::regular>
void startup(std::uint32_t fp32, const cb_t &in0, const cb_t &in1, const cb_t &out) {
  if (fp32 != 0) {
    arc::compute_kernel_hw_startup<order, arc::dst_accumulation::float32>(in0, in1, out);
  } else {
    arc::compute_kernel_hw_startup<order>(in0, in1, out);
  }
}

// Host side.

// Reseeded before each run of a case, so a case's inputs do not depend on
// which cases ran before it, and both DST modes see the same inputs.
constexpr std::uint32_t seed = 2026;
std::mt19937 rng(seed);

float normal(float sigma = 1.0f) { return std::normal_distribution<float>(0.0f, sigma)(rng); }

float bf(float value) { return to_float(to_bfloat16(value)); }

// Tiles of a row vector: row 0 holds `values` (rounded to bf16), rows 1-31
// hold random values.
std::vector<bf16> row_vector(const std::vector<float> &values) {
  const std::size_t cols = values.size();
  std::vector<bf16> row_major(32 * cols);
  for (std::size_t c = 0; c < cols; ++c) {
    row_major[c] = to_bfloat16(values[c]);
  }
  for (std::size_t i = cols; i < row_major.size(); ++i) {
    row_major[i] = to_bfloat16(normal(4.0f));
  }
  return matmul_host::tilize(row_major, 32, cols);
}

// Tiles of a rows x cols matrix, from row-major floats.
std::vector<bf16> matrix(const std::vector<float> &values, std::size_t rows, std::size_t cols) {
  std::vector<bf16> row_major(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    row_major[i] = to_bfloat16(values[i]);
  }
  return matmul_host::tilize(row_major, rows, cols);
}

// Row 0 of `tiles` consecutive tiles starting at tile `first`.
std::vector<float> row0(const std::vector<bf16> &tiled, std::size_t first, std::size_t tiles) {
  std::vector<float> values;
  for (std::size_t t = first; t < first + tiles; ++t) {
    for (std::uint32_t c = 0; c < 32; ++c) {
      values.push_back(to_float(tiled[t * tile_elements + smollm2::row0_index(c)]));
    }
  }
  return values;
}

std::vector<float> all_elements(const std::vector<bf16> &tiled, std::size_t tile) {
  std::vector<float> values;
  for (std::size_t i = 0; i < tile_elements; ++i) {
    values.push_back(to_float(tiled[tile * tile_elements + i]));
  }
  return values;
}

void append(std::vector<bf16> &to, const std::vector<bf16> &tiles) {
  to.insert(to.end(), tiles.begin(), tiles.end());
}

// Uploads `input`, runs `kernels` in one submission, and returns `out_tiles`
// output tiles.
std::vector<bf16> run(arc::queue &q, const std::vector<bf16> &input, std::uint32_t out_tiles,
                      const std::function<void(arc::handler &, accessor_t, accessor_t)> &kernels) {
  const auto dram = [](std::size_t elements) {
    return arc::buffer_config{.element_count = elements, .page_element_count = tile_elements};
  };
  arc::buffer<bf16> in_dram(q, dram(input.size()));
  arc::buffer<bf16> out_dram(q, dram(out_tiles * tile_elements));
  // NaN, so an output the kernels do not write fails.
  std::vector<bf16> output(out_tiles * tile_elements, 0xffff);
  q.copy(std::span(input), in_dram);
  q.copy(std::span<const bf16>(output), out_dram);
  q.submit([&](arc::handler &h) { kernels(h, h.get_access(in_dram), h.get_access(out_dram)); });
  q.copy(out_dram, std::span(output)).wait_and_throw();
  return output;
}

struct errors {
  double pcc;
  double max_abs;
  double max_rel;
};

// max_rel divides by max(|expected|, floor), so values near zero do not
// dominate it.
errors compare(const std::vector<float> &expected, const std::vector<float> &actual, double floor) {
  const auto n = static_cast<double>(expected.size());
  double em = 0, am = 0;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    em += expected[i];
    am += actual[i];
  }
  em /= n;
  am /= n;
  double cov = 0, ev = 0, av = 0, max_abs = 0, max_rel = 0;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const double de = expected[i] - em, da = actual[i] - am;
    cov += de * da;
    ev += de * de;
    av += da * da;
    const double diff = std::abs(static_cast<double>(actual[i]) - expected[i]);
    // Written so that NaN propagates into the result.
    max_abs = std::isnan(diff) || diff > max_abs ? diff : max_abs;
    const double rel = diff / std::max(std::abs(static_cast<double>(expected[i])), floor);
    max_rel = std::isnan(rel) || rel > max_rel ? rel : max_rel;
  }
  return {cov / std::sqrt(ev * av), max_abs, max_rel};
}

// Checks PCC >= min_pcc and max_rel <= rel_tolerance, and reports the
// errors with the check.
void check(std::string_view name, const std::vector<float> &expected,
           const std::vector<float> &actual, double floor, double min_pcc, double rel_tolerance) {
  const auto e = compare(expected, actual, floor);
  std::string report = std::format("{} n={} pcc={:.6f} max_abs={:.3e} max_rel={:.3e} (floor {:g})",
                                   name, expected.size(), e.pcc, e.max_abs, e.max_rel, floor);
  // Written so that NaN fails.
  if (!(e.pcc >= min_pcc && e.max_rel <= rel_tolerance)) {
    // The first few bad elements, then every run of bad indices.
    std::string runs;
    std::size_t shown = 0, bad = 0, run_start = 0;
    bool in_run = false;
    for (std::size_t i = 0; i <= expected.size(); ++i) {
      bool is_bad = false;
      if (i < expected.size()) {
        const double diff = std::abs(static_cast<double>(actual[i]) - expected[i]);
        is_bad =
            !(diff / std::max(std::abs(static_cast<double>(expected[i])), floor) <= rel_tolerance);
      }
      if (is_bad) {
        ++bad;
        if (shown++ < 8) {
          report += std::format("\n  [{}] expected {} got {}", i, expected[i], actual[i]);
        }
      }
      if (is_bad && !in_run) {
        run_start = i;
      } else if (!is_bad && in_run) {
        runs += std::format(" {}-{}", run_start, i - 1);
      }
      in_run = is_bad;
    }
    report +=
        std::format("\n  {} bad:{}", bad, runs.size() > 400 ? runs.substr(0, 400) + " ..." : runs);
  }
  INFO(report);
  CHECK(e.pcc >= min_pcc);
  CHECK(e.max_rel <= rel_tolerance);
}

// Runs `test` with a bfloat16 DST, then a float32 one.
void in_both_dst_modes(void (*test)(arc::queue &, std::uint32_t fp32)) {
  arc::queue q;
  // UMD's DRAM memory barrier writes its flag (0xbb) over bytes 64-67 of the
  // first page at the lowest DRAM address ARC allocates. This buffer takes
  // that page, so no test data sits there.
  arc::buffer<bf16> guard(q, {.element_count = tile_elements, .page_element_count = tile_elements});
  for (const std::uint32_t fp32 : {0U, 1U}) {
    INFO((fp32 != 0 ? "float32 DST" : "bfloat16 DST"));
    rng.seed(seed);
    test(q, fp32);
  }
}

// ---------------------------------------------------------------------------

void rope(arc::queue &q, std::uint32_t fp32) {
  constexpr std::uint32_t pos = 40;
  std::vector<float> t(64), cos(32), minus_sin(32), sin(32);
  for (auto &v : t) {
    v = bf(normal(2.0f));
  }
  for (std::uint32_t i = 0; i < 32; ++i) {
    const float angle =
        static_cast<float>(pos) * std::pow(100000.0f, -2.0f * static_cast<float>(i) / 64.0f);
    cos[i] = bf(std::cos(angle));
    sin[i] = bf(std::sin(angle));
    minus_sin[i] = -sin[i];
  }
  std::vector<bf16> input = row_vector(t);
  // rope.bin rows 1-31 are zero.
  for (const auto *row : {&cos, &minus_sin, &sin}) {
    std::vector<float> full(tile_elements, 0.0f);
    std::copy(row->begin(), row->end(), full.begin());
    append(input, matrix(full, 32, 32));
  }

  const auto output = run(q, input, 2, [&](arc::handler &h, accessor_t in, accessor_t out) {
    cb_t t_cb(h, cb_pages(2));
    cb_t rope(h, cb_pages(3));
    cb_t out_cb(h, cb_pages(2));
    h.create_kernel<kernels::rope_reader>(reader_config, [=] {
      read_pages(in, 0, 2, t_cb);
      read_pages(in, 2, 3, rope);
    });
    h.create_kernel<kernels::rope_writer>(writer_config, [=] { write_pages(out, 0, 2, out_cb); });
    h.create_kernel<kernels::rope_compute>(compute_config, [=] {
      startup(fp32, t_cb, rope, out_cb);
      arc::cb_wait_front(t_cb, 2);
      arc::cb_wait_front(rope, 3);
      arc::tile_regs_acquire();
      arc::mul_init(t_cb, rope);
      smollm2::rope_head(t_cb, 0, rope, 0, 0);
      arc::tile_regs_commit();
      arc::tile_regs_wait();
      smollm2::pack_to(0, out_cb);
      smollm2::pack_to(1, out_cb);
      arc::tile_regs_release();
      arc::cb_pop_front(t_cb, 2);
      arc::cb_pop_front(rope, 3);
    });
  });

  std::vector<float> expected(64);
  for (std::uint32_t i = 0; i < 32; ++i) {
    expected[i] = t[i] * cos[i] - t[i + 32] * sin[i];
    expected[i + 32] = t[i + 32] * cos[i] + t[i] * sin[i];
  }
  // With a bfloat16 DST, the first mul_tiles rounds its product, about 2
  // here, before the second adds to it, so an output that cancels to near
  // zero can be off by half a bf16 ulp at 2, 0.004. The floor of 1.0 allows
  // 0.03.
  check("rope (1 head, 2 tiles)", expected, row0(output, 0, 2), 1.0, 0.9999, 0.03);
}

TEST_CASE("rope") { in_both_dst_modes(rope); }

// O projection for 2 of the 18 output tiles: 18 matmul_tiles, then the
// residual added by mul_tiles(x, ones) into the same DST tile.
void residual(arc::queue &q, std::uint32_t fp32) {
  constexpr std::uint32_t k_tiles = smollm2::hidden / 32, n_tiles = 2;
  constexpr std::uint32_t K = k_tiles * 32, N = n_tiles * 32;
  std::vector<float> a(K), w(K * N), x(N);
  for (auto &v : a) {
    v = bf(normal(1.0f));
  }
  for (auto &v : w) {
    v = bf(normal(0.05f));
  }
  for (auto &v : x) {
    v = bf(normal(3.0f));
  }
  std::vector<bf16> input = row_vector(a);
  append(input, matrix(w, K, N)); // tile (k, n) at k * n_tiles + n
  append(input, row_vector(x));
  append(input, std::vector<bf16>(tile_elements, to_bfloat16(1.0f)));

  const auto output = run(q, input, n_tiles, [&](arc::handler &h, accessor_t in, accessor_t out) {
    cb_t a_cb(h, cb_pages(k_tiles));
    cb_t w_cb(h, cb_pages(k_tiles * n_tiles));
    cb_t x_cb(h, cb_pages(n_tiles));
    cb_t ones(h, cb_pages(1));
    cb_t out_cb(h, cb_pages(2));
    h.create_kernel<kernels::residual_reader>(reader_config, [=] {
      read_pages(in, 0, k_tiles, a_cb);
      read_pages(in, k_tiles, k_tiles * n_tiles, w_cb);
      read_pages(in, k_tiles * (1 + n_tiles), n_tiles, x_cb);
      read_pages(in, k_tiles * (1 + n_tiles) + n_tiles, 1, ones);
    });
    h.create_kernel<kernels::residual_writer>(writer_config,
                                              [=] { write_pages(out, 0, n_tiles, out_cb); });
    h.create_kernel<kernels::residual_compute>(compute_config, [=] {
      startup<arc::src_order::reverse>(fp32, a_cb, w_cb, out_cb);
      arc::cb_wait_front(a_cb, k_tiles);
      arc::cb_wait_front(w_cb, k_tiles * n_tiles);
      arc::cb_wait_front(x_cb, n_tiles);
      arc::cb_wait_front(ones, 1);
      for (std::uint32_t nt = 0; nt < n_tiles; ++nt) {
        arc::tile_regs_acquire();
        arc::matmul_init(a_cb, w_cb);
        smollm2::matmul_row(a_cb, 0, w_cb, nt, n_tiles, k_tiles, 0);
        smollm2::add_residual(x_cb, nt, ones, 0);
        arc::tile_regs_commit();
        arc::tile_regs_wait();
        smollm2::pack_to(0, out_cb);
        arc::tile_regs_release();
      }
      arc::cb_pop_front(a_cb, k_tiles);
      arc::cb_pop_front(w_cb, k_tiles * n_tiles);
      arc::cb_pop_front(x_cb, n_tiles);
      arc::cb_pop_front(ones, 1);
    });
  });

  std::vector<float> expected(N);
  for (std::uint32_t c = 0; c < N; ++c) {
    double s = x[c];
    for (std::uint32_t k = 0; k < K; ++k) {
      s += static_cast<double>(a[k]) * w[k * N + c];
    }
    expected[c] = static_cast<float>(s);
  }
  // matmul_tiles keeps the running sum in bf16, so each of the 18 K tiles
  // and the residual add round at the output's magnitude (about 3 here):
  // up to about 0.05 off, where HF's bf16 linear rounds once.
  check("matmul + residual (K=18)", expected, row0(output, 0, n_tiles), 1.0, 0.9999, 0.05);
}

TEST_CASE("residual") { in_both_dst_modes(residual); }

// The ARC semantics the recipes depend on, each in its own DST tile:
// 0: mul_tiles(a, b) twice into one tile accumulates: 2ab.
// 1: matmul_tiles(a, b), then mul_init and mul_tiles(a, b) in the same
//    acquire: a @ b + a * b.
// 2, 3: copy_tile from a, then from b, after copy_init(a) only: a, b.
// 4: copy of a, SFPU x * 0.5, then exp_tile: exp(a / 2), in a second
//    section.
// Tile 0 is also packed into a second buffer: 2ab again.
void semantics(arc::queue &q, std::uint32_t fp32) {
  std::vector<float> a(tile_elements), b(tile_elements);
  for (auto &v : a) {
    v = bf(normal(1.0f));
  }
  for (auto &v : b) {
    v = bf(normal(1.0f));
  }
  std::vector<bf16> input = matrix(a, 32, 32);
  append(input, matrix(b, 32, 32));

  const auto output = run(q, input, 6, [&](arc::handler &h, accessor_t in, accessor_t out) {
    cb_t a_cb(h, cb_pages(1));
    cb_t b_cb(h, cb_pages(1));
    cb_t out_cb(h, cb_pages(5));
    cb_t out2(h, cb_pages(1));
    h.create_kernel<kernels::semantics_reader>(reader_config, [=] {
      read_pages(in, 0, 1, a_cb);
      read_pages(in, 1, 1, b_cb);
    });
    h.create_kernel<kernels::semantics_writer>(writer_config, [=] {
      write_pages(out, 0, 5, out_cb);
      write_pages(out, 5, 1, out2);
    });
    h.create_kernel<kernels::semantics_compute>(compute_config, [=] {
      startup<arc::src_order::reverse>(fp32, a_cb, b_cb, out_cb);
      arc::exp_tile_init();
      arc::cb_wait_front(a_cb, 1);
      arc::cb_wait_front(b_cb, 1);
      arc::tile_regs_acquire();
      arc::mul_init(a_cb, b_cb);
      arc::mul_tiles(a_cb, b_cb, 0, 0, 0);
      arc::mul_tiles(a_cb, b_cb, 0, 0, 0);
      arc::matmul_init(a_cb, b_cb);
      arc::matmul_tiles(a_cb, b_cb, 0, 0, 1);
      arc::mul_init(a_cb, b_cb);
      arc::mul_tiles(a_cb, b_cb, 0, 0, 1);
      arc::copy_init(a_cb);
      arc::copy_tile(a_cb, 0, 2);
      arc::copy_tile(b_cb, 0, 3);
      arc::tile_regs_commit();
      arc::tile_regs_wait();
      arc::cb_reserve_back(out_cb, 4);
      for (std::uint32_t t = 0; t < 4; ++t) {
        arc::pack_tile(t, out_cb);
      }
      arc::cb_push_back(out_cb, 4);
      smollm2::pack_to(0, out2);
      arc::tile_regs_release();
      // A section of its own: float32 DST has only 4 tiles.
      arc::tile_regs_acquire();
      arc::copy_init(a_cb);
      arc::copy_tile(a_cb, 0, 0);
      arc::sfpu::for_each_face(0, [](std::uint32_t row) noexcept {
        for (std::uint32_t i = 0; i < arc::sfpu::rows_per_face; ++i) {
          const arc::sfpu::vfloat x = arc::sfpu::dst_reg[row + i];
          arc::sfpu::dst_reg[row + i] = x * 0.5f;
        }
      });
      arc::exp_tile(0);
      arc::tile_regs_commit();
      arc::tile_regs_wait();
      smollm2::pack_to(0, out_cb);
      arc::tile_regs_release();
      arc::cb_pop_front(a_cb, 1);
      arc::cb_pop_front(b_cb, 1);
    });
  });

  // Reference values, row-major, then tiled to match the output.
  std::vector<float> twice_ab(tile_elements), mm_plus_ab(tile_elements), exp_half(tile_elements);
  for (std::uint32_t r = 0; r < 32; ++r) {
    for (std::uint32_t c = 0; c < 32; ++c) {
      double mm = 0;
      for (std::uint32_t k = 0; k < 32; ++k) {
        mm += static_cast<double>(a[r * 32 + k]) * b[k * 32 + c];
      }
      const double ab = static_cast<double>(a[r * 32 + c]) * b[r * 32 + c];
      twice_ab[r * 32 + c] = static_cast<float>(2 * ab);
      mm_plus_ab[r * 32 + c] = static_cast<float>(mm + ab);
      exp_half[r * 32 + c] = static_cast<float>(std::exp(0.5 * a[r * 32 + c]));
    }
  }
  const auto tiled = [](const std::vector<float> &values) {
    std::vector<float> result;
    for (const auto bits : matrix(values, 32, 32)) {
      result.push_back(to_float(bits));
    }
    return result;
  };
  // The expected values here are bf16-rounded, so these compare after
  // rounding: the device result must be within 2 bf16 ulps.
  check("sem1 mul_tiles accumulates", tiled(twice_ab), all_elements(output, 0), 0.05, 0.9999, 0.02);
  check("sem2 matmul->mul keeps DST", tiled(mm_plus_ab), all_elements(output, 1), 2.0, 0.9999,
        0.03);
  check("sem3 pack DST twice", all_elements(output, 0), all_elements(output, 5), 1e-30, 0.999999,
        0.0);
  check("sem4 copy_tile a (init a)", tiled(a), all_elements(output, 2), 1e-30, 0.999999, 0.0);
  check("sem4 copy_tile b (init a)", tiled(b), all_elements(output, 3), 1e-30, 0.999999, 0.0);
  check("sem5 exp after SFPU pass", tiled(exp_half), all_elements(output, 4), 0.05, 0.9999, 0.01);
}

TEST_CASE("semantics") { in_both_dst_modes(semantics); }

// Marker k + 1 for SFPU row k (0 to 31: face * 8 + row in face).
constexpr float sfpu_row_markers[32] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                                        12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                                        23, 24, 25, 26, 27, 28, 29, 30, 31, 32};

// Writes marker k + 1 into SFPU row k of a DST tile and maps which tile
// elements each SFPU row holds. The row-0 helpers rely on this map.
void sfpu_layout(arc::queue &q, std::uint32_t fp32) {
  const std::vector<bf16> input(tile_elements, 0);
  const auto output = run(q, input, 1, [&](arc::handler &h, accessor_t in, accessor_t out) {
    cb_t in_cb(h, cb_pages(1));
    cb_t out_cb(h, cb_pages(1));
    h.create_kernel<kernels::layout_reader>(reader_config, [=] { read_pages(in, 0, 1, in_cb); });
    h.create_kernel<kernels::layout_writer>(writer_config, [=] { write_pages(out, 0, 1, out_cb); });
    h.create_kernel<kernels::layout_compute>(compute_config, [=] {
      startup(fp32, in_cb, in_cb, out_cb);
      arc::cb_wait_front(in_cb, 1);
      arc::tile_regs_acquire();
      arc::copy_init(in_cb);
      arc::copy_tile(in_cb, 0, 0);
      std::uint32_t face = 0;
      arc::sfpu::for_each_face(0, [&](std::uint32_t row) noexcept {
        for (std::uint32_t i = 0; i < arc::sfpu::rows_per_face; ++i) {
          arc::sfpu::dst_reg[row + i] = arc::sfpu::vfloat(sfpu_row_markers[face * 8 + i]);
        }
        ++face;
      });
      arc::tile_regs_commit();
      arc::tile_regs_wait();
      smollm2::pack_to(0, out_cb);
      arc::tile_regs_release();
      arc::cb_pop_front(in_cb, 1);
    });
  });
  const auto row_major = matmul_host::untilize(output, 32, 32);
  // The row-0 helpers assume tile row 0 lies in SFPU rows 0 (even columns)
  // and 1 (odd columns) of faces 0 and 1: markers 1, 2, 9, and 10.
  std::vector<float> expected, actual;
  for (std::uint32_t c = 0; c < 32; ++c) {
    expected.push_back(static_cast<float>((c < 16 ? 0 : 8) + c % 2 + 1));
    actual.push_back(to_float(row_major[c]));
  }
  CHECK(actual == expected);
}

TEST_CASE("sfpu_layout") { in_both_dst_modes(sfpu_layout); }

} // namespace
