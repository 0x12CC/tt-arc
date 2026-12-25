// Bfp8_b tiles: the host converter against hand-worked tiles, and compute
// operations that unpack bfp8_b operands beside bfloat16 ones. A bfp8_b
// value is exact in bfloat16, so each device case also runs with the
// de-quantized values in bfloat16 tiles and expects the same bits: the
// unpacker must write the same source datums for both.
#include "../common/arc_catch.hpp"
#include "../common/matmul_host.hpp"
#include "../common/tile_matmul.hpp"

#include <algorithm>
#include <arc/arc.hpp>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <print>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

struct ops_reader;
struct ops_writer;
struct ops_compute;
struct backed_reader;
struct backed_writer;
struct backed_compute;
struct pack_rejected_compute;
struct format_mismatch_compute;

using arc_test::as_bytes;
using arc_test::bfloat16_steps;
using arc_test::errors_against;
using arc_test::run_matmul_row;

using bf16 = arc::bfloat16;
using bytes = std::vector<std::uint8_t>;
constexpr arc::core_coord core{0, 0};
constexpr std::size_t tile_elements = 32 * 32;
constexpr auto float32_dst = arc::dst_accumulation::float32;

const arc::data_movement_config reader_config{
    .cores = {core}, .processor = arc::data_movement_processor::riscv_0, .noc = arc::noc::noc_0};
const arc::data_movement_config writer_config{
    .cores = {core}, .processor = arc::data_movement_processor::riscv_1, .noc = arc::noc::noc_1};
const arc::compute_config compute_config{.cores = {core}};

float to_float(bf16 value) { return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16); }

// `value`'s bfloat16 bits. Only for values exact in bfloat16.
bf16 exact_bfloat16(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  if ((bits & 0xffff) != 0) {
    throw std::logic_error("Value not exact in bfloat16");
  }
  return static_cast<bf16>(bits >> 16);
}

// The packer's rounding of a float32 DST datum to bfloat16: to nearest, ties
// away from zero, and +0 below the smallest normal (test/compute's
// exp_model::pack, for finite values).
bf16 packed(float value) {
  const auto x = std::bit_cast<std::uint32_t>(value);
  const std::uint32_t magnitude = ((x & 0x7fffffff) + 0x8000) & 0xffff0000;
  return magnitude < 0x00800000 ? 0 : static_cast<bf16>(((x & 0x80000000) | magnitude) >> 16);
}

std::vector<bf16> bfloat16_tiles(const std::vector<float> &values) {
  std::vector<bf16> result(values.size());
  std::transform(values.begin(), values.end(), result.begin(), exact_bfloat16);
  return result;
}

// ---- The converter ----

// Two tiles of hand-worked rows; every other value is zero. The comments give
// each value's magnitude in units of the row's step, 2^(exponent - 133).
TEST_CASE("convert") {
  std::vector<float> input(2 * tile_elements, 0.0f);
  arc::bfp8_b_tile tile0{};
  arc::bfp8_b_tile tile1{};
  std::vector<float> expected(2 * tile_elements, 0.0f);
  const auto set = [&](std::size_t index, float in, std::uint8_t byte, float out) {
    input[index] = in;
    (index < tile_elements ? tile0 : tile1).bytes[64 + index % tile_elements] = byte;
    expected[index] = out;
  };
  // Face 0, row 0: largest exponent 127 (1.0), step 2^-6.
  tile0.bytes[0] = 127;
  set(0, 1.0f, 0x40, 1.0f);           // 64
  set(1, -0.5f, 0xa0, -0.5f);         // 32, negative
  set(2, 0.75f, 0x30, 0.75f);         // 48
  set(3, -0.0f, 0x00, 0.0f);          // a zero drops its sign
  set(4, 0x1p-6f, 0x01, 0x1p-6f);     // 1
  set(5, 0x3p-8f, 0x01, 0x1p-6f);     // 0.75 rounds up
  set(6, 0x1p-7f, 0x00, 0.0f);        // 0.5 ties to even, down
  set(7, 0x3p-7f, 0x02, 0x1p-5f);     // 1.5 ties to even, up
  set(8, 0x1.fep0f, 0x7f, 0x1.fcp0f); // 127.5 ties up to 128, held at 127
  set(9, -1.5f, 0xe0, -1.5f);         // 96, negative
  set(10, 0x1.02p0f, 0x40, 1.0f);     // 64.5 ties to even, down
  set(11, 0x1.03p-1f, 0x20, 0.5f);    // 32.375 rounds down
  // Face 0, row 1: only denormals, which become zero with exponent 0.
  set(16, 1e-40f, 0x00, 0.0f);
  // Face 3, row 15, the tile's last row: exponent 128 (-3.0), step 2^-5.
  tile0.bytes[63] = 128;
  set(1008, -3.0f, 0xe0, -3.0f); // 96
  set(1009, 1.0f, 0x20, 1.0f);   // 32
  set(1010, 0x1p-20f, 0x00, 0.0f);
  // Tile 1, face 1, row 0: exponent 129 (6.0), step 2^-4.
  tile1.bytes[16] = 129;
  set(tile_elements + 256, 6.0f, 0x60, 6.0f);
  set(tile_elements + 257, -0.25f, 0x84, -0.25f); // 4

  const auto tiles = arc::to_bfp8_b_tiles(std::span<const float>(input));
  REQUIRE(tiles.size() == 2);
  for (std::size_t t = 0; t < tiles.size(); ++t) {
    const auto &want = t == 0 ? tile0 : tile1;
    for (std::size_t i = 0; i < sizeof(want.bytes); ++i) {
      if (tiles[t].bytes[i] != want.bytes[i]) {
        FAIL_CHECK(std::format("Tile {} byte {}: expected {:#04x}, got {:#04x}", t, i,
                               want.bytes[i], tiles[t].bytes[i]));
      }
    }
  }
  const auto values = arc::from_bfp8_b_tiles(tiles);
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (std::bit_cast<std::uint32_t>(values[i]) != std::bit_cast<std::uint32_t>(expected[i])) {
      FAIL_CHECK(std::format("Value {}: expected {}, got {}", i, expected[i], values[i]));
    }
  }
  // The same tiles from bfloat16 input. 1e-40 is a bfloat16 denormal.
  std::vector<bf16> as_bfloat16(input.size());
  std::transform(input.begin(), input.end(), as_bfloat16.begin(), [](float value) {
    return static_cast<bf16>(std::bit_cast<std::uint32_t>(value) >> 16);
  });
  const auto from_bfloat16 = arc::to_bfp8_b_tiles(std::span<const bf16>(as_bfloat16));
  INFO("bfloat16 input must give the same tiles");
  CHECK(std::memcmp(from_bfloat16.data(), tiles.data(), tiles.size() * sizeof(tiles[0])) == 0);
  CHECK_THROWS_MATCHES(arc::to_bfp8_b_tiles(std::span<const float>(std::vector<float>(1000))),
                       std::invalid_argument, arc_test::message_contains("whole 32x32 tiles"));
}

// Random tiles: converting the de-quantized values again gives the same
// tiles, and each value is within one step of its row's exponent of the
// input.
TEST_CASE("round_trip") {
  std::mt19937 rng(5);
  std::vector<float> input(8 * tile_elements);
  for (auto &value : input) {
    value = std::ldexp(std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng),
                       static_cast<int>(rng() % 12) - 6);
  }
  const auto tiles = arc::to_bfp8_b_tiles(std::span<const float>(input));
  const auto values = arc::from_bfp8_b_tiles(tiles);
  const auto again = arc::to_bfp8_b_tiles(std::span<const float>(values));
  INFO("Converting the de-quantized values must give the same tiles");
  REQUIRE(std::memcmp(again.data(), tiles.data(), tiles.size() * sizeof(tiles[0])) == 0);
  for (std::size_t i = 0; i < input.size(); ++i) {
    const auto exponent = tiles[i / tile_elements].bytes[i % tile_elements / 16];
    const double step = std::ldexp(1.0, exponent - 133);
    if (!(std::abs(static_cast<double>(input[i]) - values[i]) <= step)) {
      FAIL(std::format("Value {}: {} became {}, more than a step of {}", i, input[i], values[i],
                       step));
    }
  }
}

// ---- Mixed operations ----

// Random bfloat16 values from 0.5 to 4 with a random 7-bit stored
// significand, as test/compute's random_significands but positive, so that
// sums, differences, and products with bfp8_b values are exact in float32.
std::vector<float> random_bfloat16_values(std::mt19937 &rng, std::size_t count) {
  std::vector<float> values(count);
  for (auto &value : values) {
    const auto bits = rng();
    value = to_float(static_cast<bf16>((126 + bits % 3) << 7 | (bits >> 8 & 0x7f)));
  }
  return values;
}

// The outputs that run_ops packs for each input tile, in order.
enum op_output { copy_b, add_ab, sub_ba, mul_ba, matmul_ab, matmul_ba, copy_a, op_outputs };

void pack_section(const arc::circular_buffer<bf16> &out) {
  arc::tile_regs_commit();
  arc::tile_regs_wait();
  arc::cb_reserve_back(out, 1);
  arc::pack_tile(0, out);
  arc::cb_push_back(out, 1);
  arc::tile_regs_release();
}

// For each tile of `a` (bfloat16) and `b` (in `b_format`), runs copy, add,
// subtract, multiply, both matmuls, and copy again, each with its own init,
// so every init changes an unpacker's format. Returns the op_outputs tiles
// of each input tile in turn.
std::vector<bf16> run_ops(arc::queue &q, const std::vector<bf16> &a, const bytes &b,
                          arc::data_format b_format, arc::dst_accumulation accumulation) {
  const auto n_tiles = static_cast<std::uint32_t>(a.size() / tile_elements);
  const auto b_page = arc::tile_bytes(b_format);
  const std::uint32_t fp32 = accumulation == float32_dst;
  arc::buffer<bf16> a_dram(q, {.element_count = a.size(), .page_element_count = tile_elements});
  arc::buffer<std::uint8_t> b_dram(q, {.element_count = b.size(), .page_element_count = b_page});
  arc::buffer<bf16> out_dram(q, {.element_count = n_tiles * op_outputs * tile_elements,
                                 .page_element_count = tile_elements});
  std::vector<bf16> output(n_tiles * op_outputs * tile_elements, 0xffff);
  q.copy(std::span(a), a_dram);
  q.copy(std::span(b), b_dram);
  q.copy(std::span<const bf16>(output), out_dram);
  q.submit([&](arc::handler &h) {
    auto a_in = h.get_access(a_dram);
    auto b_in = h.get_access(b_dram);
    auto out_access = h.get_access(out_dram);
    arc::circular_buffer<bf16> cb_a(
        h, {.page_element_count = tile_elements, .page_count = 2, .cores = {core}});
    arc::circular_buffer<std::uint8_t> cb_b(
        h, {.page_element_count = b_page, .page_count = 2, .cores = {core}, .format = b_format});
    arc::circular_buffer<bf16> out(
        h, {.page_element_count = tile_elements, .page_count = 2, .cores = {core}});
    h.create_kernel<ops_reader>(reader_config, [=] {
      for (std::uint32_t t = 0; t < n_tiles; ++t) {
        arc::cb_reserve_back(cb_a, 1);
        arc::cb_reserve_back(cb_b, 1);
        arc::noc_async_read_page(t, a_in, cb_a);
        arc::noc_async_read_page(t, b_in, cb_b);
        arc::noc_async_read_barrier();
        arc::cb_push_back(cb_a, 1);
        arc::cb_push_back(cb_b, 1);
      }
    });
    h.create_kernel<ops_writer>(writer_config, [=] {
      for (std::uint32_t page = 0; page < n_tiles * op_outputs; ++page) {
        arc::cb_wait_front(out, 1);
        arc::noc_async_write_page(page, out_access, out);
        arc::noc_async_write_barrier();
        arc::cb_pop_front(out, 1);
      }
    });
    h.create_kernel<ops_compute>(compute_config, [=] {
      if (fp32 != 0) {
        arc::compute_kernel_hw_startup<arc::dst_accumulation::float32>(cb_a, cb_b, out);
      } else {
        arc::compute_kernel_hw_startup(cb_a, cb_b, out);
      }
      for (std::uint32_t t = 0; t < n_tiles; ++t) {
        arc::cb_wait_front(cb_a, 1);
        arc::cb_wait_front(cb_b, 1);
        arc::tile_regs_acquire();
        arc::copy_init(cb_b);
        arc::copy_tile(cb_b, 0, 0);
        pack_section(out);
        arc::tile_regs_acquire();
        arc::add_init(cb_a, cb_b);
        arc::add_tiles(cb_a, cb_b, 0, 0, 0);
        pack_section(out);
        arc::tile_regs_acquire();
        arc::sub_init(cb_b, cb_a);
        arc::sub_tiles(cb_b, cb_a, 0, 0, 0);
        pack_section(out);
        arc::tile_regs_acquire();
        arc::mul_init(cb_b, cb_a);
        arc::mul_tiles(cb_b, cb_a, 0, 0, 0);
        pack_section(out);
        arc::tile_regs_acquire();
        arc::matmul_init(cb_a, cb_b);
        arc::matmul_tiles(cb_a, cb_b, 0, 0, 0);
        pack_section(out);
        arc::tile_regs_acquire();
        arc::matmul_init(cb_b, cb_a);
        arc::matmul_tiles(cb_b, cb_a, 0, 0, 0);
        pack_section(out);
        arc::tile_regs_acquire();
        arc::copy_init(cb_a);
        arc::copy_tile(cb_a, 0, 0);
        pack_section(out);
        arc::cb_pop_front(cb_a, 1);
        arc::cb_pop_front(cb_b, 1);
      }
    });
  });
  q.copy(out_dram, std::span(output)).wait_and_throw();
  return output;
}

// The exact product of 32x32 tiles x and y, both in tiled order, at
// tiled index i.
double tile_product(std::span<const float> x, std::span<const float> y, std::size_t row,
                    std::size_t col) {
  double sum = 0;
  for (std::size_t k = 0; k < 32; ++k) {
    sum += static_cast<double>(x[matmul_host::tiled_index(row, k, 32)]) *
           y[matmul_host::tiled_index(k, col, 32)];
  }
  return sum;
}

// Copy, add, subtract, multiply, and matmul with a bfp8_b operand in either
// source and either DST mode. In both modes the bits must match a run with
// the de-quantized values in bfloat16 tiles. With a float32 DST, copy, add,
// subtract, and multiply are exact before the packer's rounding, and each
// matmul output is within one bfloat16 step of the exact product.
TEST_CASE("ops") {
  arc::queue q;
  std::mt19937 rng(41);
  constexpr std::size_t n_tiles = 2;
  const auto a_values = random_bfloat16_values(rng, n_tiles * tile_elements);
  const auto a = bfloat16_tiles(a_values);
  std::vector<float> b_input(n_tiles * tile_elements);
  for (auto &value : b_input) {
    value = std::uniform_real_distribution<float>(0.5f, 4.0f)(rng);
  }
  const auto b_tiles = arc::to_bfp8_b_tiles(std::span<const float>(b_input));
  const auto d = arc::from_bfp8_b_tiles(b_tiles);
  for (const auto accumulation : {arc::dst_accumulation::bfloat16, float32_dst}) {
    const bool fp32 = accumulation == float32_dst;
    const auto mode = fp32 ? "float32 DST" : "bfloat16 DST";
    INFO(mode);
    const auto output = run_ops(q, a, as_bytes(b_tiles), arc::data_format::bfp8_b, accumulation);
    const auto reference =
        run_ops(q, a, as_bytes(bfloat16_tiles(d)), arc::data_format::float16_b, accumulation);
    INFO("bfp8_b and bfloat16 operands must give the same results");
    CHECK(std::ranges::equal(output, reference));
    double worst_matmul = 0;
    for (std::size_t t = 0; t < n_tiles; ++t) {
      const std::span<const float> at(a_values.data() + t * tile_elements, tile_elements);
      const std::span<const float> dt(d.data() + t * tile_elements, tile_elements);
      const auto out = [&](op_output which, std::size_t i) {
        return output[(t * op_outputs + which) * tile_elements + i];
      };
      for (std::size_t i = 0; i < tile_elements; ++i) {
        const auto check = [&](op_output which, bf16 expected) {
          if (out(which, i) != expected) {
            FAIL(std::format("Tile {} output {} index {}: expected {:#06x}, got {:#06x}", t,
                             static_cast<int>(which), i, expected, out(which, i)));
          }
        };
        check(copy_b, exact_bfloat16(dt[i]));
        check(copy_a, a[t * tile_elements + i]);
        if (fp32) {
          check(add_ab, packed(at[i] + dt[i]));
          check(sub_ba, packed(dt[i] - at[i]));
          check(mul_ba, packed(dt[i] * at[i]));
          const auto row = i / 256 / 2 * 16 + i % 256 / 16;
          const auto col = i / 256 % 2 * 16 + i % 16;
          worst_matmul = std::max(
              {worst_matmul, bfloat16_steps(tile_product(at, dt, row, col), out(matmul_ab, i)),
               bfloat16_steps(tile_product(dt, at, row, col), out(matmul_ba, i))});
        }
      }
    }
    if (fp32) {
      std::println("float32 DST matmul: worst error {:.3f} bfloat16 steps", worst_matmul);
      REQUIRE(worst_matmul <= 1.0);
    }
  }
}

// ---- Matmul with bfp8_b weights ----

// Pearson correlation of `actual` with `exact`, in double.
double pcc(const std::vector<double> &exact, const std::vector<bf16> &actual) {
  const auto n = static_cast<double>(exact.size());
  double x_mean = 0, y_mean = 0;
  for (std::size_t i = 0; i < exact.size(); ++i) {
    x_mean += exact[i] / n;
    y_mean += to_float(actual[i]) / n;
  }
  double covariance = 0, x_variance = 0, y_variance = 0;
  for (std::size_t i = 0; i < exact.size(); ++i) {
    const double dx = exact[i] - x_mean, dy = to_float(actual[i]) - y_mean;
    covariance += dx * dy;
    x_variance += dx * dx;
    y_variance += dy * dy;
  }
  return covariance / std::sqrt(x_variance * y_variance);
}

// A 32 x (Kt * 32) bfloat16 activation from [0, 1) by (Kt * 32) x 128 bfp8_b
// weights, in each DST mode. Each run must give the same bits as bfloat16
// weights holding the de-quantized values.
// - Weights from [0, 1) keep every output far from zero, so its error in
//   bfloat16 steps is meaningful: with a float32 DST every output must be
//   within one step of the exact product with the de-quantized weights.
// - Weights from [-1, 1), like a model's, center the outputs on zero, where
//   PCC measures the error against the output's spread. PCC must be at least
//   0.9999 with a float32 DST and 0.999 with a bfloat16 DST. The PCC against
//   the product with the unquantized weights shows what bfp8_b costs.
void matmul_case(std::uint32_t Kt) {
  arc::queue q;
  constexpr std::uint32_t Nt = 4;
  const std::size_t M = 32, K = Kt * 32, N = Nt * 32;
  const auto a = matmul_host::random_vector(M * K, 61, 0.0f);
  const auto a_tiled = matmul_host::tilize(a, M, K);
  for (const float low : {0.0f, -1.0f}) {
    const bool signed_weights = low < 0;
    std::mt19937 rng(62);
    std::vector<float> weights(K * N);
    std::vector<float> weights_tiled(K * N);
    for (std::size_t r = 0; r < K; ++r) {
      for (std::size_t c = 0; c < N; ++c) {
        weights[r * N + c] = std::uniform_real_distribution<float>(low, 1.0f)(rng);
        weights_tiled[matmul_host::tiled_index(r, c, N)] = weights[r * N + c];
      }
    }
    const auto b_tiles = arc::to_bfp8_b_tiles(std::span<const float>(weights_tiled));
    // The de-quantized weights, which bfloat16 holds exactly.
    const auto d_tiled = bfloat16_tiles(arc::from_bfp8_b_tiles(b_tiles));
    const auto exact = matmul_host::exact_matmul(a, matmul_host::untilize(d_tiled, K, N), M, N, K);
    const auto unquantized = matmul_host::exact_matmul(a, weights, M, N, K);
    const auto run = [&](const std::vector<std::uint8_t> &b, arc::data_format format,
                         arc::dst_accumulation accumulation) {
      return matmul_host::untilize(run_matmul_row(q, a_tiled, b, format, 1, Kt, Nt, accumulation),
                                   M, N);
    };
    for (const auto accumulation : {arc::dst_accumulation::bfloat16, float32_dst}) {
      const bool fp32 = accumulation == float32_dst;
      const auto output = run(as_bytes(b_tiles), arc::data_format::bfp8_b, accumulation);
      const auto reference = run(as_bytes(d_tiled), arc::data_format::float16_b, accumulation);
      const auto label = fp32 ? "float32" : "bfloat16";
      INFO(std::format("Weights from [{}, 1), {} DST", low, label));
      INFO("bfp8_b and bfloat16 weights must give the same results");
      CHECK(std::ranges::equal(output, reference));
      if (signed_weights) {
        const double p = pcc(exact, output);
        std::println("K = {} tiles, weights in [-1, 1), {} DST: PCC {:.6f}, against unquantized "
                     "weights {:.6f}",
                     Kt, label, p, pcc(unquantized, output));
        CHECK(p >= (fp32 ? 0.9999 : 0.999));
      } else {
        const auto e = errors_against(exact, output);
        std::println("K = {} tiles, weights in [0, 1), {} DST: error {:.3f} mean, {:.3f} max "
                     "bfloat16 steps",
                     Kt, label, e.mean, e.max);
        if (fp32) {
          INFO("A float32 DST output must be within one bfloat16 step of the exact product");
          CHECK(e.max <= 1.0);
        }
      }
    }
  }
}

// The K of SmolLM2's projections: 576 (hidden) and 1536 (MLP).
TEST_CASE("matmul_k18") { matmul_case(18); }
TEST_CASE("matmul_k48") { matmul_case(48); }

// Tile operations may read other circular buffers than their init named, in
// the same formats, as tt-metal allows. The result must not change.
TEST_CASE("other_buffers") {
  arc::queue q;
  constexpr std::uint32_t Kt = 4, Nt = 2;
  const auto a = matmul_host::random_vector(32 * Kt * 32, 81, -0.5f);
  const auto weights = matmul_host::random_vector(Kt * 32 * Nt * 32, 82, -0.5f);
  std::vector<float> weights_float(weights.size());
  std::ranges::transform(weights, weights_float.begin(), to_float);
  const auto b_tiles = arc::to_bfp8_b_tiles(std::span<const float>(weights_float));
  for (const auto format : {arc::data_format::float16_b, arc::data_format::bfp8_b}) {
    const auto b = format == arc::data_format::bfp8_b ? as_bytes(b_tiles) : as_bytes(weights);
    INFO((format == arc::data_format::bfp8_b ? "bfp8_b weights" : "bfloat16 weights"));
    CHECK(std::ranges::equal(run_matmul_row(q, a, b, format, 1, Kt, Nt, float32_dst, true),
                             run_matmul_row(q, a, b, format, 1, Kt, Nt, float32_dst)));
  }
}

// Resident weights: the host uploads bfp8_b weights into a sharded L1
// buffer, and each core multiplies bfloat16 activations by its own block
// through a backed circular buffer, whose format defaults to bfp8_b from its
// element type. Core nt holds output column nt's Kt tiles and writes output
// tile nt. The result must match the same weights streamed from DRAM, bit for
// bit, whose accuracy matmul_k18 checks. A backed buffer that names a format
// its pages do not hold is rejected.
TEST_CASE("backed_matmul") {
  arc::queue q;
  constexpr std::uint32_t Kt = 18, Nt = 2, tiles = Kt * Nt;
  const std::size_t M = 32, K = Kt * 32, N = Nt * 32;
  const arc::core_set cores{core, {1, 0}};
  const auto a = matmul_host::random_vector(M * K, 71, 0.0f);
  const auto a_tiled = matmul_host::tilize(a, M, K);
  std::mt19937 rng(72);
  std::vector<float> weights_tiled(K * N);
  for (auto &value : weights_tiled) {
    value = std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng);
  }
  // Tile kt * Nt + nt is tile (kt, nt), as run_matmul_row reads them. The sharded
  // buffer's page nt * Kt + kt puts column nt's tiles on core nt.
  const auto b_tiles = arc::to_bfp8_b_tiles(std::span<const float>(weights_tiled));
  std::vector<arc::bfp8_b_tile> b_sharded(tiles);
  for (std::uint32_t kt = 0; kt < Kt; ++kt) {
    for (std::uint32_t nt = 0; nt < Nt; ++nt) {
      b_sharded[nt * Kt + kt] = b_tiles[kt * Nt + nt];
    }
  }
  arc::buffer<arc::bfp8_b_tile> resident(q, {.element_count = tiles,
                                             .page_element_count = 1,
                                             .location = arc::address_space::l1,
                                             .layout = arc::layout::sharded,
                                             .cores = cores});
  q.copy(std::span(b_sharded), resident).wait_and_throw();

  arc::buffer<bf16> a_dram(q, {.element_count = a.size(), .page_element_count = tile_elements});
  arc::buffer<bf16> out_dram(
      q, {.element_count = Nt * tile_elements, .page_element_count = tile_elements});
  std::vector<bf16> output(Nt * tile_elements, 0xffff);
  q.copy(std::span(a_tiled), a_dram);
  q.copy(std::span<const bf16>(output), out_dram);
  q.submit([&](arc::handler &h) {
    auto a_in = h.get_access(a_dram);
    auto out_access = h.get_access(out_dram);
    arc::circular_buffer<bf16> in0(
        h, {.page_element_count = tile_elements, .page_count = 2, .cores = cores});
    arc::circular_buffer<arc::bfp8_b_tile> in1(h, arc::backed_by, resident,
                                               {.page_count = Kt, .filled = true});
    arc::circular_buffer<bf16> out(
        h, {.page_element_count = tile_elements, .page_count = 1, .cores = cores});
    h.create_kernel<backed_reader>({.cores = cores,
                                    .processor = arc::data_movement_processor::riscv_0,
                                    .noc = arc::noc::noc_0},
                                   [=] {
                                     for (std::uint32_t kt = 0; kt < Kt; ++kt) {
                                       arc::cb_reserve_back(in0, 1);
                                       arc::noc_async_read_page(kt, a_in, in0);
                                       arc::noc_async_read_barrier();
                                       arc::cb_push_back(in0, 1);
                                     }
                                   });
    h.create_kernel<backed_writer>({.cores = cores,
                                    .processor = arc::data_movement_processor::riscv_1,
                                    .noc = arc::noc::noc_1},
                                   [=] {
                                     arc::cb_wait_front(out, 1);
                                     arc::noc_async_write_page(arc::this_core().index, out_access,
                                                               out);
                                     arc::noc_async_write_barrier();
                                     arc::cb_pop_front(out, 1);
                                   });
    h.create_kernel<backed_compute>(arc::compute_config{.cores = cores}, [=] {
      arc::compute_kernel_hw_startup<arc::src_order::reverse, arc::dst_accumulation::float32>(
          in0, in1, out);
      arc::matmul_init(in0, in1);
      arc::cb_wait_front(in1, Kt);
      arc::tile_regs_acquire();
      for (std::uint32_t kt = 0; kt < Kt; ++kt) {
        arc::cb_wait_front(in0, 1);
        arc::matmul_tiles(in0, in1, 0, kt, 0);
        arc::cb_pop_front(in0, 1);
      }
      arc::tile_regs_commit();
      arc::tile_regs_wait();
      arc::cb_reserve_back(out, 1);
      arc::pack_tile(0, out);
      arc::cb_push_back(out, 1);
      arc::tile_regs_release();
      arc::cb_pop_front(in1, Kt);
    });
  });
  q.copy(out_dram, std::span(output)).wait_and_throw();
  const auto streamed = run_matmul_row(q, a_tiled, as_bytes(b_tiles), arc::data_format::bfp8_b, 1,
                                       Kt, Nt, float32_dst);
  INFO("Resident weights must give the same results as streamed ones");
  REQUIRE(std::ranges::equal(output, streamed));
  arc::buffer<bf16> bfloat16_pages(q, {.element_count = tile_elements,
                                       .page_element_count = tile_elements,
                                       .location = arc::address_space::l1,
                                       .cores = {core}});
  CHECK_THROWS_MATCHES(q.submit([&](arc::handler &h) {
    arc::circular_buffer<bf16> cb(h, arc::backed_by, bfloat16_pages,
                                  {.page_count = 1, .format = arc::data_format::bfp8_b});
  }),
                       std::invalid_argument,
                       arc_test::message_contains("one tile of its format, 1088 bytes, not 2048"));
}

// ---- Rejected uses ----

// A circular buffer that names a format must have pages of one tile of it.
TEST_CASE("format_rejected") {
  arc::queue q;
  REQUIRE_THROWS_MATCHES(
      q.submit([&](arc::handler &h) {
        arc::circular_buffer<bf16> cb(h, {.page_element_count = tile_elements,
                                          .page_count = 2,
                                          .format = arc::data_format::bfp8_b});
      }),
      std::invalid_argument,
      arc_test::message_contains("one tile of its format, 1088 bytes, not 2048"));
}

// The packer writes bfloat16 tiles only.
TEST_CASE("pack_rejected", "[simulator_traps]") {
  arc::queue q;
  REQUIRE_THROWS_MATCHES(
      q.submit([&](arc::handler &h) {
         arc::circular_buffer<bf16> in(
             h, {.page_element_count = tile_elements, .page_count = 2, .cores = {core}});
         arc::circular_buffer<arc::bfp8_b_tile> out(
             h, {.page_element_count = 1, .page_count = 2, .cores = {core}});
         h.create_kernel<pack_rejected_compute>(compute_config,
                                                [=] { arc::compute_kernel_hw_startup(in, out); });
       }).wait_and_throw(),
      std::runtime_error, arc_test::message_contains("failed: invalid argument"));
}

// An operand whose format differs from the one its init named fails, rather
// than unpacking with the wrong format. Unpack and math stop at matmul_tiles,
// and pack, which checks only the init, waits in tile_regs_wait. Launch then
// resets the core: the next test on it must pass.
TEST_CASE("format_mismatch", "[simulator_traps]") {
  arc::queue q;
  REQUIRE_THROWS_MATCHES(
      q.submit([&](arc::handler &h) {
         arc::circular_buffer<bf16> a(
             h, {.page_element_count = tile_elements, .page_count = 2, .cores = {core}});
         arc::circular_buffer<arc::bfp8_b_tile> b(
             h, {.page_element_count = 1, .page_count = 2, .cores = {core}});
         arc::circular_buffer<bf16> out(
             h, {.page_element_count = tile_elements, .page_count = 2, .cores = {core}});
         h.create_kernel<format_mismatch_compute>(compute_config, [=] {
           arc::compute_kernel_hw_startup<arc::src_order::reverse>(a, a, out);
           arc::matmul_init(a, a);
           arc::tile_regs_acquire();
           arc::matmul_tiles(a, b, 0, 0, 0);
           arc::tile_regs_commit();
           arc::tile_regs_wait();
           arc::pack_tile(0, out);
           arc::tile_regs_release();
         });
       }).wait_and_throw(),
      std::runtime_error, arc_test::message_contains("failed: compute operation without its init"));
}

} // namespace
