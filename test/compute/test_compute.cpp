// Compute-kernel cases beyond test/custom_sfpi_add, test/eltwise_binary, and
// test/matmul_single_core: two tiles per reservation, SFPU subtract and
// multiply, SFPU float operands, clamps, and register reuse, FPU add,
// subtract, and multiply with mixed signs, FPU ops mixed with copies, matmul
// of non-square matrices with exact results, partial sums reloaded through a
// circular buffer that shares pages, exp against a bit-exact model,
// repeated launches, and rejected kernels.
#include "../common/arc_catch.hpp"
#include "../common/matmul_host.hpp"
#include "../common/tile_matmul.hpp"

#include <algorithm>
#include <arc/arc.hpp>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <print>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using bf16 = arc::bfloat16;
constexpr arc::core_coord core{0, 0};
constexpr std::size_t tile_elements = 32 * 32;
constexpr auto float32_dst = arc::dst_accumulation::float32;

bf16 to_bfloat16(float value) {
  return static_cast<bf16>(std::bit_cast<std::uint32_t>(value) >> 16);
}

using matmul_host::to_float;

// Names of the kernels that test cases create. A kernel name declared inside
// a function mangles with the function's name, and a TEST_CASE function has
// different names on the host and the device. A helper such as run_matmul
// has one name on both, so its kernel names stay inside it.
struct scalars_reader;
struct scalars_writer;
struct scalars_compute;
struct matmul_reload_reader;
struct matmul_reload_writer;
struct matmul_reload_compute;
struct dram_compute;
struct fp32_sfpu_reader;
struct fp32_sfpu_writer;
struct fp32_sfpu_compute;
struct fp32_dst_compute;
struct dst_compute;
struct missing_init_compute;
struct matmul_missing_init_compute;
struct exp_mixed_reader;
struct exp_mixed_writer;
struct exp_mixed_compute;
struct exp_live_compute;
struct exp_in_faces_compute;
struct exp_missing_init_compute;

const arc::data_movement_config reader_config{
    .cores = {core}, .processor = arc::data_movement_processor::riscv_0, .noc = arc::noc::noc_0};
const arc::data_movement_config writer_config{
    .cores = {core}, .processor = arc::data_movement_processor::riscv_1, .noc = arc::noc::noc_1};
const arc::compute_config compute_config{.cores = {core}};

// Reads tiles in pairs, so each reservation, wait, and pack covers two pages.
// For each pair (x, y) it writes x * y - x and x - y.
void pair_ops(arc::queue &q, float offset) {
  constexpr std::size_t n_tiles = 8;
  const arc::buffer_config dram_config{.element_count = n_tiles * tile_elements,
                                       .page_element_count = tile_elements,
                                       .location = arc::address_space::dram,
                                       .layout = arc::layout::interleaved};
  arc::buffer<bf16> src(q, dram_config);
  arc::buffer<bf16> dst(q, dram_config);
  const arc::circular_buffer_config cb_config{
      .page_element_count = tile_elements, .page_count = 4, .cores = {core}};

  std::vector<bf16> input(n_tiles * tile_elements);
  // NaN, so an element the kernels do not write fails the check.
  std::vector<bf16> output(input.size(), 0xffff);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = to_bfloat16(static_cast<float>(i % 29) / 8.0f - 1.5f + offset);
  }
  q.copy(std::span<const bf16>(input), src);
  q.copy(std::span<const bf16>(output), dst);

  q.submit([&](arc::handler &h) {
    auto in_dram = h.get_access(src);
    auto out_dram = h.get_access(dst);
    arc::circular_buffer<bf16> in(h, cb_config);
    arc::circular_buffer<bf16> out(h, cb_config);
    h.create_kernel<struct pair_reader>(reader_config, [=] {
      for (std::size_t i = 0; i < n_tiles; i += 2) {
        arc::cb_reserve_back(in, 2);
        arc::noc_async_read_page(i, in_dram, in, 0);
        arc::noc_async_read_page(i + 1, in_dram, in, 1);
        arc::noc_async_read_barrier();
        arc::cb_push_back(in, 2);
      }
    });
    h.create_kernel<struct pair_writer>(writer_config, [=] {
      for (std::size_t i = 0; i < n_tiles; i += 2) {
        arc::cb_wait_front(out, 2);
        arc::noc_async_write_page(i, out_dram, out, 0);
        arc::noc_async_write_page(i + 1, out_dram, out, 1);
        arc::noc_async_write_barrier();
        arc::cb_pop_front(out, 2);
      }
    });
    h.create_kernel<struct pair_compute>(compute_config, [=] {
      arc::compute_kernel_hw_startup(in, out);
      arc::copy_init(in);
      for (std::size_t i = 0; i < n_tiles; i += 2) {
        arc::cb_wait_front(in, 2);
        arc::tile_regs_acquire();
        arc::copy_tile(in, 0, 0);
        arc::copy_tile(in, 1, 1);
        arc::sfpu::for_each_face(0, 1, 0,
                                 [](std::uint32_t x_row, std::uint32_t y_row, std::uint32_t) {
                                   for (std::uint32_t r = 0; r < arc::sfpu::rows_per_face; ++r) {
                                     arc::sfpu::vfloat x = arc::sfpu::dst_reg[x_row + r];
                                     arc::sfpu::vfloat y = arc::sfpu::dst_reg[y_row + r];
                                     arc::sfpu::dst_reg[x_row + r] = x * y - x;
                                     arc::sfpu::dst_reg[y_row + r] = x - y;
                                   }
                                 });
        arc::tile_regs_commit();
        arc::tile_regs_wait();
        arc::cb_reserve_back(out, 2);
        arc::pack_tile(0, out);
        arc::pack_tile(1, out);
        arc::cb_push_back(out, 2);
        arc::cb_pop_front(in, 2);
        arc::tile_regs_release();
      }
    });
  });
  q.copy(dst, std::span(output)).wait_and_throw();

  for (std::size_t i = 0; i < input.size(); ++i) {
    const auto tile = i / tile_elements, element = i % tile_elements;
    const auto pair = tile - tile % 2;
    const float x = to_float(input[pair * tile_elements + element]);
    const float y = to_float(input[(pair + 1) * tile_elements + element]);
    const float expected = tile % 2 == 0 ? x * y - x : x - y;
    const float actual = to_float(output[i]);
    // Written so that a NaN fails.
    if (!(std::abs(expected - actual) <= 1e-2f * std::abs(expected) + 1e-2f)) {
      FAIL(std::format("Mismatch at {}: expected {}, got {}", i, expected, actual));
    }
  }
}

// Runs the kernel twice in one process, so the second launch starts from the
// state the first left on the core.
TEST_CASE("ops") {
  arc::queue q;
  pair_ops(q, 0.0f);
  pair_ops(q, 0.25f);
}

// Input tiles for the FPU cases: multiples of 1/8 in [-2.5, 2], so sums and
// differences are exact in bfloat16. `seed` varies the values per input.
std::vector<bf16> binary_input(std::size_t n_tiles, std::size_t seed) {
  std::vector<bf16> values(n_tiles * tile_elements);
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = to_bfloat16(static_cast<float>((i * (2 * seed + 1) + seed) % 37) / 8.0f - 2.5f);
  }
  return values;
}

// Written so that a NaN fails.
bool close(float expected, float actual) {
  return std::abs(expected - actual) <= 1e-2f * std::abs(expected) + 1e-2f;
}

void require_close(float expected, float actual, std::size_t index) {
  if (!close(expected, actual)) {
    FAIL(std::format("Mismatch at {}: expected {}, got {}", index, expected, actual));
  }
}

// What the run_binary compute kernel does with each step's tiles.
enum binary_case : std::uint32_t {
  // From tile pairs (a0, a1) and (b0, b1), write a0 + b1, a1 - b0, and a1 * b1.
  mixed_ops,
  // From tiles a and b, write a, a + b, b, and a + a * b.
  ops_after_copy,
  // With one mul_init before the loop, write a_t * b_t into DST tile t for
  // every tile t of a DST half.
  multiply_block,
};

// Runs `test_case` on tiles from inputs `a` and `b`, read `per_step` tiles at
// a time, and returns the `outputs_per_step` DST tiles it packs per step.
std::vector<bf16> run_binary(arc::queue &q, const std::vector<bf16> &a, const std::vector<bf16> &b,
                             binary_case test_case, std::uint32_t per_step,
                             std::uint32_t outputs_per_step,
                             arc::dst_accumulation accumulation = arc::dst_accumulation::bfloat16) {
  // The kernels capture these, so they have the same width on host and device.
  const auto n_tiles = static_cast<std::uint32_t>(a.size() / tile_elements);
  const std::uint32_t n_outputs = n_tiles / per_step * outputs_per_step;
  const std::uint32_t mode = test_case;
  const std::uint32_t fp32 = accumulation == arc::dst_accumulation::float32;
  const arc::buffer_config in_config{.element_count = a.size(),
                                     .page_element_count = tile_elements,
                                     .location = arc::address_space::dram,
                                     .layout = arc::layout::interleaved};
  arc::buffer<bf16> a_dram(q, in_config);
  arc::buffer<bf16> b_dram(q, in_config);
  arc::buffer<bf16> out_dram(q, {.element_count = n_outputs * tile_elements,
                                 .page_element_count = tile_elements,
                                 .location = arc::address_space::dram,
                                 .layout = arc::layout::interleaved});
  const arc::circular_buffer_config in_cb{
      .page_element_count = tile_elements, .page_count = 2 * per_step, .cores = {core}};
  // NaN, so a tile the kernel does not write fails the check, whatever an
  // earlier run left in DRAM.
  std::vector<bf16> output(n_outputs * tile_elements, 0xffff);
  q.copy(std::span<const bf16>(a), a_dram);
  q.copy(std::span<const bf16>(b), b_dram);
  q.copy(std::span<const bf16>(output), out_dram);

  q.submit([&](arc::handler &h) {
    auto a_in = h.get_access(a_dram);
    auto b_in = h.get_access(b_dram);
    auto out_dram_access = h.get_access(out_dram);
    arc::circular_buffer<bf16> in0(h, in_cb);
    arc::circular_buffer<bf16> in1(h, in_cb);
    arc::circular_buffer<bf16> out(
        h, {.page_element_count = tile_elements, .page_count = outputs_per_step, .cores = {core}});
    h.create_kernel<struct binary_reader>(reader_config, [=] {
      for (std::uint32_t i = 0; i < n_tiles; i += per_step) {
        arc::cb_reserve_back(in0, per_step);
        arc::cb_reserve_back(in1, per_step);
        for (std::uint32_t t = 0; t < per_step; ++t) {
          arc::noc_async_read_page(i + t, a_in, in0, t);
          arc::noc_async_read_page(i + t, b_in, in1, t);
        }
        arc::noc_async_read_barrier();
        arc::cb_push_back(in0, per_step);
        arc::cb_push_back(in1, per_step);
      }
    });
    h.create_kernel<struct binary_writer>(writer_config, [=] {
      for (std::uint32_t i = 0; i < n_outputs; i += outputs_per_step) {
        arc::cb_wait_front(out, outputs_per_step);
        for (std::uint32_t t = 0; t < outputs_per_step; ++t) {
          arc::noc_async_write_page(i + t, out_dram_access, out, t);
        }
        arc::noc_async_write_barrier();
        arc::cb_pop_front(out, outputs_per_step);
      }
    });
    h.create_kernel<struct binary_compute>(compute_config, [=] {
      if (fp32 != 0) {
        arc::compute_kernel_hw_startup<arc::dst_accumulation::float32>(in0, in1, out);
      } else {
        arc::compute_kernel_hw_startup(in0, in1, out);
      }
      if (mode == multiply_block) {
        arc::mul_init(in0, in1);
      }
      for (std::uint32_t i = 0; i < n_tiles; i += per_step) {
        arc::cb_wait_front(in0, per_step);
        arc::cb_wait_front(in1, per_step);
        arc::tile_regs_acquire();
        if (mode == mixed_ops) {
          arc::add_init(in0, in1);
          arc::add_tiles(in0, in1, 0, 1, 0);
          arc::sub_init(in0, in1);
          arc::sub_tiles(in0, in1, 1, 0, 1);
          arc::mul_init(in0, in1);
          arc::mul_tiles(in0, in1, 1, 1, 2);
        } else if (mode == multiply_block) {
          for (std::uint32_t t = 0; t < per_step; ++t) {
            arc::mul_tiles(in0, in1, t, t, t);
          }
        } else {
          // Each init must undo what the other op's init set. The multiply
          // adds to the copy of a already in DST tile 3.
          arc::copy_init(in0);
          arc::copy_tile(in0, 0, 0);
          arc::add_init(in0, in1);
          arc::add_tiles(in0, in1, 0, 0, 1);
          arc::copy_init(in1);
          arc::copy_tile(in1, 0, 2);
          arc::copy_init(in0);
          arc::copy_tile(in0, 0, 3);
          arc::mul_init(in0, in1);
          arc::mul_tiles(in0, in1, 0, 0, 3);
        }
        arc::tile_regs_commit();
        arc::tile_regs_wait();
        arc::cb_reserve_back(out, outputs_per_step);
        for (std::uint32_t t = 0; t < outputs_per_step; ++t) {
          arc::pack_tile(t, out);
        }
        arc::cb_push_back(out, outputs_per_step);
        arc::cb_pop_front(in0, per_step);
        arc::cb_pop_front(in1, per_step);
        arc::tile_regs_release();
      }
    });
  });
  q.copy(out_dram, std::span(output)).wait_and_throw();
  return output;
}

// Takes tiles in pairs from each input, so the ops read tiles 0 and 1 past
// the front, and switches between add, subtract, and multiply within one
// acquire.
void binary_ops(arc::queue &q, std::size_t seed) {
  constexpr std::size_t n_tiles = 8;
  const auto a = binary_input(n_tiles, seed);
  const auto b = binary_input(n_tiles, seed + 1);
  const auto output = run_binary(q, a, b, mixed_ops, 2, 3);
  for (std::size_t i = 0; i < output.size(); ++i) {
    const auto step = i / (3 * tile_elements), op = i / tile_elements % 3, e = i % tile_elements;
    const auto x = [&](const std::vector<bf16> &v, std::size_t t) {
      return to_float(v[(2 * step + t) * tile_elements + e]);
    };
    const float expected = op == 0   ? x(a, 0) + x(b, 1)
                           : op == 1 ? x(a, 1) - x(b, 0)
                                     : x(a, 1) * x(b, 1);
    require_close(expected, to_float(output[i]), i);
  }
}

// Runs the FPU ops twice in one process, so the second launch starts from the
// state the first left on the core.
TEST_CASE("binary_ops") {
  arc::queue q;
  binary_ops(q, 0);
  binary_ops(q, 3);
}

// A bfloat16 with a zero exponent field is denormal, and FPU math reads it
// as zero.
float flushed(bf16 value) { return (value & 0x7f80) == 0 ? 0.0f : to_float(value); }

// Mixes copies and FPU ops in one kernel, each after its own init. Every add
// is exact, so its bits must match. The first elements add denormals, which
// tt-metal's FPU add reads as zero. If add_init left copy_init's zero flag
// set, 0x0080 + 0x8001 would give 0 instead of 0x0080 (hardware and ttsim
// agree).
TEST_CASE("binary_after_copy") {
  arc::queue q;
  constexpr std::size_t n_tiles = 4;
  auto a = binary_input(n_tiles, 5);
  auto b = binary_input(n_tiles, 6);
  const bf16 denormal_pairs[][2] = {
      {0x0001, 0x0080}, {0x8001, 0x8080}, {0x007f, 0x0100}, {0x0001, 0x0001}, {0x0080, 0x8001},
  };
  for (std::size_t i = 0; i < std::size(denormal_pairs); ++i) {
    a[i] = denormal_pairs[i][0];
    b[i] = denormal_pairs[i][1];
  }
  const auto output = run_binary(q, a, b, ops_after_copy, 1, 4);
  for (std::size_t i = 0; i < output.size(); ++i) {
    const auto tile = i / (4 * tile_elements), op = i / tile_elements % 4, e = i % tile_elements;
    const bf16 x = a[tile * tile_elements + e];
    const bf16 y = b[tile * tile_elements + e];
    if (op == 1) {
      const bf16 expected = to_bfloat16(flushed(x) + flushed(y));
      if (output[i] != expected) {
        FAIL(std::format("Mismatch at {}: {:#06x} + {:#06x} gave {:#06x}, expected {:#06x}", i, x,
                         y, output[i], expected));
      }
      continue;
    }
    const float expected = op == 0   ? to_float(x)
                           : op == 2 ? to_float(y)
                                     : to_float(x) + to_float(x) * to_float(y);
    require_close(expected, to_float(output[i]), i);
  }
}

// Multiplies tiles whose significands use all 8 bits, so a multiply that
// skips fidelity phases misses the tolerance. Each step multiplies a whole DST
// half, eight tiles, after a single mul_init.
TEST_CASE("multiply_block") {
  arc::queue q;
  constexpr std::size_t n_tiles = 16;
  std::mt19937 rng(11);
  const auto random_input = [&] {
    std::vector<bf16> values(n_tiles * tile_elements);
    for (auto &value : values) {
      // Sign, exponent 126 to 128, and a random 7-bit stored significand.
      const auto bits = rng();
      value = static_cast<bf16>((bits & 0x8000) | (126 + bits % 3) << 7 | (bits >> 8 & 0x7f));
    }
    return values;
  };
  const auto a = random_input();
  const auto b = random_input();
  const auto output = run_binary(q, a, b, multiply_block, 8, 8);
  for (std::size_t i = 0; i < output.size(); ++i) {
    const float expected = to_float(a[i]) * to_float(b[i]);
    const float actual = to_float(output[i]);
    // With all four phases the products stay within 2^-6 of exact (worst
    // 1.1% on hardware and ttsim); the first phase alone is off by up to 5.9%.
    if (!(std::abs(expected - actual) <= std::abs(expected) / 64)) {
      FAIL(std::format("Mismatch at {}: expected {}, got {}", i, expected, actual));
    }
  }
}

// What test_sfpu_scalars writes into each of DST tiles 0 to 7.
enum scalar_case : std::uint32_t {
  // clamp(x, -0.75, 1.3): bounds in borrowed registers, one not exact in
  // bfloat16.
  clamp_borrowed,
  // clamp(x, 0, 1): bounds in the constant registers.
  clamp_constant,
  // (x * (1 + 2^-13) - x) * 8192, which is x only if the constant keeps its
  // low 16 bits.
  low_bits,
  // y = -0.375; y = (2 - x) * y; y = y - 1; 0.1 - -1 * y + 0
  mixed,
  // clamp(x, -0.75, 1.3) - x, which shows whether clamp changed x.
  clamp_keeps_input,
  // clamp(x, -1, 0.5) - x: SFPSWAP gets LREG11 as a bound, and the
  // subtraction then reads -1 from LREG11.
  clamp_minus_one,
  // a = x; b = std::move(a); a = b; c = a; c = 0.25; a + b + c
  moved_from,
  // ((((x * 0.5 - 1.25) * x + 0.375) * x + 2) * x - 0.1), with five other
  // values live, so it fits only if each step reuses its temporary's register.
  horner,
  scalar_case_count,
};

float scalar_case_expected(scalar_case expression, float x) {
  switch (expression) {
  case clamp_borrowed:
    return std::clamp(x, -0.75f, 1.3f);
  case clamp_constant:
    return std::clamp(x, 0.0f, 1.0f);
  case low_bits:
    return x;
  case mixed:
    return 0.1f + ((2.0f - x) * -0.375f - 1.0f);
  case clamp_keeps_input:
    return std::clamp(x, -0.75f, 1.3f) - x;
  case clamp_minus_one:
    return std::clamp(x, -1.0f, 0.5f) - x;
  case moved_from:
    return 2.0f * x + 0.25f;
  default:
    return (((x * 0.5f - 1.25f) * x + 0.375f) * x + 2.0f) * x - 0.1f;
  }
}

// The expressions above, on inputs from -2.5 to 2.5 in steps of 1/16, which
// lie below, inside, and above every clamp range. Element 0 of each tile is
// -0.0, which every clamp here must turn into exactly 0x0000.
TEST_CASE("sfpu_scalars") {
  arc::queue q;
  constexpr std::uint32_t n_tiles = 2;
  constexpr std::uint32_t outputs_per_tile = scalar_case_count;
  std::vector<bf16> input(n_tiles * tile_elements);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = i % tile_elements == 0
                   ? bf16{0x8000}
                   : to_bfloat16(static_cast<float>(static_cast<int>(i % 81) - 40) / 16.0f);
  }
  // NaN, so a tile the kernel does not write fails the check.
  std::vector<bf16> output(outputs_per_tile * input.size(), 0xffff);

  const arc::buffer_config dram_config{.element_count = input.size(),
                                       .page_element_count = tile_elements,
                                       .location = arc::address_space::dram,
                                       .layout = arc::layout::interleaved};
  arc::buffer<bf16> src(q, dram_config);
  arc::buffer<bf16> dst(q, {.element_count = output.size(),
                            .page_element_count = tile_elements,
                            .location = arc::address_space::dram,
                            .layout = arc::layout::interleaved});
  q.copy(std::span<const bf16>(input), src);
  q.copy(std::span<const bf16>(output), dst);

  q.submit([&](arc::handler &h) {
    auto in_dram = h.get_access(src);
    auto out_dram = h.get_access(dst);
    arc::circular_buffer<bf16> in(
        h, {.page_element_count = tile_elements, .page_count = 2, .cores = {core}});
    arc::circular_buffer<bf16> out(
        h, {.page_element_count = tile_elements, .page_count = outputs_per_tile, .cores = {core}});
    h.create_kernel<scalars_reader>(reader_config, [=] {
      for (std::uint32_t i = 0; i < n_tiles; ++i) {
        arc::cb_reserve_back(in, 1);
        arc::noc_async_read_page(i, in_dram, in);
        arc::noc_async_read_barrier();
        arc::cb_push_back(in, 1);
      }
    });
    h.create_kernel<scalars_writer>(writer_config, [=] {
      for (std::uint32_t i = 0; i < n_tiles * outputs_per_tile; i += outputs_per_tile) {
        arc::cb_wait_front(out, outputs_per_tile);
        for (std::uint32_t t = 0; t < outputs_per_tile; ++t) {
          arc::noc_async_write_page(i + t, out_dram, out, t);
        }
        arc::noc_async_write_barrier();
        arc::cb_pop_front(out, outputs_per_tile);
      }
    });
    h.create_kernel<scalars_compute>(compute_config, [=] {
      using arc::sfpu::dst_reg;
      using arc::sfpu::vfloat;
      // Calls expression(x) for each row of DST tile `tile` and stores the
      // result in place.
      const auto apply = [](std::uint32_t tile, auto expression) {
        arc::sfpu::for_each_face(tile, [&](std::uint32_t row) {
          for (std::uint32_t r = 0; r < arc::sfpu::rows_per_face; ++r) {
            vfloat x = dst_reg[row + r];
            dst_reg[row + r] = expression(x);
          }
        });
      };
      arc::compute_kernel_hw_startup(in, out);
      arc::copy_init(in);
      for (std::uint32_t i = 0; i < n_tiles; ++i) {
        arc::cb_wait_front(in, 1);
        arc::tile_regs_acquire();
        for (std::uint32_t t = 0; t < outputs_per_tile; ++t) {
          arc::copy_tile(in, 0, t);
        }
        apply(clamp_borrowed,
              [](const vfloat &x) noexcept { return arc::sfpu::clamp(x, -0.75f, 1.3f); });
        apply(clamp_constant,
              [](const vfloat &x) noexcept { return arc::sfpu::clamp(x, 0.0f, 1.0f); });
        apply(low_bits,
              [](const vfloat &x) noexcept { return (x * 1.0001220703125f - x) * 8192.0f; });
        apply(mixed, [](const vfloat &x) noexcept {
          vfloat y = -0.375f;
          y = (2.0f - x) * y;
          y = y - 1.0f;
          return 0.1f - -1.0f * y + 0.0f;
        });
        apply(clamp_keeps_input,
              [](const vfloat &x) noexcept { return arc::sfpu::clamp(x, -0.75f, 1.3f) - x; });
        apply(clamp_minus_one,
              [](const vfloat &x) noexcept { return arc::sfpu::clamp(x, -1.0f, 0.5f) - x; });
        apply(moved_from, [](const vfloat &x) noexcept {
          vfloat a = x;
          vfloat b = std::move(a);
          a = b;
          vfloat c = a;
          c = 0.25f;
          return a + b + c;
        });
        apply(horner, [](const vfloat &x) noexcept {
          [[maybe_unused]] vfloat p0 = x, p1 = x, p2 = x, p3 = x, p4 = x;
          return (((x * 0.5f - 1.25f) * x + 0.375f) * x + 2.0f) * x - 0.1f;
        });
        arc::tile_regs_commit();
        arc::tile_regs_wait();
        arc::cb_reserve_back(out, outputs_per_tile);
        for (std::uint32_t t = 0; t < outputs_per_tile; ++t) {
          arc::pack_tile(t, out);
        }
        arc::cb_push_back(out, outputs_per_tile);
        arc::cb_pop_front(in, 1);
        arc::tile_regs_release();
      }
    });
  });
  q.copy(dst, std::span(output)).wait_and_throw();

  for (std::size_t i = 0; i < output.size(); ++i) {
    const auto tile = i / (outputs_per_tile * tile_elements);
    const auto expression = static_cast<scalar_case>(i / tile_elements % outputs_per_tile);
    const float x = to_float(input[tile * tile_elements + i % tile_elements]);
    const float expected = scalar_case_expected(expression, x);
    // These are exact, up to SFPSTORE truncating to bfloat16, so they compare
    // bits. SFPSTORE or the packer writes -0.0 as 0.0 (hardware and ttsim, even
    // for a -0.0 the SFPU computes), so every zero must come out as 0x0000.
    const bool exact = expression == clamp_borrowed || expression == clamp_constant ||
                       expression == low_bits || expression == moved_from;
    const bf16 expected_bits = expected == 0.0f ? bf16{0} : to_bfloat16(expected);
    if (exact ? output[i] != expected_bits : !close(expected, to_float(output[i]))) {
      FAIL(std::format("Case {}, element {}: x = {}, expected 0x{:04x}, got 0x{:04x}",
                       static_cast<std::uint32_t>(expression), i, x,
                       static_cast<std::uint32_t>(expected_bits),
                       static_cast<std::uint32_t>(output[i])));
    }
  }
}

// What the run_matmul compute kernel does for each output tile.
enum matmul_case : std::uint32_t {
  // As matmul_single_core: one output tile per acquire, one K tile at a time.
  matmul_plain,
  // Copy a tile of C into DST, then accumulate A x B onto it, switching
  // between copy_init and matmul_init for every output tile.
  matmul_onto_copy,
  // Two output tiles per acquire, into DST tiles 0 and 1, each from K tiles
  // taken four at a time. The reader rotates each group of B tiles, so in0
  // tile t pairs with in1 tile (t + 1) % 4 past the front. The rotation is
  // not its own inverse, so swapping tile0 and tile1 pairs the wrong tiles.
  matmul_indexed,
};

// Runs `test_case` on tiled A (Mt x Kt tiles), B (Kt x Nt tiles), and, for
// matmul_onto_copy, C (Mt x Nt tiles), and returns the tiled output.
std::vector<bf16> run_matmul(arc::queue &q, const std::vector<bf16> &a, const std::vector<bf16> &b,
                             const std::vector<bf16> &c, std::uint32_t Mt, std::uint32_t Kt,
                             std::uint32_t Nt, matmul_case test_case,
                             arc::dst_accumulation accumulation = arc::dst_accumulation::bfloat16,
                             arc::math_fidelity fidelity = arc::math_fidelity::hifi4) {
  const std::uint32_t mode = test_case;
  const auto phases = static_cast<std::uint32_t>(fidelity);
  const std::uint32_t fp32 = accumulation == arc::dst_accumulation::float32;
  const auto dram = [](std::size_t tiles) {
    return arc::buffer_config{.element_count = tiles * tile_elements,
                              .page_element_count = tile_elements,
                              .location = arc::address_space::dram,
                              .layout = arc::layout::interleaved};
  };
  arc::buffer<bf16> a_dram(q, dram(Mt * Kt));
  arc::buffer<bf16> b_dram(q, dram(Kt * Nt));
  arc::buffer<bf16> c_dram(q, dram(Mt * Nt));
  arc::buffer<bf16> out_dram(q, dram(Mt * Nt));
  const arc::circular_buffer_config cb_config{
      .page_element_count = tile_elements, .page_count = 2, .cores = {core}};
  const arc::circular_buffer_config in_config{
      .page_element_count = tile_elements, .page_count = 4, .cores = {core}};
  // NaN, so a tile the kernel does not write fails the check, whatever an
  // earlier run left in DRAM.
  std::vector<bf16> output(Mt * Nt * tile_elements, 0xffff);
  q.copy(std::span(a), a_dram);
  q.copy(std::span(b), b_dram);
  if (!c.empty()) {
    q.copy(std::span(c), c_dram);
  }
  q.copy(std::span<const bf16>(output), out_dram);

  q.submit([&](arc::handler &h) {
    auto a_in = h.get_access(a_dram);
    auto b_in = h.get_access(b_dram);
    auto c_in = h.get_access(c_dram);
    auto out_dram_access = h.get_access(out_dram);
    arc::circular_buffer<bf16> in0(h, in_config);
    arc::circular_buffer<bf16> in1(h, in_config);
    arc::circular_buffer<bf16> partial(h, cb_config);
    arc::circular_buffer<bf16> out(h, cb_config);
    h.create_kernel<struct matmul_reader>(reader_config, [=] {
      for (std::uint32_t mt = 0; mt < Mt; ++mt) {
        for (std::uint32_t nt = 0; nt < Nt; ++nt) {
          if (mode == matmul_onto_copy) {
            arc::cb_reserve_back(partial, 1);
            arc::noc_async_read_page(mt * Nt + nt, c_in, partial);
            arc::noc_async_read_barrier();
            arc::cb_push_back(partial, 1);
          }
          for (std::uint32_t kt = 0; kt < Kt; ++kt) {
            arc::cb_reserve_back(in0, 1);
            arc::cb_reserve_back(in1, 1);
            arc::noc_async_read_page(mt * Kt + kt, a_in, in0);
            // Page p of a group of four holds B tile (p + 3) % 4 of the group.
            const std::uint32_t b_kt = mode == matmul_indexed ? kt - kt % 4 + (kt + 3) % 4 : kt;
            arc::noc_async_read_page(b_kt * Nt + nt, b_in, in1);
            arc::noc_async_read_barrier();
            arc::cb_push_back(in0, 1);
            arc::cb_push_back(in1, 1);
          }
        }
      }
    });
    h.create_kernel<struct matmul_writer>(writer_config, [=] {
      for (std::uint32_t i = 0; i < Mt * Nt; ++i) {
        arc::cb_wait_front(out, 1);
        arc::noc_async_write_page(i, out_dram_access, out);
        arc::noc_async_write_barrier();
        arc::cb_pop_front(out, 1);
      }
    });
    h.create_kernel<struct matmul_compute>(compute_config, [=] {
      if (fp32 != 0) {
        arc::compute_kernel_hw_startup<arc::src_order::reverse, arc::dst_accumulation::float32>(
            in0, in1, out);
      } else {
        arc::compute_kernel_hw_startup<arc::src_order::reverse>(in0, in1, out);
      }
      const auto matmul_init = [&] {
        if (phases == static_cast<std::uint32_t>(arc::math_fidelity::lofi)) {
          arc::matmul_init<arc::math_fidelity::lofi>(in0, in1);
        } else if (phases == static_cast<std::uint32_t>(arc::math_fidelity::hifi2)) {
          arc::matmul_init<arc::math_fidelity::hifi2>(in0, in1);
        } else if (phases == static_cast<std::uint32_t>(arc::math_fidelity::hifi3)) {
          arc::matmul_init<arc::math_fidelity::hifi3>(in0, in1);
        } else {
          arc::matmul_init(in0, in1);
        }
      };
      matmul_init();
      const std::uint32_t per_acquire = mode == matmul_indexed ? 2 : 1;
      const std::uint32_t per_wait = mode == matmul_indexed ? 4 : 1;
      for (std::uint32_t i = 0; i < Mt * Nt; i += per_acquire) {
        arc::tile_regs_acquire();
        for (std::uint32_t dst = 0; dst < per_acquire; ++dst) {
          if (mode == matmul_onto_copy) {
            arc::copy_init(partial);
            arc::cb_wait_front(partial, 1);
            arc::copy_tile(partial, 0, dst);
            arc::cb_pop_front(partial, 1);
            matmul_init();
          }
          for (std::uint32_t kt = 0; kt < Kt; kt += per_wait) {
            arc::cb_wait_front(in0, per_wait);
            arc::cb_wait_front(in1, per_wait);
            for (std::uint32_t t = 0; t < per_wait; ++t) {
              arc::matmul_tiles(in0, in1, t, (t + 1) % per_wait, dst);
            }
            arc::cb_pop_front(in0, per_wait);
            arc::cb_pop_front(in1, per_wait);
          }
        }
        arc::tile_regs_commit();
        arc::tile_regs_wait();
        arc::cb_reserve_back(out, per_acquire);
        for (std::uint32_t dst = 0; dst < per_acquire; ++dst) {
          arc::pack_tile(dst, out);
        }
        arc::cb_push_back(out, per_acquire);
        arc::tile_regs_release();
      }
    });
  });
  q.copy(out_dram, std::span(output)).wait_and_throw();
  return output;
}

// Random integers in [low, high] as bfloat16, in row-major order.
std::vector<bf16> random_integers(std::mt19937 &rng, std::size_t count, int low, int high) {
  std::uniform_int_distribution<int> distribution(low, high);
  std::vector<bf16> values(count);
  for (auto &value : values) {
    value = matmul_host::to_bfloat16(static_cast<float>(distribution(rng)));
  }
  return values;
}

// Multiplies a 96x128 A by a 128x64 B, so M, N, and K differ and each output
// tile sums 4 K tiles. Entries of A and B are random in {-1, 0, 1} and those
// of C in [-2, 2], so every partial sum is an integer of at most 130 in
// magnitude, exact in bfloat16, and the output must match bit for bit. A
// swapped face, a transposed operand, or a lost K step changes it.
void matmul_exact(arc::queue &q, matmul_case test_case, std::uint32_t seed,
                  arc::dst_accumulation accumulation = arc::dst_accumulation::bfloat16) {
  constexpr std::uint32_t Mt = 3, Kt = 4, Nt = 2;
  constexpr std::size_t M = Mt * 32, K = Kt * 32, N = Nt * 32;
  std::mt19937 rng(seed);
  const auto a = random_integers(rng, M * K, -1, 1);
  const auto b = random_integers(rng, K * N, -1, 1);
  const auto c = random_integers(rng, M * N, -2, 2);
  const bool onto_copy = test_case == matmul_onto_copy;
  const auto output = matmul_host::untilize(
      run_matmul(q, matmul_host::tilize(a, M, K), matmul_host::tilize(b, K, N),
                 matmul_host::tilize(c, M, N), Mt, Kt, Nt, test_case, accumulation),
      M, N);
  const auto product = matmul_host::golden_matmul(a, b, M, N, K);
  for (std::size_t i = 0; i < output.size(); ++i) {
    const float expected = to_float(product[i]) + (onto_copy ? to_float(c[i]) : 0.0f);
    if (to_float(output[i]) != expected) {
      FAIL(std::format("Mismatch at row {}, column {}: expected {}, got {}", i / N, i % N, expected,
                       to_float(output[i])));
    }
  }
}

TEST_CASE("matmul") {
  arc::queue q;
  matmul_exact(q, matmul_plain, 1);
  matmul_exact(q, matmul_plain, 2);
}

TEST_CASE("matmul_onto_copy") {
  arc::queue q;
  matmul_exact(q, matmul_onto_copy, 3);
}

TEST_CASE("matmul_indexed") {
  arc::queue q;
  matmul_exact(q, matmul_indexed, 4);
}

// tt-metal's bmm_large_block_zm (matmul_host::bmm_large_block_zm) on one
// core: K runs in blocks of two tiles, and each block's 2x2-tile output
// subblocks go through `partial`, a circular buffer sharing `out`'s pages.
// From the second block on, each acquire copies a subblock's four partial
// tiles back into DST, switches to matmul_init, accumulates the block's
// products onto them, and packs the result to `partial` again, or to `out`
// after the last block.
// A is 128x192 and B 192x128, so the output is 4x4 tiles: two subblocks down
// and two across, each pairing different in0 and in1 tiles. Entries of A and
// B are in {-1, 0, 1}, so every partial sum is an integer of at most 192 in
// magnitude, exact in bfloat16, and the output must match bit for bit.
TEST_CASE("matmul_reload") {
  arc::queue q;
  constexpr std::uint32_t Mt = 4, Kt = 6, Nt = 4, block_w = 2, num_blocks = Kt / block_w;
  constexpr std::uint32_t sub_h = 2, sub_w = 2, sub_tiles = sub_h * sub_w;
  constexpr std::uint32_t in0_block_tiles = Mt * block_w, in1_block_tiles = Nt * block_w;
  constexpr std::size_t M = Mt * 32, K = Kt * 32, N = Nt * 32;
  std::mt19937 rng(7);
  const auto a = random_integers(rng, M * K, -1, 1);
  const auto b = random_integers(rng, K * N, -1, 1);
  const auto dram = [](std::size_t tiles) {
    return arc::buffer_config{.element_count = tiles * tile_elements,
                              .page_element_count = tile_elements};
  };
  arc::buffer<bf16> a_dram(q, dram(Mt * Kt));
  arc::buffer<bf16> b_dram(q, dram(Kt * Nt));
  arc::buffer<bf16> out_dram(q, dram(Mt * Nt));
  const auto cb = [](std::size_t pages) {
    return arc::circular_buffer_config{
        .page_element_count = tile_elements, .page_count = pages, .cores = {core}};
  };
  const matmul_host::bmm_large_block_args args{
      .in0_block_w = block_w,
      .in0_num_subblocks = Mt / sub_h,
      .in0_block_num_tiles = in0_block_tiles,
      .in0_subblock_num_tiles = sub_h * block_w,
      .in1_num_subblocks = Nt / sub_w,
      .in1_block_num_tiles = in1_block_tiles,
      .in1_per_core_w = Nt,
      .num_blocks = num_blocks,
      .out_subblock_h = sub_h,
      .out_subblock_w = sub_w,
      .out_subblock_num_tiles = sub_tiles,
      .batch = 1,
  };
  const auto a_tiled = matmul_host::tilize(a, M, K);
  const auto b_tiled = matmul_host::tilize(b, K, N);
  std::vector<bf16> output(M * N, 0xffff);
  q.copy(std::span(a_tiled), a_dram);
  q.copy(std::span(b_tiled), b_dram);
  q.copy(std::span<const bf16>(output), out_dram);
  q.submit([&](arc::handler &h) {
    auto a_in = h.get_access(a_dram);
    auto b_in = h.get_access(b_dram);
    auto c_out = h.get_access(out_dram);
    arc::circular_buffer<bf16> in0(h, cb(2 * in0_block_tiles));
    arc::circular_buffer<bf16> in1(h, cb(2 * in1_block_tiles));
    arc::circular_buffer<bf16> out(h, cb(Mt * Nt));
    arc::circular_buffer<bf16> partial(h, arc::share_pages, out);
    h.create_kernel<matmul_reload_reader>(reader_config, [=] {
      for (std::uint32_t block = 0; block < num_blocks; ++block) {
        arc::cb_reserve_back(in0, in0_block_tiles);
        arc::cb_reserve_back(in1, in1_block_tiles);
        for (std::uint32_t i = 0; i < in0_block_tiles; ++i) {
          arc::noc_async_read_page(i / block_w * Kt + block * block_w + i % block_w, a_in, in0, i);
        }
        for (std::uint32_t i = 0; i < in1_block_tiles; ++i) {
          arc::noc_async_read_page((block * block_w + i / Nt) * Nt + i % Nt, b_in, in1, i);
        }
        arc::noc_async_read_barrier();
        arc::cb_push_back(in0, in0_block_tiles);
        arc::cb_push_back(in1, in1_block_tiles);
      }
    });
    h.create_kernel<matmul_reload_writer>(writer_config, [=] {
      for (std::uint32_t sbh = 0; sbh < Mt / sub_h; ++sbh) {
        for (std::uint32_t sbw = 0; sbw < Nt / sub_w; ++sbw) {
          arc::cb_wait_front(out, sub_tiles);
          for (std::uint32_t i = 0; i < sub_tiles; ++i) {
            arc::noc_async_write_page((sbh * sub_h + i / sub_w) * Nt + sbw * sub_w + i % sub_w,
                                      c_out, out, i);
          }
          arc::noc_async_write_barrier();
          arc::cb_pop_front(out, sub_tiles);
        }
      }
    });
    h.create_kernel<matmul_reload_compute>(
        compute_config, [=] { matmul_host::bmm_large_block_zm(args, in0, in1, out, partial); });
  });
  q.copy(out_dram, std::span(output)).wait_and_throw();
  output = matmul_host::untilize(output, M, N);
  const auto expected = matmul_host::golden_matmul(a, b, M, N, K);
  for (std::size_t i = 0; i < output.size(); ++i) {
    if (output[i] != expected[i]) {
      FAIL(std::format("Mismatch at row {}, column {}: expected {}, got {}", i / N, i % N,
                       to_float(expected[i]), to_float(output[i])));
    }
  }
}

// Each fidelity phase multiplies one part of the operands' significands:
// phase 0 the high bits of A (in SrcB) by the high bits of B (in SrcA), phase
// 1 A's high bits by B's low bits, phase 2 A's lowest bit by B's high bits,
// and phase 3 the low parts of both (tt-isa-documentation
// MatrixUnitArithmetic.md). Row r of A holds 1 + 2^-7 and -1 at K positions k
// and k + 1, and column c of B holds 1 + 2^-5 and 1 there. Phase 0's products
// cancel, and phases 1, 2, and 3 add 2^-5, 2^-7, and 2^-12, so C[r][c] is
// 2^-5 + 2^-7 + 2^-12 exactly. Column c + 1 of B holds 1 at k, so C[r][c + 1]
// is 1 + 2^-7, from phases 0 and 2. Skipping any phase changes one of the
// two, and every other element of C is 0. The eight (r, c, k) cases cover
// every DST face of both output tiles, both K tiles, and both K faces. Each
// math_fidelity runs the first 1 (LoFi), 2, 3, or 4 phases, and must give
// exactly their sum, with a bfloat16 or a float32 DST.
TEST_CASE("matmul_fidelity") {
  arc::queue q;
  constexpr std::uint32_t Mt = 1, Kt = 2, Nt = 2;
  constexpr std::size_t M = Mt * 32, K = Kt * 32, N = Nt * 32;
  std::vector<bf16> a(M * K, 0), b(K * N, 0);
  // C[r][c] and C[r][c + 1] after phases 0 to p - 1, for p = 1 to 4.
  constexpr float column_c[] = {0.0f, 0x1p-5f, 0x1p-5f + 0x1p-7f, 0x1p-5f + 0x1p-7f + 0x1p-12f};
  constexpr float column_c1[] = {1.0f, 1.0f, 1.0f + 0x1p-7f, 1.0f + 0x1p-7f};
  constexpr arc::math_fidelity fidelities[] = {arc::math_fidelity::lofi, arc::math_fidelity::hifi2,
                                               arc::math_fidelity::hifi3,
                                               arc::math_fidelity::hifi4};
  for (std::size_t i = 0; i < 8; ++i) {
    const std::size_t face_row = i & 1, face_col = i >> 1 & 1, n = i >> 2 & 1;
    const std::size_t k_tile = (i ^ i >> 2) & 1, k_face = i >> 1 & 1;
    const std::size_t r = face_row * 16 + 3 + i;
    const std::size_t c = n * 32 + face_col * 16 + 5 + i;
    const std::size_t k = k_tile * 32 + k_face * 16 + 2 * i;
    a[r * K + k] = 0x3f81;     // 1 + 2^-7
    a[r * K + k + 1] = 0xbf80; // -1
    b[k * N + c] = 0x3f84;     // 1 + 2^-5
    b[(k + 1) * N + c] = 0x3f80;
    b[k * N + c + 1] = 0x3f80;
  }
  for (const auto accumulation : {arc::dst_accumulation::bfloat16, float32_dst}) {
    INFO((accumulation == float32_dst ? "float32 DST" : "bfloat16 DST"));
    for (std::size_t p = 0; p < 4; ++p) {
      std::vector<float> expected(M * N, 0.0f);
      for (std::size_t i = 0; i < 8; ++i) {
        const std::size_t r = (i & 1) * 16 + 3 + i;
        const std::size_t c = (i >> 2 & 1) * 32 + (i >> 1 & 1) * 16 + 5 + i;
        expected[r * N + c] = column_c[p];
        expected[r * N + c + 1] = column_c1[p];
      }
      const auto output = matmul_host::untilize(
          run_matmul(q, matmul_host::tilize(a, M, K), matmul_host::tilize(b, K, N), {}, Mt, Kt, Nt,
                     matmul_plain, accumulation, fidelities[p]),
          M, N);
      for (std::size_t i = 0; i < output.size(); ++i) {
        if (to_float(output[i]) != expected[i]) {
          FAIL(std::format("{} phases: mismatch at row {}, column {}: expected {}, got {}", p + 1,
                           i / N, i % N, expected[i], to_float(output[i])));
        }
      }
    }
  }
}

TEST_CASE("dram_rejected") {
  arc::queue q;
  arc::buffer<bf16> dram(q, {.element_count = tile_elements,
                             .page_element_count = tile_elements,
                             .location = arc::address_space::dram,
                             .layout = arc::layout::interleaved});
  REQUIRE_THROWS_MATCHES(q.submit([&](arc::handler &h) {
                            auto src = h.get_access(dram);
                            h.create_kernel<dram_compute>(compute_config, [=] {
                              if (src.descriptor.page_bytes == 0) {
                                arc::tile_regs_acquire();
                              }
                            });
                          }).wait_and_throw(),
                         std::invalid_argument,
                         arc_test::message_contains("cannot access a DRAM buffer"));
}

// DST tile 8 is past the 8 tiles in each half of DST.
TEST_CASE("dst_out_of_range", "[simulator_traps]") {
  arc::queue q;
  REQUIRE_THROWS_MATCHES(
      q.submit([&](arc::handler &h) {
         arc::circular_buffer<bf16> cb(
             h, {.page_element_count = tile_elements, .page_count = 2, .cores = {core}});
         h.create_kernel<dst_compute>(compute_config, [=] { arc::pack_tile(8, cb); });
       }).wait_and_throw(),
      std::runtime_error,
      arc_test::message_contains("failed: DST index past the half of DST in use"));
}

// mul_tiles needs mul_init: add_init programs a different FPU sequence.
TEST_CASE("missing_init", "[simulator_traps]") {
  arc::queue q;
  REQUIRE_THROWS_MATCHES(
      q.submit([&](arc::handler &h) {
         arc::circular_buffer<bf16> cb(
             h, {.page_element_count = tile_elements, .page_count = 2, .cores = {core}});
         h.create_kernel<missing_init_compute>(compute_config, [=] {
           arc::add_init(cb, cb);
           arc::mul_tiles(cb, cb, 0, 0, 0);
         });
       }).wait_and_throw(),
      std::runtime_error, arc_test::message_contains("failed: compute operation without its init"));
}

// matmul_tiles needs matmul_init, even right after a copy_tile. A separate
// case, because a failed compute kernel ends the default context: the host
// cannot tell whether Tensix instructions are still in flight.
TEST_CASE("matmul_missing_init", "[simulator_traps]") {
  arc::queue q;
  REQUIRE_THROWS_MATCHES(
      q.submit([&](arc::handler &h) {
         arc::circular_buffer<bf16> cb(
             h, {.page_element_count = tile_elements, .page_count = 2, .cores = {core}});
         h.create_kernel<matmul_missing_init_compute>(compute_config, [=] {
           arc::matmul_init(cb, cb);
           arc::copy_init(cb);
           arc::matmul_tiles(cb, cb, 0, 0, 0);
         });
       }).wait_and_throw(),
      std::runtime_error, arc_test::message_contains("failed: compute operation without its init"));
}

// Each case is its own launch in its own process: a failed compute kernel
// ends the default context, which then rethrows that failure for all later
// work.
void run_sfpu_registers(std::uint32_t mode) {
  arc::queue q;
  q.submit([&](arc::handler &h) {
     h.create_kernel<struct registers_compute>(compute_config, [=] {
       arc::sfpu::for_each_face(0, [=](std::uint32_t row) {
         using arc::sfpu::dst_reg;
         using arc::sfpu::vfloat;
         vfloat v0 = dst_reg[row], v1 = dst_reg[row], v2 = dst_reg[row], v3 = dst_reg[row];
         vfloat v4 = dst_reg[row], v5 = dst_reg[row], v6 = dst_reg[row];
         if (mode == 0) {
           vfloat v7 = dst_reg[row];
           dst_reg[row] = v0 + v7;
         } else if (mode == 1) {
           dst_reg[row] = v0 * 0.5f;
         } else {
           dst_reg[row] = v0 * 1.0f;
         }
       });
     });
   }).wait_and_throw();
}

constexpr std::string_view sfpu_registers_message =
    "more than eight SFPU registers in use (live vfloat values and float operands)";

// Every live value, temporary, and borrowed float operand takes one of the
// SFPU's eight registers. Eight named values and the sum make nine.
TEST_CASE("sfpu_registers", "[simulator_traps]") {
  REQUIRE_THROWS_MATCHES(run_sfpu_registers(0), std::runtime_error,
                         arc_test::message_contains(sfpu_registers_message));
}

// Seven values, v0 * 0.5's result, and the register 0.5 borrows make nine.
TEST_CASE("sfpu_borrowed_operand", "[simulator_traps]") {
  REQUIRE_THROWS_MATCHES(run_sfpu_registers(1), std::runtime_error,
                         arc_test::message_contains(sfpu_registers_message));
}

// 1.0 reads the constant register LREG10, so seven values and v0 * 1.0's
// result make eight.
TEST_CASE("sfpu_constant_operand") { REQUIRE_NOTHROW(run_sfpu_registers(2)); }

// A bit-exact host model of exp_tile. Each step follows the functional model
// of one SFPU instruction in the Blackhole ISA documentation
// (tenstorrent/tt-isa-documentation, BlackholeA0/TensixTile/TensixCoprocessor),
// in the order blackhole_compute.cpp issues them.
namespace exp_model {

// SFPMAD, x * y + z: fma_model_bh from that repository's
// Miscellaneous/FMA/fma.c. Denormal inputs and outputs are zero, the product
// keeps extra bits, and one rounding step rounds to nearest even.
std::uint32_t fma(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
  const auto exponent = [](std::uint32_t v) { return static_cast<std::int32_t>((v >> 23) & 255); };
  const auto mantissa = [](std::uint32_t v) {
    return ((v >> 23) & 255) == 0 ? 0u : (v & 0x7fffff) | 0x800000;
  };
  const std::int32_t x_e = exponent(x), y_e = exponent(y);
  std::int32_t z_e = exponent(z);
  const std::uint32_t x_m = mantissa(x), y_m = mantissa(y);
  std::uint32_t z_m = mantissa(z);
  const std::uint32_t z_sign = z & 0x80000000;

  const std::uint32_t p_sign = (x ^ y) & 0x80000000;
  std::uint64_t p_m = static_cast<std::uint64_t>(x_m) * y_m;
  std::int32_t p_e = x_e + y_e - 23 - 127;
  p_m <<= 3;
  z_m <<= 3;
  p_m = (p_m >> 23) | ((p_m & 0x7fffff) != 0);
  p_e += 23;

  if (x_e == 255 || y_e == 255 || p_e >= 255 || z_e == 255) {
    if ((x_e == 255 && (x_m != 0x800000 || y_m == 0)) ||
        (y_e == 255 && (y_m != 0x800000 || x_m == 0)) || (z_e == 255 && z_m != 0x4000000) ||
        (z_e == 255 && (x_e == 255 || y_e == 255) && z_sign != p_sign)) {
      return 0x7fc00000;
    }
    return z_e == 255 ? z : p_sign | 0x7f800000;
  }
  if (p_m == 0 || p_e < 0) {
    return z_m ? z : z_sign & p_sign;
  }

  auto p_r = static_cast<std::uint32_t>(p_m);
  const auto semi_sticky_shift = [](std::uint32_t &value, std::int32_t shift) {
    if (shift >= 32) {
      value = 0;
      return;
    }
    const auto original = value;
    value >>= shift;
    if (value != 0) {
      value |= (value << shift) != original;
    }
  };
  std::int32_t r_e = p_e > z_e ? p_e : z_e;
  if (p_e < r_e) {
    semi_sticky_shift(p_r, r_e - p_e);
  }
  if (z_e < r_e) {
    semi_sticky_shift(z_m, r_e - z_e);
  }
  const std::uint32_t r_sign = p_r >= z_m ? p_sign : z_sign;
  if (z_sign != r_sign) {
    z_m = ~z_m;
  }
  if (p_sign != r_sign) {
    p_r = ~p_r;
  }
  std::uint32_t r_m = z_m + p_r + (p_sign != z_sign);
  if (r_m == 0) {
    return z_sign & p_sign;
  }
  std::int32_t n = 5 - std::countl_zero(r_m);
  r_e += n;
  if (r_e >= 255) {
    return r_sign | 0x7f800000;
  }
  if (r_e <= 0) {
    n += 1 - r_e;
    r_e = 0;
  }
  if (n <= 0) {
    r_m <<= -n;
  } else {
    r_m = (r_m >> n) | ((r_m & (n | 1)) != 0);
  }
  std::uint32_t r = (static_cast<std::uint32_t>(r_e) << 23) + ((r_m >> 3) & 0x7fffff);
  r += ((r_m & 7) + (r & 1)) > 4;
  if ((r >> 23) == 0) {
    r = 0;
  }
  return r_sign | r;
}

// SignMagIsSmaller: c < d, for SFPSWAP and SFPGT.
bool less(std::uint32_t c, std::uint32_t d) {
  c ^= static_cast<std::uint32_t>(static_cast<std::int32_t>(c) >> 30) >> 1;
  d ^= static_cast<std::uint32_t>(static_cast<std::int32_t>(d) >> 30) >> 1;
  return static_cast<std::int32_t>(c) < static_cast<std::int32_t>(d);
}

// SFPCAST, sign-magnitude integer to float, round to nearest even.
std::uint32_t cast(std::uint32_t c) {
  const std::uint32_t sign = c & 0x80000000u;
  const std::uint32_t magnitude = c & 0x7fffffffu;
  const std::uint32_t leading = magnitude ? std::countl_zero(magnitude) : 157;
  const std::uint32_t normal = magnitude << (leading & 31);
  std::uint32_t d = sign + ((157 - leading) << 23) + (normal >> 8);
  if ((normal & 0x80) && (normal & 0x17f)) {
    d += 1;
  }
  return d;
}

// SFP_STOCH_RND to bfloat16 precision, round to nearest, ties away from zero.
std::uint32_t round_to_bfloat16(std::uint32_t x) {
  const std::uint32_t exponent = (x >> 23) & 0xff;
  if (exponent == 0) {
    return 0;
  }
  if (exponent == 255) {
    return x & 0xff800000u;
  }
  const std::uint32_t discarded = x & 0xffff;
  return x - discarded + (discarded >= 0x8000 ? 0x10000 : 0);
}

// SFPSTORE to bfloat16: flush denormals to signed zero, then truncate.
bf16 store(std::uint32_t x) {
  if ((x & 0x7f800000) == 0) {
    x &= 0x80000000;
  }
  return static_cast<bf16>(x >> 16);
}

// SFPSTORE to float32: flush denormals to signed zero.
std::uint32_t store_float32(std::uint32_t x) { return (x & 0x7f800000) == 0 ? x & 0x80000000 : x; }

// The packer's rounding of a float32 DST datum to bfloat16 (RoundExp8 in
// Packers/FormatConversion.md): to nearest, ties away from zero, then
// infinity for exponent 255 (NaN included) and +0 for exponent 0 (-0 and
// denormals included).
bf16 pack(std::uint32_t x) {
  const std::uint32_t sign = x & 0x80000000;
  const std::uint32_t magnitude = ((x & 0x7fffffff) + 0x8000) & 0xffff0000;
  if (magnitude >= 0x7f800000) {
    return static_cast<bf16>((sign | 0x7f800000) >> 16);
  }
  if (magnitude < 0x00800000) {
    return 0;
  }
  return static_cast<bf16>((sign | magnitude) >> 16);
}

// The routine's float32 result, before exp_tile rounds it for a bfloat16 DST.
std::uint32_t exp_unrounded(bf16 input) {
  constexpr std::uint32_t inv_ln2 = 0x3fb8aa3b, c2 = 0x27aca418, c1 = 0x33a85ada;
  constexpr std::uint32_t c0 = 0x3f804000; // FP16 0x3c02
  constexpr std::uint32_t bias = 0x42fe0000, max_v = 0x437f0000;
  const std::uint32_t x = static_cast<std::uint32_t>(input) << 16;
  std::uint32_t v = fma(x, inv_ln2, bias);
  if (less(max_v, v)) {
    v = max_v;
  }
  const auto e = static_cast<std::int32_t>((v >> 23) & 0xff) - 127;
  std::uint32_t z = (1u << 23) | (v & 0x7fffff);
  z = e >= 0 ? z << (e & 31) : z >> (-e & 31);
  const std::uint32_t f = cast(z & 0x7fffff);
  const std::uint32_t p = fma(f, c2, c1);
  const std::uint32_t mask = less(0, v) ? ~0u : 0u;
  const std::uint32_t two_f = fma(p, f, c0);
  z &= mask;
  return (two_f & 0x807fffff) | (z & 0x7f800000);
}

bf16 exp(bf16 input) { return store(round_to_bfloat16(exp_unrounded(input))); }

// exp_tile with a float32 DST: stored whole, then rounded by the packer.
bf16 exp_float32(bf16 input) { return pack(store_float32(exp_unrounded(input))); }

} // namespace exp_model

// Runs exp_tile on every tile of `input` and returns the result.
std::vector<bf16> run_exp(arc::queue &q, const std::vector<bf16> &input,
                          arc::dst_accumulation accumulation = arc::dst_accumulation::bfloat16) {
  const auto n_tiles = static_cast<std::uint32_t>(input.size() / tile_elements);
  const std::uint32_t fp32 = accumulation == arc::dst_accumulation::float32;
  const arc::buffer_config dram_config{.element_count = input.size(),
                                       .page_element_count = tile_elements,
                                       .location = arc::address_space::dram,
                                       .layout = arc::layout::interleaved};
  arc::buffer<bf16> src(q, dram_config);
  arc::buffer<bf16> dst(q, dram_config);
  const arc::circular_buffer_config cb_config{
      .page_element_count = tile_elements, .page_count = 2, .cores = {core}};
  std::vector<bf16> output(input.size(), 0xffff);
  q.copy(std::span<const bf16>(input), src);
  q.copy(std::span<const bf16>(output), dst);

  q.submit([&](arc::handler &h) {
    auto in_dram = h.get_access(src);
    auto out_dram = h.get_access(dst);
    arc::circular_buffer<bf16> in(h, cb_config);
    arc::circular_buffer<bf16> out(h, cb_config);
    h.create_kernel<struct exp_reader>(reader_config, [=] {
      for (std::uint32_t i = 0; i < n_tiles; ++i) {
        arc::cb_reserve_back(in, 1);
        arc::noc_async_read_page(i, in_dram, in);
        arc::noc_async_read_barrier();
        arc::cb_push_back(in, 1);
      }
    });
    h.create_kernel<struct exp_writer>(writer_config, [=] {
      for (std::uint32_t i = 0; i < n_tiles; ++i) {
        arc::cb_wait_front(out, 1);
        arc::noc_async_write_page(i, out_dram, out);
        arc::noc_async_write_barrier();
        arc::cb_pop_front(out, 1);
      }
    });
    h.create_kernel<struct exp_compute>(compute_config, [=] {
      if (fp32 != 0) {
        arc::compute_kernel_hw_startup<arc::dst_accumulation::float32>(in, out);
      } else {
        arc::compute_kernel_hw_startup(in, out);
      }
      arc::copy_init(in);
      arc::exp_tile_init();
      for (std::uint32_t i = 0; i < n_tiles; ++i) {
        arc::cb_wait_front(in, 1);
        arc::tile_regs_acquire();
        // DST tile 3, so the row addresses include a tile offset.
        arc::copy_tile(in, 0, 3);
        arc::exp_tile(3);
        arc::tile_regs_commit();
        arc::tile_regs_wait();
        arc::cb_reserve_back(out, 1);
        arc::pack_tile(3, out);
        arc::cb_push_back(out, 1);
        arc::cb_pop_front(in, 1);
        arc::tile_regs_release();
      }
    });
  });
  q.copy(dst, std::span(output)).wait_and_throw();
  return output;
}

// Fails the test case, but lets it go on, if output[index] differs from the
// model.
bool matches_exp_model(const std::vector<bf16> &input, const std::vector<bf16> &output,
                       std::size_t index) {
  const bf16 expected = exp_model::exp(input[index]);
  if (output[index] != expected) {
    FAIL_CHECK(std::format("Mismatch at {}: exp({:#06x}) gave {:#06x}, expected {:#06x}", index,
                           input[index], output[index], expected));
    return false;
  }
  return true;
}

// Checks the model against std::exp, independently of the constants it
// shares with the device routine: within one bfloat16 step of e^x rounded to
// nearest even, 0 where e^x is below the smallest normal float, and infinity
// where it is above the largest float.
void require_exp_model_near_std_exp(bf16 input) {
  const double exact = std::exp(static_cast<double>(to_float(input)));
  const bf16 actual = exp_model::exp(input);
  bf16 expected;
  if (exact < std::numeric_limits<float>::min()) {
    expected = 0x0000;
  } else if (exact > std::numeric_limits<float>::max()) {
    expected = 0x7f80;
  } else {
    // e^x rounded to an 8-bit significand, ties to even (the default
    // rounding mode), then to bfloat16 bits, or infinity past bfloat16's
    // largest value.
    int exponent = 0;
    const double significand = std::frexp(exact, &exponent);
    const double rounded = std::ldexp(std::nearbyint(std::ldexp(significand, 8)), exponent - 8);
    expected =
        rounded > std::numeric_limits<float>::max()
            ? bf16{0x7f80}
            : static_cast<bf16>(std::bit_cast<std::uint32_t>(static_cast<float>(rounded)) >> 16);
    const int distance = static_cast<int>(actual) - static_cast<int>(expected);
    if (distance >= -1 && distance <= 1) {
      return;
    }
  }
  if (actual != expected) {
    FAIL(std::format("Model gives exp({:#06x}) = {:#06x}, std::exp rounds to {:#06x}", input,
                     actual, expected));
  }
}

// Every bfloat16 bit pattern fills 64 tiles exactly, so this covers zeros,
// denormals, NaNs, infinities, underflow to 0, and overflow to infinity. The
// second launch shifts every pattern by one tile and one element, so each
// lands in a different DST half, lane, and row.
TEST_CASE("exp") {
  for (std::uint32_t bits = 0; bits < 65536; ++bits) {
    const auto input = static_cast<bf16>(bits);
    if (!std::isnan(to_float(input))) {
      require_exp_model_near_std_exp(input);
    }
  }
  arc::queue q;
  for (const std::uint32_t shift : {0u, 1025u}) {
    std::vector<bf16> input(65536);
    for (std::size_t i = 0; i < input.size(); ++i) {
      input[i] = static_cast<bf16>((i + shift) & 0xffff);
    }
    const auto output = run_exp(q, input);
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
      if (!matches_exp_model(input, output, i) && ++mismatches == 10) {
        break;
      }
    }
    REQUIRE(mismatches == 0);
  }
}

// Mixes exp_tile with copies, an FPU add, and arc::sfpu values in one kernel.
// exp_tile_init runs once, before any FPU init. For tiles a and b it writes
// exp(a), exp(a + b), and exp(b * b - b), where the SFPU computes b * b - b.
TEST_CASE("exp_mixed") {
  arc::queue q;
  constexpr std::uint32_t n_tiles = 4;
  constexpr std::uint32_t outputs = 3;
  const auto a = binary_input(n_tiles, 7);
  const auto b = binary_input(n_tiles, 8);
  const arc::buffer_config in_config{.element_count = a.size(),
                                     .page_element_count = tile_elements,
                                     .location = arc::address_space::dram,
                                     .layout = arc::layout::interleaved};
  arc::buffer<bf16> a_dram(q, in_config);
  arc::buffer<bf16> b_dram(q, in_config);
  arc::buffer<bf16> out_dram(q, {.element_count = outputs * a.size(),
                                 .page_element_count = tile_elements,
                                 .location = arc::address_space::dram,
                                 .layout = arc::layout::interleaved});
  const arc::circular_buffer_config in_cb{
      .page_element_count = tile_elements, .page_count = 2, .cores = {core}};
  std::vector<bf16> output(outputs * a.size(), 0xffff);
  q.copy(std::span<const bf16>(a), a_dram);
  q.copy(std::span<const bf16>(b), b_dram);
  q.copy(std::span<const bf16>(output), out_dram);

  q.submit([&](arc::handler &h) {
    auto a_in = h.get_access(a_dram);
    auto b_in = h.get_access(b_dram);
    auto out_access = h.get_access(out_dram);
    arc::circular_buffer<bf16> in0(h, in_cb);
    arc::circular_buffer<bf16> in1(h, in_cb);
    arc::circular_buffer<bf16> out(
        h, {.page_element_count = tile_elements, .page_count = outputs, .cores = {core}});
    h.create_kernel<exp_mixed_reader>(reader_config, [=] {
      for (std::uint32_t i = 0; i < n_tiles; ++i) {
        arc::cb_reserve_back(in0, 1);
        arc::cb_reserve_back(in1, 1);
        arc::noc_async_read_page(i, a_in, in0);
        arc::noc_async_read_page(i, b_in, in1);
        arc::noc_async_read_barrier();
        arc::cb_push_back(in0, 1);
        arc::cb_push_back(in1, 1);
      }
    });
    h.create_kernel<exp_mixed_writer>(writer_config, [=] {
      for (std::uint32_t i = 0; i < n_tiles * outputs; i += outputs) {
        arc::cb_wait_front(out, outputs);
        for (std::uint32_t t = 0; t < outputs; ++t) {
          arc::noc_async_write_page(i + t, out_access, out, t);
        }
        arc::noc_async_write_barrier();
        arc::cb_pop_front(out, outputs);
      }
    });
    h.create_kernel<exp_mixed_compute>(compute_config, [=] {
      arc::compute_kernel_hw_startup(in0, in1, out);
      arc::exp_tile_init();
      for (std::uint32_t i = 0; i < n_tiles; ++i) {
        arc::cb_wait_front(in0, 1);
        arc::cb_wait_front(in1, 1);
        arc::tile_regs_acquire();
        arc::copy_init(in0);
        arc::copy_tile(in0, 0, 0);
        arc::exp_tile(0);
        arc::add_init(in0, in1);
        arc::add_tiles(in0, in1, 0, 0, 1);
        arc::exp_tile(1);
        arc::copy_init(in1);
        arc::copy_tile(in1, 0, 2);
        arc::sfpu::for_each_face(2, 2, 2, [](std::uint32_t row, std::uint32_t, std::uint32_t) {
          for (std::uint32_t r = 0; r < arc::sfpu::rows_per_face; ++r) {
            arc::sfpu::vfloat x = arc::sfpu::dst_reg[row + r];
            arc::sfpu::dst_reg[row + r] = x * x - x;
          }
        });
        arc::exp_tile(2);
        arc::tile_regs_commit();
        arc::tile_regs_wait();
        arc::cb_reserve_back(out, outputs);
        for (std::uint32_t t = 0; t < outputs; ++t) {
          arc::pack_tile(t, out);
        }
        arc::cb_push_back(out, outputs);
        arc::cb_pop_front(in0, 1);
        arc::cb_pop_front(in1, 1);
        arc::tile_regs_release();
      }
    });
  });
  q.copy(out_dram, std::span(output)).wait_and_throw();

  for (std::size_t i = 0; i < output.size(); ++i) {
    const auto tile = i / (outputs * tile_elements), op = i / tile_elements % outputs;
    const auto element = tile * tile_elements + i % tile_elements;
    const auto x = static_cast<std::uint32_t>(a[element]) << 16;
    const auto y = static_cast<std::uint32_t>(b[element]) << 16;
    // The inputs are multiples of 1/8, so the FPU sum is exact. The SFPU
    // computes y * y + 0, then y * -1 + that, and stores it truncated.
    const bf16 operand =
        op == 0   ? a[element]
        : op == 1 ? to_bfloat16(std::bit_cast<float>(x) + std::bit_cast<float>(y))
                  : exp_model::store(exp_model::fma(y, 0xbf800000, exp_model::fma(y, y, 0)));
    const bf16 expected = exp_model::exp(operand);
    if (output[i] != expected) {
      FAIL(std::format("Mismatch at {}: exp({:#06x}) gave {:#06x}, expected {:#06x}", i, operand,
                       output[i], expected));
    }
  }
}

constexpr std::string_view sfpu_busy_message =
    "SFPU tile operation inside for_each_face or with live SFPU values";

// exp_tile fails rather than overwrite a live vfloat. Each guard has its own
// case, because a failed compute kernel ends the default context, which then
// rethrows that failure for all later work.
TEST_CASE("exp_sfpu_busy", "[simulator_traps]") {
  arc::queue q;
  REQUIRE_THROWS_MATCHES(q.submit([&](arc::handler &h) {
                            h.create_kernel<exp_live_compute>(compute_config, [] {
                              arc::exp_tile_init();
                              arc::sfpu::vfloat x = arc::sfpu::dst_reg[0];
                              arc::exp_tile(0);
                              arc::sfpu::dst_reg[0] = x;
                            });
                          }).wait_and_throw(),
                         std::runtime_error, arc_test::message_contains(sfpu_busy_message));
}

// exp_tile fails inside for_each_face, whose DST position it would reset.
TEST_CASE("exp_in_faces", "[simulator_traps]") {
  arc::queue q;
  REQUIRE_THROWS_MATCHES(q.submit([&](arc::handler &h) {
                            h.create_kernel<exp_in_faces_compute>(compute_config, [] {
                              arc::exp_tile_init();
                              arc::sfpu::for_each_face(0, 0, 0,
                                                       [](std::uint32_t, std::uint32_t,
                                                          std::uint32_t) { arc::exp_tile(0); });
                            });
                          }).wait_and_throw(),
                         std::runtime_error, arc_test::message_contains(sfpu_busy_message));
}

// copy_init does not prepare the SFPU for exp_tile.
TEST_CASE("exp_missing_init", "[simulator_traps]") {
  arc::queue q;
  REQUIRE_THROWS_MATCHES(
      q.submit([&](arc::handler &h) {
         arc::circular_buffer<bf16> cb(
             h, {.page_element_count = tile_elements, .page_count = 2, .cores = {core}});
         h.create_kernel<exp_missing_init_compute>(compute_config, [=] {
           arc::copy_init(cb);
           arc::exp_tile(0);
         });
       }).wait_and_throw(),
      std::runtime_error, arc_test::message_contains("failed: compute operation without its init"));
}

// The cases below run with dst_accumulation::float32: DST holds float32, each
// half holds 4 tiles, and pack_tile rounds each value to bfloat16 once.

// `value` rounded as pack_tile rounds a float32 DST datum. Exact for a
// `value` that float holds exactly.
bf16 packed(double value) {
  return exp_model::pack(std::bit_cast<std::uint32_t>(static_cast<float>(value)));
}

// Random bfloat16 values with a random sign, exponent 126 to 128 (magnitude
// 0.5 to 4), and a random 7-bit stored significand. Sums and products of two
// of them, and a + a * b, are exact in float32 but not in bfloat16.
std::vector<bf16> random_significands(std::mt19937 &rng, std::size_t n_tiles) {
  std::vector<bf16> values(n_tiles * tile_elements);
  for (auto &value : values) {
    const auto bits = rng();
    value = static_cast<bf16>((bits & 0x8000) | (126 + bits % 3) << 7 | (bits >> 8 & 0x7f));
  }
  return values;
}

void require_packed(double exact, bf16 actual, std::size_t index) {
  const bf16 expected = packed(exact);
  if (actual != expected) {
    FAIL(std::format("Mismatch at {}: expected {:#06x} ({}), got {:#06x} ({})", index, expected,
                     exact, actual, to_float(actual)));
  }
}

// Matmuls whose partial sums are exact in bfloat16, as in test_matmul,
// test_matmul_onto_copy (whose copy into DST takes the float32 path), and
// test_matmul_indexed (two DST tiles per acquire).
TEST_CASE("fp32_matmul") {
  arc::queue q;
  matmul_exact(q, matmul_plain, 11, float32_dst);
  matmul_exact(q, matmul_onto_copy, 12, float32_dst);
  matmul_exact(q, matmul_indexed, 13, float32_dst);
}

// A 64x1536 by 1536x128 matmul: K is 48 tiles, so each output sums 1536
// products of values in [0, 1), around 384, where a bfloat16 step is 2. With
// a bfloat16 DST the running sum loses bits at each of the 48 matmul_tiles
// and four fidelity phases (on hardware: mean error 1.48 steps, worst 7.2);
// with a float32 DST every output must be within one bfloat16 step of the
// exact product (the packer's rounding alone is half a step; on hardware:
// mean 0.25, worst 0.52). The third launch repeats the first, so a bfloat16
// kernel after a float32 one on the same core gives the same bits.
TEST_CASE("fp32_matmul_long_k") {
  arc::queue q;
  constexpr std::uint32_t Mt = 2, Kt = 48, Nt = 4;
  constexpr std::size_t M = Mt * 32, K = Kt * 32, N = Nt * 32;
  const auto a = matmul_host::random_vector(M * K, 21, 0.0f);
  const auto b = matmul_host::random_vector(K * N, 22, 0.0f);
  const auto exact = matmul_host::exact_matmul(a, b, M, N, K);
  const auto a_tiled = matmul_host::tilize(a, M, K);
  const auto b_tiled = arc_test::as_bytes(matmul_host::tilize(b, K, N));
  const auto run = [&](arc::dst_accumulation accumulation) {
    return matmul_host::untilize(arc_test::run_matmul_row(q, a_tiled, b_tiled,
                                                          arc::data_format::float16_b, Mt, Kt, Nt,
                                                          accumulation),
                                 M, N);
  };
  const auto bfloat16_output = run(arc::dst_accumulation::bfloat16);
  const auto float32_output = run(float32_dst);
  const auto repeated = run(arc::dst_accumulation::bfloat16);
  const auto bfloat16_errors = arc_test::errors_against(exact, bfloat16_output);
  const auto float32_errors = arc_test::errors_against(exact, float32_output);
  std::println("Error in bfloat16 steps: bfloat16 DST mean {:.3f}, max {:.3f}; float32 DST mean "
               "{:.3f}, max {:.3f}",
               bfloat16_errors.mean, bfloat16_errors.max, float32_errors.mean, float32_errors.max);
  // A bfloat16 DST run after a float32 one gives the same bits.
  REQUIRE(repeated == bfloat16_output);
  REQUIRE(float32_errors.max <= 1.0);
  // Otherwise these inputs would not tell the two modes apart.
  REQUIRE(bfloat16_errors.max > 1.0);
}

// FPU ops with float32 DST, bit for bit: copies, add, subtract, and products,
// each rounded once by the packer. The products accumulate onto a zero tile,
// onto a copy, and across all 4 DST tiles of a half after one mul_init.
TEST_CASE("fp32_binary") {
  arc::queue q;
  std::mt19937 rng(31);
  constexpr std::size_t n_tiles = 4;
  const auto a = random_significands(rng, n_tiles);
  const auto b = random_significands(rng, n_tiles);
  const auto x = [](const std::vector<bf16> &v, std::size_t i) -> double { return to_float(v[i]); };

  // a0 + b1, a1 - b0, a1 * b1 for tile pairs (a0, a1) and (b0, b1).
  const auto mixed = run_binary(q, a, b, mixed_ops, 2, 3, float32_dst);
  for (std::size_t i = 0; i < mixed.size(); ++i) {
    const auto step = i / (3 * tile_elements), op = i / tile_elements % 3, e = i % tile_elements;
    const auto at = [&](std::size_t t) { return (2 * step + t) * tile_elements + e; };
    const double exact = op == 0   ? x(a, at(0)) + x(b, at(1))
                         : op == 1 ? x(a, at(1)) - x(b, at(0))
                                   : x(a, at(1)) * x(b, at(1));
    require_packed(exact, mixed[i], i);
  }
  // a, a + b, b, a + a * b.
  const auto after_copy = run_binary(q, a, b, ops_after_copy, 1, 4, float32_dst);
  for (std::size_t i = 0; i < after_copy.size(); ++i) {
    const auto tile = i / (4 * tile_elements), op = i / tile_elements % 4;
    const auto e = tile * tile_elements + i % tile_elements;
    const double exact = op == 0   ? x(a, e)
                         : op == 1 ? x(a, e) + x(b, e)
                         : op == 2 ? x(b, e)
                                   : x(a, e) + x(a, e) * x(b, e);
    require_packed(exact, after_copy[i], i);
  }
  const auto block = run_binary(q, a, b, multiply_block, 4, 4, float32_dst);
  for (std::size_t i = 0; i < block.size(); ++i) {
    require_packed(x(a, i) * x(b, i), block[i], i);
  }
}

// SFPU loads and stores with float32 DST. For tiles a and b, copied into DST
// tiles 0 and 3 (the last tile of a half), one pass stores a * b into tile 1
// and a second pass loads it back and stores a * b - a into tile 2. Both are
// exact in float32, so each output is the exact value rounded once by the
// packer. A bfloat16 store would have truncated a * b.
TEST_CASE("fp32_sfpu") {
  arc::queue q;
  std::mt19937 rng(41);
  constexpr std::uint32_t n_tiles = 4;
  constexpr std::uint32_t outputs = 2;
  const auto a = random_significands(rng, n_tiles);
  const auto b = random_significands(rng, n_tiles);
  const arc::buffer_config in_config{.element_count = a.size(),
                                     .page_element_count = tile_elements,
                                     .location = arc::address_space::dram,
                                     .layout = arc::layout::interleaved};
  arc::buffer<bf16> a_dram(q, in_config);
  arc::buffer<bf16> b_dram(q, in_config);
  arc::buffer<bf16> out_dram(q, {.element_count = outputs * a.size(),
                                 .page_element_count = tile_elements,
                                 .location = arc::address_space::dram,
                                 .layout = arc::layout::interleaved});
  const arc::circular_buffer_config in_cb{
      .page_element_count = tile_elements, .page_count = 2, .cores = {core}};
  std::vector<bf16> output(outputs * a.size(), 0xffff);
  q.copy(std::span<const bf16>(a), a_dram);
  q.copy(std::span<const bf16>(b), b_dram);
  q.copy(std::span<const bf16>(output), out_dram);

  q.submit([&](arc::handler &h) {
    auto a_in = h.get_access(a_dram);
    auto b_in = h.get_access(b_dram);
    auto out_access = h.get_access(out_dram);
    arc::circular_buffer<bf16> in0(h, in_cb);
    arc::circular_buffer<bf16> in1(h, in_cb);
    arc::circular_buffer<bf16> out(
        h, {.page_element_count = tile_elements, .page_count = outputs, .cores = {core}});
    h.create_kernel<fp32_sfpu_reader>(reader_config, [=] {
      for (std::uint32_t i = 0; i < n_tiles; ++i) {
        arc::cb_reserve_back(in0, 1);
        arc::cb_reserve_back(in1, 1);
        arc::noc_async_read_page(i, a_in, in0);
        arc::noc_async_read_page(i, b_in, in1);
        arc::noc_async_read_barrier();
        arc::cb_push_back(in0, 1);
        arc::cb_push_back(in1, 1);
      }
    });
    h.create_kernel<fp32_sfpu_writer>(writer_config, [=] {
      for (std::uint32_t i = 0; i < n_tiles * outputs; i += outputs) {
        arc::cb_wait_front(out, outputs);
        for (std::uint32_t t = 0; t < outputs; ++t) {
          arc::noc_async_write_page(i + t, out_access, out, t);
        }
        arc::noc_async_write_barrier();
        arc::cb_pop_front(out, outputs);
      }
    });
    h.create_kernel<fp32_sfpu_compute>(compute_config, [=] {
      using arc::sfpu::dst_reg;
      using arc::sfpu::vfloat;
      arc::compute_kernel_hw_startup<arc::dst_accumulation::float32>(in0, in1, out);
      for (std::uint32_t i = 0; i < n_tiles; ++i) {
        arc::cb_wait_front(in0, 1);
        arc::cb_wait_front(in1, 1);
        arc::tile_regs_acquire();
        arc::copy_init(in0);
        arc::copy_tile(in0, 0, 0);
        arc::copy_init(in1);
        arc::copy_tile(in1, 0, 3);
        arc::sfpu::for_each_face(0, 3, 1, [](std::uint32_t x, std::uint32_t y, std::uint32_t p) {
          for (std::uint32_t r = 0; r < arc::sfpu::rows_per_face; ++r) {
            dst_reg[p + r] = vfloat(dst_reg[x + r]) * vfloat(dst_reg[y + r]);
          }
        });
        arc::sfpu::for_each_face(1, 0, 2, [](std::uint32_t p, std::uint32_t x, std::uint32_t d) {
          for (std::uint32_t r = 0; r < arc::sfpu::rows_per_face; ++r) {
            dst_reg[d + r] = vfloat(dst_reg[p + r]) - vfloat(dst_reg[x + r]);
          }
        });
        arc::tile_regs_commit();
        arc::tile_regs_wait();
        arc::cb_reserve_back(out, outputs);
        arc::pack_tile(1, out);
        arc::pack_tile(2, out);
        arc::cb_push_back(out, outputs);
        arc::cb_pop_front(in0, 1);
        arc::cb_pop_front(in1, 1);
        arc::tile_regs_release();
      }
    });
  });
  q.copy(out_dram, std::span(output)).wait_and_throw();

  for (std::size_t i = 0; i < output.size(); ++i) {
    const auto tile = i / (outputs * tile_elements), op = i / tile_elements % outputs;
    const auto e = tile * tile_elements + i % tile_elements;
    const double product = static_cast<double>(to_float(a[e])) * to_float(b[e]);
    require_packed(op == 0 ? product : product - to_float(a[e]), output[i], i);
  }
}

// exp_tile with float32 DST on every bfloat16 bit pattern, against the model:
// the same routine as with bfloat16 DST, stored as float32 and rounded by the
// packer. The float32 copy_tile adds SrcA to zero with ELWADD, which reads
// exponent 255 as an ordinary exponent and gives an infinity of the result's
// sign (MatrixUnitArithmetic.md), so a NaN reaches exp_tile as an infinity
// of its sign, and -NaN gives 0.
TEST_CASE("fp32_exp") {
  arc::queue q;
  std::vector<bf16> input(65536);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<bf16>(i);
  }
  const auto output = run_exp(q, input, float32_dst);
  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < input.size(); ++i) {
    const bool nan = (input[i] & 0x7f80) == 0x7f80 && (input[i] & 0x7f) != 0;
    const bf16 expected = exp_model::exp_float32(nan ? input[i] & 0xff80 : input[i]);
    if (output[i] != expected) {
      std::println("Mismatch at {}: exp({:#06x}) gave {:#06x}, expected {:#06x}", i, input[i],
                   output[i], expected);
      if (++mismatches == 10) {
        break;
      }
    }
  }
  REQUIRE(mismatches == 0);
}

// DST tile 4 is past the 4 tiles in each half of a float32 DST.
TEST_CASE("fp32_dst_out_of_range", "[simulator_traps]") {
  arc::queue q;
  REQUIRE_THROWS_MATCHES(
      q.submit([&](arc::handler &h) {
         arc::circular_buffer<bf16> cb(
             h, {.page_element_count = tile_elements, .page_count = 2, .cores = {core}});
         h.create_kernel<fp32_dst_compute>(compute_config, [=] {
           arc::compute_kernel_hw_startup<arc::dst_accumulation::float32>(cb, cb);
           arc::pack_tile(4, cb);
         });
       }).wait_and_throw(),
      std::runtime_error,
      arc_test::message_contains("failed: DST index past the half of DST in use"));
}

} // namespace
