#pragma once

// A one-core tile matmul that test/compute and test/bfp8 share, and the
// bfloat16-step error measures they check its output with.

#include "example.hpp"

#include <arc/arc.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace arc_test {

// At namespace scope: run_matmul_row calls host lambdas inside its command
// group, which can number that lambda differently in the host and device
// passes, and a name declared inline would take its number.
struct matmul_row_reader;
struct matmul_row_writer;
struct matmul_row_compute;

template <typename T> std::vector<std::uint8_t> as_bytes(const std::vector<T> &values) {
  std::vector<std::uint8_t> result(values.size() * sizeof(T));
  std::memcpy(result.data(), values.data(), result.size());
  return result;
}

// Multiplies A (Mt x Kt bfloat16 tiles) by B (Kt x Nt tiles in `b_format`),
// with Nt at most 4, on core (0, 0), and returns the tiled output. Each
// acquire accumulates one row of output tiles in DST tiles 0 to Nt - 1, as a
// decode step's projection does, so in float32 mode it fills a half of DST.
// With `init_from_other_buffers`, matmul_init names two other circular
// buffers in the operands' formats, as tt-metal allows.
inline std::vector<arc::bfloat16>
run_matmul_row(arc::queue &q, const std::vector<arc::bfloat16> &a, std::span<const std::uint8_t> b,
               arc::data_format b_format, std::uint32_t Mt, std::uint32_t Kt, std::uint32_t Nt,
               arc::dst_accumulation accumulation, bool init_from_other_buffers = false) {
  using bf16 = arc::bfloat16;
  constexpr std::size_t tile_elements = 32 * 32;
  const arc::core_set core{{0, 0}};
  const std::uint32_t fp32 = accumulation == arc::dst_accumulation::float32;
  const std::uint32_t other_init = init_from_other_buffers;
  const auto b_page = arc::tile_bytes(b_format);
  arc::buffer<bf16> a_dram(q, example::dram_tiles(a.size()));
  arc::buffer<std::uint8_t> b_dram(q, {.element_count = b.size(), .page_element_count = b_page});
  arc::buffer<bf16> out_dram(q, example::dram_tiles(Mt * Nt * tile_elements));
  // NaN, so a tile the kernels do not write fails the check, whatever an
  // earlier run left in DRAM.
  std::vector<bf16> output(Mt * Nt * tile_elements, 0xffff);
  q.copy(std::span(a), a_dram);
  q.copy(b, b_dram);
  q.copy(std::span<const bf16>(output), out_dram);
  q.submit([&](arc::handler &h) {
    auto a_in = h.get_access(a_dram);
    auto b_in = h.get_access(b_dram);
    auto out_access = h.get_access(out_dram);
    const auto tiles = [&](std::uint32_t pages) {
      return arc::circular_buffer_config{
          .page_element_count = tile_elements, .page_count = pages, .cores = core};
    };
    const auto b_tiles = [&](std::uint32_t pages) {
      return arc::circular_buffer_config{
          .page_element_count = b_page, .page_count = pages, .cores = core, .format = b_format};
    };
    arc::circular_buffer<bf16> in0(h, tiles(2));
    arc::circular_buffer<std::uint8_t> in1(h, b_tiles(2 * Nt));
    arc::circular_buffer<bf16> out(h, tiles(2 * Nt));
    arc::circular_buffer<bf16> init_in0(h, tiles(1));
    arc::circular_buffer<std::uint8_t> init_in1(h, b_tiles(1));
    h.create_kernel<matmul_row_reader>(
        arc::data_movement_config{.cores = core,
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_0},
        [=] {
          for (std::uint32_t mt = 0; mt < Mt; ++mt) {
            for (std::uint32_t kt = 0; kt < Kt; ++kt) {
              arc::cb_reserve_back(in0, 1);
              arc::cb_reserve_back(in1, Nt);
              arc::noc_async_read_page(mt * Kt + kt, a_in, in0);
              for (std::uint32_t nt = 0; nt < Nt; ++nt) {
                arc::noc_async_read_page(kt * Nt + nt, b_in, in1, nt);
              }
              arc::noc_async_read_barrier();
              arc::cb_push_back(in0, 1);
              arc::cb_push_back(in1, Nt);
            }
          }
        });
    h.create_kernel<matmul_row_writer>(
        arc::data_movement_config{.cores = core,
                                  .processor = arc::data_movement_processor::riscv_1,
                                  .noc = arc::noc::noc_1},
        [=] {
          for (std::uint32_t mt = 0; mt < Mt; ++mt) {
            arc::cb_wait_front(out, Nt);
            for (std::uint32_t nt = 0; nt < Nt; ++nt) {
              arc::noc_async_write_page(mt * Nt + nt, out_access, out, nt);
            }
            arc::noc_async_write_barrier();
            arc::cb_pop_front(out, Nt);
          }
        });
    h.create_kernel<matmul_row_compute>(arc::compute_config{.cores = core}, [=] {
      if (fp32 != 0) {
        arc::compute_kernel_hw_startup<arc::src_order::reverse, arc::dst_accumulation::float32>(
            in0, in1, out);
      } else {
        arc::compute_kernel_hw_startup<arc::src_order::reverse>(in0, in1, out);
      }
      if (other_init != 0) {
        arc::matmul_init(init_in0, init_in1);
      } else {
        arc::matmul_init(in0, in1);
      }
      for (std::uint32_t mt = 0; mt < Mt; ++mt) {
        arc::tile_regs_acquire();
        for (std::uint32_t kt = 0; kt < Kt; ++kt) {
          arc::cb_wait_front(in0, 1);
          arc::cb_wait_front(in1, Nt);
          for (std::uint32_t nt = 0; nt < Nt; ++nt) {
            arc::matmul_tiles(in0, in1, 0, nt, nt);
          }
          arc::cb_pop_front(in0, 1);
          arc::cb_pop_front(in1, Nt);
        }
        arc::tile_regs_commit();
        arc::tile_regs_wait();
        arc::cb_reserve_back(out, Nt);
        for (std::uint32_t nt = 0; nt < Nt; ++nt) {
          arc::pack_tile(nt, out);
        }
        arc::cb_push_back(out, Nt);
        arc::tile_regs_release();
      }
    });
  });
  q.copy(out_dram, std::span(output)).wait_and_throw();
  return output;
}

// The error of `actual` against `exact`, in bfloat16 steps at `exact`.
inline double bfloat16_steps(double exact, arc::bfloat16 actual) {
  int exponent = 0;
  std::frexp(exact, &exponent);
  return std::abs(example::to_float(actual) - exact) / std::ldexp(1.0, exponent - 8);
}

struct step_errors {
  double mean = 0;
  double max = 0;
};

inline step_errors errors_against(const std::vector<double> &exact,
                                  const std::vector<arc::bfloat16> &actual) {
  step_errors errors;
  for (std::size_t i = 0; i < exact.size(); ++i) {
    const double error = bfloat16_steps(exact[i], actual[i]);
    errors.mean += error / static_cast<double>(exact.size());
    // Written so that a NaN counts as the largest error.
    errors.max = error <= errors.max ? errors.max : error;
  }
  return errors;
}

} // namespace arc_test
