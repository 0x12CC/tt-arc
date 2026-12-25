// A compute kernel that branches on the TRISC with a plain `if` on
// arc::current_trisc. Only the math branch names `doubled`, the number of tiles
// to double, but every pass sees the same captures, so the host's one set of
// arguments fits all three TRISCs.
#include <arc/arc.hpp>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <print>
#include <span>
#include <vector>

namespace {

arc::bfloat16 to_bfloat16(float value) {
  return static_cast<arc::bfloat16>(std::bit_cast<std::uint32_t>(value) >> 16);
}

float to_float(arc::bfloat16 value) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16);
}

} // namespace

int main() {
  arc::queue q;
  arc::core_coord core{0, 0};

  constexpr std::size_t n_tiles = 8;
  constexpr std::size_t elements_per_tile = 32 * 32;
  constexpr std::size_t total_elements = elements_per_tile * n_tiles;
  // Not a constant, so naming it captures it.
  std::uint32_t doubled = 3;

  const arc::buffer_config dram_config{
      .element_count = total_elements,
      .page_element_count = elements_per_tile,
      .location = arc::address_space::dram,
      .layout = arc::layout::interleaved,
  };
  arc::buffer<arc::bfloat16> src_dram(q, dram_config);
  arc::buffer<arc::bfloat16> dst_dram(q, dram_config);

  const arc::circular_buffer_config cb_config{
      .page_element_count = elements_per_tile,
      .page_count = 2,
      .cores = {core},
  };

  std::vector<arc::bfloat16> input(total_elements);
  // NaN, so an element the kernels do not write fails the check, whatever an
  // earlier run left in DRAM.
  std::vector<arc::bfloat16> result(total_elements, 0xffff);
  for (std::size_t i = 0; i < total_elements; ++i) {
    input[i] = to_bfloat16(static_cast<float>(i % 97) / 8.0f);
  }
  q.copy(std::span<const arc::bfloat16>(input), src_dram);
  q.copy(std::span<const arc::bfloat16>(result), dst_dram);

  q.submit([&](arc::handler &h) {
    auto src = h.get_access(src_dram);
    auto dst = h.get_access(dst_dram);
    arc::circular_buffer<arc::bfloat16> in(h, cb_config);
    arc::circular_buffer<arc::bfloat16> out(h, cb_config);

    h.create_kernel<struct trisc_passes_reader>(
        arc::data_movement_config{.cores = {core},
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_0},
        [=] {
          for (std::size_t i = 0; i < n_tiles; ++i) {
            arc::cb_reserve_back(in, 1);
            arc::noc_async_read_page(i, src, in);
            arc::noc_async_read_barrier();
            arc::cb_push_back(in, 1);
          }
        });

    h.create_kernel<struct trisc_passes_writer>(
        arc::data_movement_config{.cores = {core},
                                  .processor = arc::data_movement_processor::riscv_1,
                                  .noc = arc::noc::noc_1},
        [=] {
          for (std::size_t i = 0; i < n_tiles; ++i) {
            arc::cb_wait_front(out, 1);
            arc::noc_async_write_page(i, dst, out);
            arc::noc_async_write_barrier();
            arc::cb_pop_front(out, 1);
          }
        });

    h.create_kernel<struct trisc_passes_compute>(arc::compute_config{.cores = {core}}, [=] {
      arc::compute_kernel_hw_startup(in, out);
      arc::copy_init(in);
      for (std::uint32_t i = 0; i < n_tiles; ++i) {
        arc::cb_wait_front(in, 1);
        arc::tile_regs_acquire();
        arc::copy_tile(in, 0, 0);
        if (arc::current_trisc == arc::trisc::math) {
          if (i < doubled) {
            arc::sfpu::for_each_face(0, 0, 0, [](std::uint32_t row, std::uint32_t, std::uint32_t) {
              for (std::uint32_t r = 0; r < arc::sfpu::rows_per_face; ++r) {
                arc::sfpu::vfloat x = arc::sfpu::dst_reg[row + r];
                arc::sfpu::dst_reg[row + r] = x + x;
              }
            });
          }
        }
        arc::tile_regs_commit();
        arc::tile_regs_wait();
        arc::cb_reserve_back(out, 1);
        arc::pack_tile(0, out);
        arc::cb_push_back(out, 1);
        arc::cb_pop_front(in, 1);
        arc::tile_regs_release();
      }
    });
  });

  q.copy(dst_dram, std::span(result)).wait_and_throw();

  bool pass = true;
  for (std::size_t i = 0; pass && i < total_elements; ++i) {
    const float scale = i / elements_per_tile < doubled ? 2.0f : 1.0f;
    const float expected = to_float(input[i]) * scale;
    const float actual = to_float(result[i]);
    // Written so that a NaN fails.
    if (!(std::abs(expected - actual) <= 1e-2f * std::abs(expected) + 1e-3f)) {
      std::println(stderr, "Mismatch at {}: expected {}, got {}", i, expected, actual);
      pass = false;
    }
  }
  std::println("TRISC passes test {}!", pass ? "passed" : "failed");
  return pass ? EXIT_SUCCESS : EXIT_FAILURE;
}
