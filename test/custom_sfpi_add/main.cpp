// ARC port of tt-metal's custom_sfpi_add example at v0.80.0:
// https://github.com/tenstorrent/tt-metal/tree/v0.80.0/tt_metal/programming_examples/custom_sfpi_add
//
// Differences from upstream:
// - Seeds the generator with 42, where upstream seeds it from std::random_device.
// - Fills the output buffer with NaN before the launch.
// - Writes the per-face SFPI add in the compute kernel. Upstream includes my_add_tile_face from
//   tt-metal's experimental ckernel_sfpu_custom_add.h.

#include "../common/example.hpp"

#include <arc/arc.hpp>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

using example::elements_per_tile;
using example::to_bfloat16;
using example::to_float;

int main() {
  arc::queue q;
  arc::core_coord core{0, 0};

  constexpr std::size_t n_tiles = 64;
  constexpr std::size_t total_elements = elements_per_tile * n_tiles;
  // Two pages per circular buffer let each producer fill one tile while its
  // consumer works on the other.
  constexpr std::size_t cb_pages = 2;

  const auto dram_config = example::dram_tiles(total_elements);
  arc::buffer<arc::bfloat16> src0_dram(q, dram_config);
  arc::buffer<arc::bfloat16> src1_dram(q, dram_config);
  arc::buffer<arc::bfloat16> dst_dram(q, dram_config);

  const arc::circular_buffer_config cb_config{
      .page_element_count = elements_per_tile,
      .page_count = cb_pages,
      .cores = {core},
  };

  constexpr float val_to_add = -1.0f;
  std::vector<arc::bfloat16> a_data(total_elements);
  std::vector<arc::bfloat16> b_data(total_elements, to_bfloat16(val_to_add));
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> distribution(0.0f, 1.0f);
  for (auto &val : a_data) {
    val = to_bfloat16(distribution(rng));
  }

  q.copy(std::span<const arc::bfloat16>(a_data), src0_dram);
  q.copy(std::span<const arc::bfloat16>(b_data), src1_dram);
  auto result = example::nan_filled(q, dst_dram);

  // The three kernels start together and pass tiles through the circular
  // buffers: reader to compute through in0 and in1, compute to writer through
  // out.
  q.submit([&](arc::handler &h) {
    auto src0 = h.get_access(src0_dram);
    auto src1 = h.get_access(src1_dram);
    auto dst = h.get_access(dst_dram);
    arc::circular_buffer<arc::bfloat16> in0(h, cb_config);
    arc::circular_buffer<arc::bfloat16> in1(h, cb_config);
    arc::circular_buffer<arc::bfloat16> out(h, cb_config);

    h.create_kernel<struct custom_sfpi_add_reader>(
        arc::data_movement_config{
            .cores = {core},
            .processor = arc::data_movement_processor::riscv_0,
            .noc = arc::noc::noc_0,
        },
        [=] {
          for (std::size_t i = 0; i < n_tiles; ++i) {
            arc::cb_reserve_back(in0, 1);
            arc::cb_reserve_back(in1, 1);
            arc::noc_async_read_page(i, src0, in0);
            arc::noc_async_read_page(i, src1, in1);
            arc::noc_async_read_barrier();
            arc::cb_push_back(in0, 1);
            arc::cb_push_back(in1, 1);
          }
        });

    h.create_kernel<struct custom_sfpi_add_writer>(
        arc::data_movement_config{
            .cores = {core},
            .processor = arc::data_movement_processor::riscv_1,
            .noc = arc::noc::noc_1,
        },
        [=] {
          for (std::size_t i = 0; i < n_tiles; ++i) {
            arc::cb_wait_front(out, 1);
            arc::noc_async_write_page(i, dst, out);
            arc::noc_async_write_barrier();
            arc::cb_pop_front(out, 1);
          }
        });

    // One lambda, run on all three TRISCs: unpack, math, and pack.
    h.create_kernel<struct custom_sfpi_add_compute>(arc::compute_config{.cores = {core}}, [=] {
      arc::compute_kernel_hw_startup(in0, out);
      arc::copy_init(in0);

      for (std::size_t i = 0; i < n_tiles; ++i) {
        arc::cb_wait_front(in0, 1);
        arc::cb_wait_front(in1, 1);

        arc::tile_regs_acquire();
        arc::copy_tile(in0, 0, 0);
        arc::copy_tile(in1, 0, 1);
        arc::sfpu::for_each_face(
            0, 1, 0, [](std::uint32_t a_row, std::uint32_t b_row, std::uint32_t sum_row) {
              for (std::uint32_t r = 0; r < arc::sfpu::rows_per_face; ++r) {
                arc::sfpu::vfloat a = arc::sfpu::dst_reg[a_row + r];
                arc::sfpu::vfloat b = arc::sfpu::dst_reg[b_row + r];
                arc::sfpu::dst_reg[sum_row + r] = a + b;
              }
            });
        arc::tile_regs_commit();

        arc::tile_regs_wait();
        arc::cb_reserve_back(out, 1);
        arc::pack_tile(0, out);
        arc::cb_push_back(out, 1);
        arc::cb_pop_front(in0, 1);
        arc::cb_pop_front(in1, 1);
        arc::tile_regs_release();
      }
    });
  });

  auto download = q.copy(dst_dram, std::span(result));
  download.wait_and_throw();

  // bfloat16 keeps 8 bits of mantissa, so a result in (-1, 0] is off by up to
  // 2^-8 from the float sum.
  return example::check_close("Custom SFPI add", result, 1e-2f,
                              [&](std::size_t i) { return to_float(a_data[i]) + val_to_add; });
}
