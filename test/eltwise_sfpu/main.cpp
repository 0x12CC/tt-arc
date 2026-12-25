// ARC port of tt-metal's eltwise_sfpu example at v0.80.0:
// https://github.com/tenstorrent/tt-metal/tree/v0.80.0/tt_metal/programming_examples/eltwise_sfpu
//
// Differences from upstream:
// - Seeds the generator with 42, where upstream seeds it from std::random_device.
// - Fills the output buffer with NaN before the launch.

#include "../common/example.hpp"

#include <arc/arc.hpp>
#include <cmath>
#include <cstddef>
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
  constexpr std::size_t num_input_tiles = 2;

  const auto dram_config = example::dram_tiles(total_elements);
  arc::buffer<arc::bfloat16> src0_dram(q, dram_config);
  arc::buffer<arc::bfloat16> dst_dram(q, dram_config);

  const arc::circular_buffer_config cb_config{
      .page_element_count = elements_per_tile,
      .page_count = num_input_tiles,
      .cores = {core},
  };

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  std::vector<arc::bfloat16> src0_vec(total_elements);
  for (auto &v : src0_vec) {
    v = to_bfloat16(dist(rng));
  }

  q.copy(std::span<const arc::bfloat16>(src0_vec), src0_dram);
  auto result_vec = example::nan_filled(q, dst_dram);

  // The reader feeds the input to compute through src0_tiles. Compute takes
  // e^x of each tile on the SFPU and passes it to the writer through
  // output_tiles. As in tt-metal, the reader runs on RISCV_1 and the writer
  // on RISCV_0.
  q.submit([&](arc::handler &h) {
    auto in0 = h.get_access(src0_dram);
    auto out0 = h.get_access(dst_dram);
    arc::circular_buffer<arc::bfloat16> cb_in0(h, cb_config);
    arc::circular_buffer<arc::bfloat16> cb_out0(h, cb_config);

    h.create_kernel<struct eltwise_sfpu_reader>(
        arc::data_movement_config{
            .cores = {core},
            .processor = arc::data_movement_processor::riscv_1,
            .noc = arc::noc::noc_1,
        },
        [=] {
          for (std::size_t i = 0; i < n_tiles; ++i) {
            arc::cb_reserve_back(cb_in0, 1);
            arc::noc_async_read_page(i, in0, cb_in0);
            arc::noc_async_read_barrier();
            arc::cb_push_back(cb_in0, 1);
          }
        });

    h.create_kernel<struct eltwise_sfpu_writer>(
        arc::data_movement_config{
            .cores = {core},
            .processor = arc::data_movement_processor::riscv_0,
            .noc = arc::noc::noc_0,
        },
        [=] {
          for (std::size_t i = 0; i < n_tiles; ++i) {
            arc::cb_wait_front(cb_out0, 1);
            arc::noc_async_write_page(i, out0, cb_out0);
            arc::noc_async_write_barrier();
            arc::cb_pop_front(cb_out0, 1);
          }
        });

    // tt-metal builds this kernel with MathFidelity::HiFi4 and
    // math_approx_mode = false. Only the SFPU computes here, and exp_tile
    // runs tt-metal's accurate exp, which ignores both.
    h.create_kernel<struct eltwise_sfpu_compute>(arc::compute_config{.cores = {core}}, [=] {
      arc::compute_kernel_hw_startup(cb_in0, cb_out0);
      arc::copy_init(cb_in0);
      arc::exp_tile_init();
      for (std::size_t i = 0; i < n_tiles; ++i) {
        arc::tile_regs_acquire();
        arc::cb_wait_front(cb_in0, 1);
        arc::copy_tile(cb_in0, 0, 0);
        arc::exp_tile(0);
        arc::tile_regs_commit();
        arc::tile_regs_wait();
        arc::cb_reserve_back(cb_out0, 1);
        arc::pack_tile(0, cb_out0);
        arc::cb_pop_front(cb_in0, 1);
        arc::tile_regs_release();
        arc::cb_push_back(cb_out0, 1);
      }
    });
  });

  q.copy(dst_dram, std::span(result_vec)).wait_and_throw();

  // tt-metal's tolerance: 3 to 6 bfloat16 steps on [1, e), loose enough to
  // pass a wrong 1/ln 2. compute_exp in test/compute checks exp bit for bit.
  return example::check_close("Eltwise SFPU", result_vec, 5e-2f, [&](std::size_t i) {
    return to_float(to_bfloat16(std::exp(to_float(src0_vec[i]))));
  });
}
