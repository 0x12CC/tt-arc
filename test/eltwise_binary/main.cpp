// ARC port of tt-metal's eltwise_binary example at v0.80.0:
// https://github.com/tenstorrent/tt-metal/tree/v0.80.0/tt_metal/programming_examples/eltwise_binary
//
// Differences from upstream:
// - Seeds the generator with 42, where upstream seeds it from std::random_device.
// - Fills the output buffer with NaN before the launch.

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
  constexpr std::size_t tiles_per_cb = 2;

  const auto dram_config = example::dram_tiles(total_elements);
  arc::buffer<arc::bfloat16> src0_dram(q, dram_config);
  arc::buffer<arc::bfloat16> src1_dram(q, dram_config);
  arc::buffer<arc::bfloat16> dst_dram(q, dram_config);

  const arc::circular_buffer_config cb_config{
      .page_element_count = elements_per_tile,
      .page_count = tiles_per_cb,
      .cores = {core},
  };

  // src0 is random in [0, 1), and src1 is all -1.
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> distribution(0.0f, 1.0f);
  std::vector<arc::bfloat16> a_data(total_elements);
  for (auto &val : a_data) {
    val = to_bfloat16(distribution(rng));
  }
  constexpr float val_to_add = -1.0f;
  std::vector<arc::bfloat16> b_data(total_elements, to_bfloat16(val_to_add));

  q.copy(std::span<const arc::bfloat16>(a_data), src0_dram);
  q.copy(std::span<const arc::bfloat16>(b_data), src1_dram);
  auto result = example::nan_filled(q, dst_dram);

  // The reader feeds both inputs to compute through src0_tiles and
  // src1_tiles. Compute adds each pair of tiles on the FPU and passes the sum
  // to the writer through dst_tiles.
  q.submit([&](arc::handler &h) {
    auto src0 = h.get_access(src0_dram);
    auto src1 = h.get_access(src1_dram);
    auto dst = h.get_access(dst_dram);
    arc::circular_buffer<arc::bfloat16> cb_in0(h, cb_config);
    arc::circular_buffer<arc::bfloat16> cb_in1(h, cb_config);
    arc::circular_buffer<arc::bfloat16> cb_out0(h, cb_config);

    h.create_kernel<struct eltwise_binary_reader>(
        arc::data_movement_config{
            .cores = {core},
            .processor = arc::data_movement_processor::riscv_0,
            .noc = arc::noc::noc_0,
        },
        [=] {
          for (std::size_t i = 0; i < n_tiles; ++i) {
            arc::cb_reserve_back(cb_in0, 1);
            arc::cb_reserve_back(cb_in1, 1);
            arc::noc_async_read_page(i, src0, cb_in0);
            arc::noc_async_read_page(i, src1, cb_in1);
            arc::noc_async_read_barrier();
            arc::cb_push_back(cb_in0, 1);
            arc::cb_push_back(cb_in1, 1);
          }
        });

    h.create_kernel<struct eltwise_binary_writer>(
        arc::data_movement_config{
            .cores = {core},
            .processor = arc::data_movement_processor::riscv_1,
            .noc = arc::noc::noc_1,
        },
        [=] {
          for (std::size_t i = 0; i < n_tiles; ++i) {
            arc::cb_wait_front(cb_out0, 1);
            arc::noc_async_write_page(i, dst, cb_out0);
            arc::noc_async_write_barrier();
            arc::cb_pop_front(cb_out0, 1);
          }
        });

    // tt-metal builds this kernel with MathFidelity::HiFi4, which add_tiles
    // ignores: an FPU add always runs at LoFi.
    h.create_kernel<struct eltwise_binary_compute>(arc::compute_config{.cores = {core}}, [=] {
      constexpr std::uint32_t dst_reg = 0;
      arc::compute_kernel_hw_startup(cb_in0, cb_in1, cb_out0);
      arc::add_init(cb_in0, cb_in1);

      for (std::size_t i = 0; i < n_tiles; ++i) {
        arc::cb_wait_front(cb_in0, 1);
        arc::cb_wait_front(cb_in1, 1);
        arc::tile_regs_acquire();
        arc::add_tiles(cb_in0, cb_in1, 0, 0, dst_reg);
        arc::tile_regs_commit();
        arc::tile_regs_wait();
        arc::cb_reserve_back(cb_out0, 1);
        arc::pack_tile(dst_reg, cb_out0);
        arc::cb_push_back(cb_out0, 1);
        arc::cb_pop_front(cb_in0, 1);
        arc::cb_pop_front(cb_in1, 1);
        arc::tile_regs_release();
      }
    });
  });

  q.copy(dst_dram, std::span(result)).wait_and_throw();

  // A loose tolerance, because bfloat16 keeps 8 significant bits.
  return example::check_close("Eltwise binary", result, 1e-2f,
                              [&](std::size_t i) { return to_float(a_data[i]) + val_to_add; });
}
