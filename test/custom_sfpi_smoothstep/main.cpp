// ARC port of tt-metal's custom_sfpi_smoothstep example at v0.80.0:
// https://github.com/tenstorrent/tt-metal/tree/v0.80.0/tt_metal/programming_examples/custom_sfpi_smoothstep
//
// Differences from upstream:
// - Seeds the generator with 42, where upstream seeds it from std::random_device.
// - Fills the output buffer with NaN before the launch.
// - Writes the per-face SFPI smoothstep in the compute kernel. Upstream includes
//   smoothstep_tile_face from tt-metal's experimental ckernel_sfpu_smoothstep.h.

#include "../common/example.hpp"

#include <algorithm>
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
  arc::buffer<arc::bfloat16> dst_dram(q, dram_config);

  const arc::circular_buffer_config cb_config{
      .page_element_count = elements_per_tile,
      .page_count = tiles_per_cb,
      .cores = {core},
  };

  // src0 is random in [0, 1).
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> distribution(0.0f, 1.0f);
  std::vector<arc::bfloat16> a_data(total_elements);
  for (auto &val : a_data) {
    val = to_bfloat16(distribution(rng));
  }

  q.copy(std::span<const arc::bfloat16>(a_data), src0_dram);
  auto result = example::nan_filled(q, dst_dram);

  // The reader passes each tile to compute through src0_tiles. Compute
  // applies smoothstep on the SFPU and passes the result to the writer
  // through dst_tiles.
  q.submit([&](arc::handler &h) {
    auto src0 = h.get_access(src0_dram);
    auto dst = h.get_access(dst_dram);
    arc::circular_buffer<arc::bfloat16> cb_in0(h, cb_config);
    arc::circular_buffer<arc::bfloat16> cb_out0(h, cb_config);

    h.create_kernel<struct custom_sfpi_smoothstep_reader>(
        arc::data_movement_config{
            .cores = {core},
            .processor = arc::data_movement_processor::riscv_0,
            .noc = arc::noc::noc_0,
        },
        [=] {
          for (std::size_t i = 0; i < n_tiles; ++i) {
            arc::cb_reserve_back(cb_in0, 1);
            arc::noc_async_read_page(i, src0, cb_in0);
            arc::noc_async_read_barrier();
            arc::cb_push_back(cb_in0, 1);
          }
        });

    h.create_kernel<struct custom_sfpi_smoothstep_writer>(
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

    // One lambda, run on all three TRISCs: unpack, math, and pack.
    h.create_kernel<struct custom_sfpi_smoothstep_compute>(
        arc::compute_config{.cores = {core}}, [=] {
          // tt-metal's smoothstep_tile_face: smoothstep of one 16x16 face,
          // which starts at dst_reg row `row`.
          auto smoothstep_tile_face = [](std::uint32_t row, float edge0,
                                         [[maybe_unused]] float edge1, float inv_delta) {
            for (std::uint32_t i = 0; i < arc::sfpu::rows_per_face; ++i) {
              arc::sfpu::vfloat x = arc::sfpu::dst_reg[row + i];
              arc::sfpu::vfloat t = (x - edge0) * inv_delta;
              t = arc::sfpu::clamp(t, 0.0f, 1.0f);
              arc::sfpu::vfloat result = t * t * (3.0f - 2.0f * t);
              arc::sfpu::dst_reg[row + i] = result;
            }
          };

          arc::compute_kernel_hw_startup(cb_in0, cb_out0);
          arc::copy_init(cb_in0);

          constexpr float edge0 = 0.0f;
          constexpr float edge1 = 1.0f;
          constexpr float inv_delta = 1.0f / (edge1 - edge0);

          for (std::size_t i = 0; i < n_tiles; ++i) {
            arc::cb_wait_front(cb_in0, 1);
            arc::tile_regs_acquire();
            arc::copy_tile(cb_in0, 0, 0);
            arc::sfpu::for_each_face(
                0, [&](std::uint32_t row) { smoothstep_tile_face(row, edge0, edge1, inv_delta); });
            arc::tile_regs_commit();
            arc::tile_regs_wait();
            arc::cb_reserve_back(cb_out0, 1);
            arc::pack_tile(0, cb_out0);
            arc::cb_push_back(cb_out0, 1);
            arc::cb_pop_front(cb_in0, 1);
            arc::tile_regs_release();
          }
        });
  });

  q.copy(dst_dram, std::span(result)).wait_and_throw();

  // A loose tolerance, because bfloat16 keeps 8 significant bits.
  auto smoothstep = [](float edge0, float edge1, float x) {
    // Scale, bias and saturate x to 0..1 range
    x = (x - edge0) / (edge1 - edge0);
    x = std::clamp(x, 0.0f, 1.0f);
    // Evaluate polynomial
    return x * x * (3 - 2 * x);
  };
  return example::check_close("Custom SFPI smoothstep", result, 1e-2f, [&](std::size_t i) {
    return smoothstep(0.0f, 1.0f, to_float(a_data[i]));
  });
}
