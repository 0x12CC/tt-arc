// Runs arc::sfpu on a tile in float32 DST, in an image whose only compute
// kernel starts in float32 mode. arc++ --arc-link then starts the device
// library's DST mode flag as float32, and LTO folds it, so the SFPU row loads
// and stores use constant formats. test/compute mixes both modes in one image
// and so never takes that path.
//
// Each x is a multiple of 1/8 in [-2, 2), so x * x - x is exact in float32.
// The packer rounds it to bfloat16 with ties away from zero. A bfloat16 DST
// would truncate it instead: x = -15/8 gives 345/64, which packs as 346/64
// from float32 DST and 344/64 from bfloat16 DST.

#include <arc/arc.hpp>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <print>
#include <span>
#include <vector>

namespace {

constexpr std::size_t tile_elements = 32 * 32;

float to_float(arc::bfloat16 value) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16);
}

// The packer's float32 to bfloat16 rounding for finite normal values: round
// the magnitude to nearest, ties away from zero.
arc::bfloat16 round_to_bfloat16(float value) {
  return static_cast<arc::bfloat16>((std::bit_cast<std::uint32_t>(value) + 0x8000) >> 16);
}

} // namespace

int main() {
  arc::queue q;
  const arc::core_set core{{0, 0}};
  const arc::buffer_config dram_tile{.element_count = tile_elements,
                                     .page_element_count = tile_elements,
                                     .location = arc::address_space::dram};
  arc::buffer<arc::bfloat16> input(q, dram_tile);
  arc::buffer<arc::bfloat16> output(q, dram_tile);

  std::vector<arc::bfloat16> x(tile_elements);
  std::vector<arc::bfloat16> expected(tile_elements);
  for (std::size_t i = 0; i < tile_elements; ++i) {
    const float value = static_cast<float>(static_cast<int>(i % 32) - 16) / 8;
    x[i] = static_cast<arc::bfloat16>(std::bit_cast<std::uint32_t>(value) >> 16);
    expected[i] = round_to_bfloat16(value * value - value);
  }
  // NaN, so an element the kernel does not write fails the check.
  std::vector<arc::bfloat16> result(tile_elements, 0xffff);
  q.copy(std::span<const arc::bfloat16>(x), input);
  q.copy(std::span<const arc::bfloat16>(result), output);

  const arc::circular_buffer_config cb_config{
      .page_element_count = tile_elements, .page_count = 1, .cores = core};
  q.submit([&](arc::handler &h) {
    auto in_dram = h.get_access(input);
    auto out_dram = h.get_access(output);
    arc::circular_buffer<arc::bfloat16> in(h, cb_config);
    arc::circular_buffer<arc::bfloat16> out(h, cb_config);
    h.create_kernel<struct float32_image_reader>(
        arc::data_movement_config{.cores = core,
                                  .processor = arc::data_movement_processor::riscv_1,
                                  .noc = arc::noc::noc_1},
        [=] {
          arc::cb_reserve_back(in, 1);
          arc::noc_async_read_page(0, in_dram, in);
          arc::noc_async_read_barrier();
          arc::cb_push_back(in, 1);
        });
    h.create_kernel<struct float32_image_writer>(
        arc::data_movement_config{.cores = core,
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_0},
        [=] {
          arc::cb_wait_front(out, 1);
          arc::noc_async_write_page(0, out_dram, out);
          arc::noc_async_write_barrier();
          arc::cb_pop_front(out, 1);
        });
    h.create_kernel<struct float32_image_compute>(arc::compute_config{.cores = core}, [=] {
      arc::compute_kernel_hw_startup<arc::dst_accumulation::float32>(in, out);
      arc::copy_init(in);
      arc::cb_wait_front(in, 1);
      arc::tile_regs_acquire();
      arc::copy_tile(in, 0, 0);
      arc::sfpu::for_each_face(0, [](std::uint32_t row) {
        for (std::uint32_t r = 0; r < arc::sfpu::rows_per_face; ++r) {
          arc::sfpu::vfloat value = arc::sfpu::dst_reg[row + r];
          arc::sfpu::dst_reg[row + r] = value * value - value;
        }
      });
      arc::tile_regs_commit();
      arc::tile_regs_wait();
      arc::cb_reserve_back(out, 1);
      arc::pack_tile(0, out);
      arc::cb_push_back(out, 1);
      arc::cb_pop_front(in, 1);
      arc::tile_regs_release();
    });
  });
  q.copy(output, std::span(result)).wait_and_throw();

  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < tile_elements; ++i) {
    if (result[i] != expected[i] && mismatches++ < 8) {
      std::println(stderr, "Mismatch at {}: x = {}, expected {}, got {}", i, to_float(x[i]),
                   to_float(expected[i]), to_float(result[i]));
    }
  }
  std::println("float32 image test {}", mismatches == 0 ? "passed" : "failed");
  return mismatches == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
