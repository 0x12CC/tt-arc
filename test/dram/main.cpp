// ARC port of tt-metal's loopback example at v0.80.0:
// https://github.com/tenstorrent/tt-metal/tree/v0.80.0/tt_metal/programming_examples/loopback
//
// Differences from upstream:
// - Seeds the generator with 42, where upstream seeds it from std::random_device.
// - Fills the input with random bit patterns, NaN included, and compares bits. Upstream draws
//   floats from [0, 100).
// - Fills the output buffer with the complement of the input before the launch, so a page the
//   kernel does not write fails the check, whatever an earlier run left in DRAM.

#include "../common/example.hpp"

#include <algorithm>
#include <arc/arc.hpp>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <print>
#include <random>
#include <span>
#include <vector>

int main() {
  arc::queue q;
  arc::core_coord core{0, 0};

  constexpr std::size_t num_tiles = 50;
  constexpr std::size_t elements_per_tile = 32 * 32;
  constexpr std::size_t total_elements = elements_per_tile * num_tiles;
  constexpr std::size_t tile_bytes = sizeof(arc::bfloat16) * elements_per_tile;

  arc::buffer<arc::bfloat16> input_dram(q, example::dram_tiles(total_elements));
  arc::buffer<arc::bfloat16> output_dram(q, example::dram_tiles(total_elements));

  arc::buffer<arc::bfloat16> l1_scratchpad(q, {
                                                  .element_count = elements_per_tile,
                                                  .page_element_count = elements_per_tile,
                                                  .location = arc::address_space::l1,
                                                  .layout = arc::layout::interleaved,
                                                  .cores = {core},
                                              });

  std::vector<arc::bfloat16> input(total_elements);
  std::vector<arc::bfloat16> output(total_elements);
  std::mt19937 rng(42);
  std::uniform_int_distribution<std::uint16_t> distribution(0, 65535);
  for (auto &val : input) {
    val = distribution(rng);
  }

  for (std::size_t i = 0; i < total_elements; ++i) {
    output[i] = static_cast<arc::bfloat16>(~input[i]);
  }
  q.copy(std::span<const arc::bfloat16>(input), input_dram);
  q.copy(std::span<const arc::bfloat16>(output), output_dram);

  q.submit([&](arc::handler &h) {
    auto in_acc = h.get_access(input_dram);
    auto out_acc = h.get_access(output_dram);
    auto l1_acc = h.get_access(l1_scratchpad);

    h.create_kernel<struct dram_loopback>(
        arc::data_movement_config{
            .cores = {core},
            .processor = arc::data_movement_processor::riscv_0,
            .noc = arc::noc::noc_0,
        },
        [=] {
          for (std::size_t i = 0; i < num_tiles; ++i) {
            arc::noc_async_read_page(i, in_acc, l1_acc);
            arc::noc_async_read_barrier();

            arc::noc_async_write_page(i, out_acc, l1_acc);
            arc::noc_async_write_barrier();
          }
        });
  });

  auto download = q.copy(output_dram, std::span(output));
  download.wait();

  const bool pass = std::equal(input.begin(), input.end(), output.begin());
  std::println("DRAM test {}!", pass ? "passed" : "failed");
  return pass ? EXIT_SUCCESS : EXIT_FAILURE;
}
