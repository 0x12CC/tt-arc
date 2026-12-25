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

// Copies 50 tiles from DRAM to DRAM through a two-page circular buffer, with
// an NCRISC reader on NoC0 and a BRISC writer on NoC1, and changes each tile
// with the CPU on the way: the reader XORs it with 0x5555 through
// get_write_ptr, and the writer inverts it through get_read_ptr. No other test
// calls get_read_ptr.
int main() {
  arc::queue q;
  arc::core_coord core{0, 0};

  constexpr std::size_t num_tiles = 50;
  constexpr std::size_t elements_per_tile = 32 * 32;
  constexpr std::size_t total_elements = elements_per_tile * num_tiles;
  // Two pages let the reader fill one tile while the writer drains the other.
  constexpr std::size_t cb_pages = 2;

  arc::buffer<arc::bfloat16> input_dram(q, example::dram_tiles(total_elements));
  arc::buffer<arc::bfloat16> output_dram(q, example::dram_tiles(total_elements));

  std::vector<arc::bfloat16> input(total_elements);
  std::vector<arc::bfloat16> output(total_elements);
  std::mt19937 rng(42);
  std::uniform_int_distribution<std::uint16_t> distribution(0, 65535);
  for (auto &val : input) {
    val = distribution(rng);
  }

  // The complement of each expected element, so an element the kernels do
  // not write fails the check, whatever an earlier run left in DRAM.
  for (std::size_t i = 0; i < total_elements; ++i) {
    output[i] = static_cast<arc::bfloat16>(~(input[i] ^ 0xaaaa));
  }
  q.copy(std::span<const arc::bfloat16>(input), input_dram);
  q.copy(std::span<const arc::bfloat16>(output), output_dram);

  // The two kernels start together.
  q.submit([&](arc::handler &h) {
    auto in_acc = h.get_access(input_dram);
    auto out_acc = h.get_access(output_dram);
    arc::circular_buffer<arc::bfloat16> cb(h, {
                                                  .page_element_count = elements_per_tile,
                                                  .page_count = cb_pages,
                                                  .cores = {core},
                                              });

    // Reader on NCRISC (RISCV_1): DRAM to the circular buffer over NoC0, then
    // XORs each tile in place with the CPU.
    h.create_kernel<struct dram_cb_cpu_reader>(
        arc::data_movement_config{
            .cores = {core},
            .processor = arc::data_movement_processor::riscv_1,
            .noc = arc::noc::noc_0,
        },
        [=] {
          for (std::size_t i = 0; i < num_tiles; ++i) {
            arc::cb_reserve_back(cb, 1);
            arc::noc_async_read_page(i, in_acc, cb);
            arc::noc_async_read_barrier();
            auto *tile = arc::get_write_ptr(cb);
            for (std::size_t k = 0; k < elements_per_tile; ++k) {
              tile[k] = static_cast<arc::bfloat16>(tile[k] ^ 0x5555);
            }
            arc::cb_push_back(cb, 1);
          }
        });

    // Writer on BRISC (RISCV_0): inverts each tile in place with the CPU, then
    // writes it from the circular buffer to DRAM over NoC1.
    h.create_kernel<struct dram_cb_cpu_writer>(
        arc::data_movement_config{
            .cores = {core},
            .processor = arc::data_movement_processor::riscv_0,
            .noc = arc::noc::noc_1,
        },
        [=] {
          for (std::size_t i = 0; i < num_tiles; ++i) {
            arc::cb_wait_front(cb, 1);
            auto *tile = arc::get_read_ptr(cb);
            for (std::size_t k = 0; k < elements_per_tile; ++k) {
              tile[k] = static_cast<arc::bfloat16>(~tile[k]);
            }
            arc::noc_async_write_page(i, out_acc, cb);
            arc::noc_async_write_barrier();
            arc::cb_pop_front(cb, 1);
          }
        });
  });

  auto download = q.copy(output_dram, std::span(output));
  download.wait_and_throw();

  const bool pass = std::equal(input.begin(), input.end(), output.begin(),
                               [](arc::bfloat16 in, arc::bfloat16 out) {
                                 return out == static_cast<arc::bfloat16>(in ^ 0xaaaa);
                               });
  std::println("DRAM CB CPU test {}!", pass ? "passed" : "failed");
  return pass ? EXIT_SUCCESS : EXIT_FAILURE;
}
