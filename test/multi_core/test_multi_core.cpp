// The copy cases split tiles over cores with arc::this_core(): each core reads
// its share from DRAM, copies it through a compute kernel, writes it back, and
// records its identity in a per-core DRAM slot.
#include "../common/arc_catch.hpp"
#include "../common/matmul_host.hpp"
#include "../common/recorder.hpp"

#include <algorithm>
#include <arc/arc.hpp>
#include <chrono>
#include <cstdint>
#include <format>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using arc_test::recorder;
using arc_test::slot_words;
using bf16 = arc::bfloat16;
constexpr std::uint32_t tile = 32 * 32;

// Kernel names declared inside a function can mangle differently on the host
// and the device.
struct split_reader;
struct split_compute;
struct split_writer;
struct plain_reader;
struct flipping_reader;
struct union_writer;
struct failing_kernel;
struct missing_cb_kernel;
struct aliased_cb_kernel;
struct aliased_share_kernel;
struct address_kernel;
struct leave_page;
struct fill_and_drain;
struct shared_writer;
struct matmul_reader;
struct matmul_writer;
struct matmul_compute;
struct placement_a;
struct placement_b;
struct placement_compute_a;
struct placement_compute_b;

// The tiles [begin, end) of position `index` of `count`, for a kernel whose
// position differs from its this_core().index, as in test_split_readers.
matmul_host::tile_range share(std::uint32_t tiles, std::uint32_t index, std::uint32_t count) {
  return matmul_host::output_tiles(tiles, {.index = index, .count = count, .x = 0, .y = 0});
}

// Writes this core's identity into the L1 page `scratch` and from there to
// page `slot` of `ids`.
void record_identity(const arc::core_identity &me, std::uint32_t slot,
                     const arc::accessor<std::uint32_t> &scratch,
                     const arc::accessor<std::uint32_t> &ids) {
  auto *words = reinterpret_cast<std::uint32_t *>(
      static_cast<std::uintptr_t>(scratch.descriptor.base_address));
  words[0] = me.index;
  words[1] = me.count;
  words[2] = me.x;
  words[3] = me.y;
  arc::noc_async_write_page(slot, ids, scratch);
  arc::noc_async_write_barrier();
}

// Finite bfloat16 values, which a copy through the compute engines keeps
// exactly.
std::vector<bf16> random_tiles(std::uint32_t tiles, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<bf16> data(std::size_t{tiles} * tile);
  for (auto &value : data) {
    value = static_cast<bf16>(0x3f00 + rng() % 0x200) | (rng() % 2 ? 0x8000 : 0);
  }
  return data;
}

// Checks that slot i of `ids` holds the identity of cores[i].
void check_identities(const std::vector<std::uint32_t> &ids, const arc::core_set &cores) {
  for (std::size_t i = 0; i < cores.size(); ++i) {
    const auto *slot = ids.data() + i * slot_words;
    const std::uint32_t expected[] = {static_cast<std::uint32_t>(i),
                                      static_cast<std::uint32_t>(cores.size()), cores[i].x,
                                      cores[i].y};
    if (!std::equal(std::begin(expected), std::end(expected), slot)) {
      FAIL(std::format("Slot {} holds ({}, {}, {}, {}), expected core ({}, {}) at index {} of {}",
                       i, slot[0], slot[1], slot[2], slot[3], cores[i].x, cores[i].y, i,
                       cores.size()));
    }
  }
}

void check_tiles(const std::vector<bf16> &expected, const std::vector<bf16> &actual) {
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (expected[i] != actual[i]) {
      FAIL(std::format("Tile {} element {}: expected {:#06x}, got {:#06x}", i / tile, i % tile,
                       expected[i], actual[i]));
    }
  }
}

// Copies `tiles` tiles through reader, compute, and writer kernels on every
// core in `cores`. The circular buffers and the identity scratch page live on
// all of them.
void copy_split(arc::queue &q, const arc::core_set &cores, std::uint32_t tiles,
                std::uint32_t seed) {
  const std::size_t elements = std::size_t{tiles} * tile;
  arc::buffer<bf16> src(q, {.element_count = elements, .page_element_count = tile});
  arc::buffer<bf16> dst(q, {.element_count = elements, .page_element_count = tile});
  recorder ids(q, cores);
  const auto input = random_tiles(tiles, seed);
  // NaN, which random_tiles never gives, so a tile no core writes fails.
  std::vector<bf16> output(elements, 0xffff);
  q.copy(std::span<const bf16>(input), src);
  q.copy(std::span<const bf16>(output), dst);

  const auto start = std::chrono::steady_clock::now();
  q.submit([&](arc::handler &h) {
    auto in_dram = h.get_access(src);
    auto out_dram = h.get_access(dst);
    auto id_dram = h.get_access(ids.slots);
    auto local = h.get_access(ids.scratch);
    arc::circular_buffer<bf16> in(h, {.page_element_count = tile, .page_count = 2, .cores = cores});
    arc::circular_buffer<bf16> out(h,
                                   {.page_element_count = tile, .page_count = 2, .cores = cores});
    h.create_kernel<split_reader>(
        arc::data_movement_config{.cores = cores,
                                  .processor = arc::data_movement_processor::riscv_1,
                                  .noc = arc::noc::noc_0},
        [=] {
          const auto me = arc::this_core();
          const auto [begin, end] = matmul_host::output_tiles(tiles, me);
          for (std::uint32_t i = begin; i < end; ++i) {
            arc::cb_reserve_back(in, 1);
            arc::noc_async_read_page(i, in_dram, in);
            arc::noc_async_read_barrier();
            arc::cb_push_back(in, 1);
          }
        });
    h.create_kernel<split_compute>(arc::compute_config{.cores = cores}, [=] {
      const auto me = arc::this_core();
      const auto [begin, end] = matmul_host::output_tiles(tiles, me);
      arc::compute_kernel_hw_startup(in, out);
      arc::copy_init(in);
      for (std::uint32_t i = begin; i < end; ++i) {
        arc::cb_wait_front(in, 1);
        arc::tile_regs_acquire();
        arc::copy_tile(in, 0, 0);
        arc::tile_regs_commit();
        arc::tile_regs_wait();
        arc::cb_reserve_back(out, 1);
        arc::pack_tile(0, out);
        arc::cb_push_back(out, 1);
        arc::cb_pop_front(in, 1);
        arc::tile_regs_release();
      }
    });
    h.create_kernel<split_writer>(
        arc::data_movement_config{.cores = cores,
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_1},
        [=] {
          const auto me = arc::this_core();
          record_identity(me, me.index, local, id_dram);
          const auto [begin, end] = matmul_host::output_tiles(tiles, me);
          for (std::uint32_t i = begin; i < end; ++i) {
            arc::cb_wait_front(out, 1);
            arc::noc_async_write_page(i, out_dram, out);
            arc::noc_async_write_barrier();
            arc::cb_pop_front(out, 1);
          }
        });
  });
  const auto slots = ids.read(q);
  q.copy(dst, std::span(output)).wait_and_throw();
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  std::println("{} tiles on {} cores in {:.2f} s", tiles, cores.size(), elapsed.count());
  check_identities(slots, cores);
  check_tiles(input, output);
}

TEST_CASE("copy_grid") {
  arc::queue q;
  const auto size = q.compute_grid_size();
  const auto cores = arc::core_set(arc::core_range{{0, 0}, {size.x - 1, size.y - 1}});
  std::println("Grid {}x{}", size.x, size.y);
  // Two tiles per core, plus some cores taking a third.
  const auto tiles = static_cast<std::uint32_t>(2 * cores.size() + cores.size() / 2 + 1);
  copy_split(q, cores, tiles, 1);
}

// Not a rectangle, and not in row-major order.
const arc::core_set scattered{{3, 2}, {0, 0}, {2, 1}, {0, 3}, {1, 0}};

TEST_CASE("copy_scattered") {
  arc::queue q;
  // Fewer tiles than cores leaves some cores idle, which must still finish.
  copy_split(q, scattered, 13, 2);
  copy_split(q, scattered, 3, 3);
}

// Two reader variants on disjoint core sets, and one writer on their union.
// The union lists set A, then set B, so reader B adds A's size to its index.
// Reader B flips each element's sign bit, which shows that each core ran the
// reader of its own set.
TEST_CASE("split_readers") {
  arc::queue q;
  const arc::core_set set_a{{1, 1}, {0, 0}, {2, 0}};
  const arc::core_set set_b{{0, 1}, {3, 0}};
  arc::core_set both = set_a;
  both.insert(both.end(), set_b.begin(), set_b.end());
  constexpr std::uint32_t tiles = 12;
  const std::size_t elements = std::size_t{tiles} * tile;
  arc::buffer<bf16> src(q, {.element_count = elements, .page_element_count = tile});
  arc::buffer<bf16> dst(q, {.element_count = elements, .page_element_count = tile});
  recorder ids(q, both);
  const auto input = random_tiles(tiles, 4);
  std::vector<bf16> output(elements, 0xffff);
  q.copy(std::span<const bf16>(input), src);
  q.copy(std::span<const bf16>(output), dst);
  const auto union_count = static_cast<std::uint32_t>(both.size());
  const auto b_offset = static_cast<std::uint32_t>(set_a.size());
  q.submit([&](arc::handler &h) {
    auto in_dram = h.get_access(src);
    auto out_dram = h.get_access(dst);
    auto id_dram = h.get_access(ids.slots);
    auto local = h.get_access(ids.scratch);
    arc::circular_buffer<bf16> cb(h, {.page_element_count = tile, .page_count = 2, .cores = both});
    h.create_kernel<plain_reader>(
        arc::data_movement_config{.cores = set_a,
                                  .processor = arc::data_movement_processor::riscv_1,
                                  .noc = arc::noc::noc_0},
        [=] {
          const auto [begin, end] = share(tiles, arc::this_core().index, union_count);
          for (std::uint32_t i = begin; i < end; ++i) {
            arc::cb_reserve_back(cb, 1);
            arc::noc_async_read_page(i, in_dram, cb);
            arc::noc_async_read_barrier();
            arc::cb_push_back(cb, 1);
          }
        });
    h.create_kernel<flipping_reader>(
        arc::data_movement_config{.cores = set_b,
                                  .processor = arc::data_movement_processor::riscv_1,
                                  .noc = arc::noc::noc_0},
        [=] {
          const auto [begin, end] = share(tiles, b_offset + arc::this_core().index, union_count);
          for (std::uint32_t i = begin; i < end; ++i) {
            arc::cb_reserve_back(cb, 1);
            arc::noc_async_read_page(i, in_dram, cb);
            arc::noc_async_read_barrier();
            auto *values = arc::get_write_ptr(cb);
            for (std::uint32_t e = 0; e < tile; ++e) {
              values[e] ^= 0x8000;
            }
            arc::cb_push_back(cb, 1);
          }
        });
    h.create_kernel<union_writer>(
        arc::data_movement_config{.cores = both,
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_1},
        [=] {
          const auto me = arc::this_core();
          record_identity(me, me.index, local, id_dram);
          const auto [begin, end] = matmul_host::output_tiles(tiles, me);
          for (std::uint32_t i = begin; i < end; ++i) {
            arc::cb_wait_front(cb, 1);
            arc::noc_async_write_page(i, out_dram, cb);
            arc::noc_async_write_barrier();
            arc::cb_pop_front(cb, 1);
          }
        });
  });
  const auto slots = ids.read(q);
  q.copy(dst, std::span(output)).wait_and_throw();
  auto expected = input;
  const auto b_begin = share(tiles, b_offset, union_count).begin;
  for (std::size_t i = std::size_t{b_begin} * tile; i < expected.size(); ++i) {
    expected[i] ^= 0x8000;
  }
  check_identities(slots, both);
  check_tiles(expected, output);
}

// Synchronous rejections leave the context usable, so launches follow them.
TEST_CASE("placement_rejected") {
  arc::queue q;
  const auto grid = q.compute_grid_size();
  const auto first = arc::core_set(arc::core_range{{0, 0}, {1, 0}});
  const arc::core_set second{{2, 0}, {1, 0}};
  // A core_set of a core_range is row-major.
  REQUIRE(arc::core_set(arc::core_range{{1, 2}, {2, 3}}) ==
          arc::core_set{{1, 2}, {2, 2}, {1, 3}, {2, 3}});
  const auto submit = [&](const arc::core_set &a, arc::data_movement_processor proc_a,
                          arc::noc noc_a, const arc::core_set &b,
                          arc::data_movement_processor proc_b, arc::noc noc_b) {
    return q.submit([&](arc::handler &h) {
      h.create_kernel<placement_a>(
          arc::data_movement_config{.cores = a, .processor = proc_a, .noc = noc_a}, [] {});
      h.create_kernel<placement_b>(
          arc::data_movement_config{.cores = b, .processor = proc_b, .noc = noc_b}, [] {});
    });
  };
  constexpr auto brisc = arc::data_movement_processor::riscv_0,
                 ncrisc = arc::data_movement_processor::riscv_1;
  constexpr auto noc0 = arc::noc::noc_0, noc1 = arc::noc::noc_1;
  CHECK_THROWS_MATCHES(
      submit(first, brisc, noc0, second, brisc, noc1), std::invalid_argument,
      arc_test::message_contains("Core (1, 0) runs at most one kernel per processor"));
  CHECK_THROWS_MATCHES(
      submit(first, brisc, noc0, second, ncrisc, noc0), std::invalid_argument,
      arc_test::message_contains("Kernels on core (1, 0) must use different NoCs"));
  CHECK_THROWS_MATCHES(submit(first, brisc, noc0, {{3, 0}, {0, 1}, {3, 0}}, ncrisc, noc1),
                       std::invalid_argument,
                       arc_test::message_contains("lists core (3, 0) twice"));
  CHECK_THROWS_MATCHES(submit(first, brisc, noc0, {}, ncrisc, noc1), std::invalid_argument,
                       arc_test::message_contains("at least one core"));
  CHECK_THROWS_MATCHES(arc::core_set(arc::core_range{{1, 0}, {0, 0}}), std::invalid_argument,
                       arc_test::message_contains("start <= end"));
  const auto outside =
      "Kernel targets unavailable logical core (" + std::to_string(grid.x) + ", 0)";
  CHECK_THROWS_MATCHES(submit(first, brisc, noc0, {{1, 1}, {grid.x, 0}}, ncrisc, noc1),
                       std::invalid_argument, arc_test::message_contains(outside));
  const auto compute_on_both = [&](arc::handler &h) {
    h.create_kernel<placement_compute_a>(arc::compute_config{.cores = first}, [] {});
    h.create_kernel<placement_compute_b>(arc::compute_config{.cores = second}, [] {});
  };
  CHECK_THROWS_MATCHES(
      q.submit(compute_on_both), std::invalid_argument,
      arc_test::message_contains("Core (1, 0) runs at most one kernel per processor"));
  // Disjoint sets may share a processor and a NoC.
  submit(first, brisc, noc0, {{2, 0}}, brisc, noc0).wait_and_throw();
  copy_split(q, scattered, 7, 5);
}

// L1 buffers and circular buffers on several cores get one address that is
// free on all of them. Launch places the circular buffer above the queue's L1
// buffers on both of its cores, and frees it when the submission completes.
TEST_CASE("common_address") {
  arc::queue q;
  const auto page = [&](arc::core_set cores) {
    return arc::buffer<std::uint32_t>(q, {.element_count = 1024,
                                          .page_element_count = 1024,
                                          .location = arc::address_space::l1,
                                          .cores = std::move(cores)});
  };
  arc::buffer<std::uint32_t> ids(q,
                                 {.element_count = slot_words, .page_element_count = slot_words});
  arc::buffer<std::uint32_t> scratch(q, {.element_count = slot_words,
                                         .page_element_count = slot_words,
                                         .location = arc::address_space::l1,
                                         .cores = {{0, 0}, {1, 0}}});
  auto a = std::optional(page({{0, 0}}));
  const auto b = page({{1, 0}});
  const auto a_address = a->device_descriptor().base_address;
  const auto b_address = b.device_descriptor().base_address;
  q.submit([&](arc::handler &h) {
     auto id_dram = h.get_access(ids);
     auto local = h.get_access(scratch);
     arc::circular_buffer<bf16> cb(
         h, {.page_element_count = tile, .page_count = 2, .cores = {{1, 0}, {0, 0}}});
     h.create_kernel<address_kernel>(
         arc::data_movement_config{.cores = {{0, 0}},
                                   .processor = arc::data_movement_processor::riscv_0,
                                   .noc = arc::noc::noc_0},
         [=] {
           auto *words = reinterpret_cast<std::uint32_t *>(
               static_cast<std::uintptr_t>(local.descriptor.base_address));
           words[0] = cb.descriptor.storage.base_address;
           arc::noc_async_write_page(0, id_dram, local);
           arc::noc_async_write_barrier();
         });
   }).wait_and_throw();
  std::vector<std::uint32_t> words(slot_words);
  q.copy(ids, std::span(words)).wait_and_throw();
  const auto cb_address = words[0];
  a.reset();
  // (0, 0) now has room at a's address, but (1, 0) does not, and the circular
  // buffer's range is free again.
  const auto c = page({{0, 0}, {1, 0}});
  const auto c_address = c.device_descriptor().base_address;
  CHECK(cb_address == a_address + 4096);
  CHECK(b_address == a_address);
  CHECK(c_address == cb_address);
}

TEST_CASE("buffer_rejected") {
  arc::queue q;
  arc::buffer<std::uint32_t> shared(q, {.element_count = 16,
                                        .page_element_count = 16,
                                        .location = arc::address_space::l1,
                                        .cores = {{0, 0}, {1, 0}}});
  std::vector<std::uint32_t> host(16);
  CHECK_THROWS_MATCHES(q.copy(std::span<const std::uint32_t>(host), shared), std::invalid_argument,
                       arc_test::message_contains("more than one core"));
  CHECK_THROWS_MATCHES(q.copy(shared, std::span(host)), std::invalid_argument,
                       arc_test::message_contains("more than one core"));
  CHECK_THROWS_MATCHES(arc::buffer<std::uint32_t>(q, {.element_count = 16,
                                                      .page_element_count = 16,
                                                      .location = arc::address_space::l1,
                                                      .cores = {{0, 0}, {1, 0}, {0, 0}}}),
                       std::invalid_argument,
                       arc_test::message_contains("lists core (0, 0) twice"));
}

// A kernel on two cores captures a circular buffer that exists on only one.
// Submit rejects it, and the queue stays usable.
TEST_CASE("missing_cb") {
  arc::queue q;
  const auto submit = [&](const arc::core_set &kernel_cores) {
    return q.submit([&](arc::handler &h) {
      arc::circular_buffer<bf16> cb(h,
                                    {.page_element_count = 32, .page_count = 2, .cores = {{0, 0}}});
      h.create_kernel<missing_cb_kernel>(
          arc::data_movement_config{.cores = kernel_cores,
                                    .processor = arc::data_movement_processor::riscv_0,
                                    .noc = arc::noc::noc_0},
          [=] {
            arc::cb_reserve_back(cb, 1);
            arc::cb_push_back(cb, 1);
          });
    });
  };
  REQUIRE_THROWS_MATCHES(
      submit({{0, 0}, {1, 0}}), std::invalid_argument,
      arc_test::message_contains("Kernel circular buffer is not on core (1, 0)"));
  submit({{0, 0}}).wait_and_throw();
}

// Circular buffers X on (0, 0) and Y on (1, 0) have the same config, so launch
// gives them the same address and stream. A kernel on both cores that captures
// X must not use Y on (1, 0). Each can lend its pages to another circular
// buffer, which lives on its cores.
TEST_CASE("aliased_cb") {
  arc::queue q;
  const arc::circular_buffer_config x_config{
      .page_element_count = 32, .page_count = 2, .cores = {{0, 0}}};
  const arc::circular_buffer_config y_config{
      .page_element_count = 32, .page_count = 2, .cores = {{1, 0}}};
  const auto capture_x_on_both = [&](arc::handler &h) {
    arc::circular_buffer<bf16> cb(h, x_config);
    arc::circular_buffer<bf16> y(h, y_config);
    h.create_kernel<aliased_cb_kernel>(
        arc::data_movement_config{.cores = {{0, 0}, {1, 0}},
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_0},
        [=] {
          arc::cb_reserve_back(cb, 1);
          arc::cb_push_back(cb, 1);
        });
  };
  REQUIRE_THROWS_MATCHES(
      q.submit(capture_x_on_both), std::invalid_argument,
      arc_test::message_contains("Kernel circular buffer is not on core (1, 0)"));
  q.submit([&](arc::handler &h) {
     arc::circular_buffer<bf16> x(h, x_config);
     arc::circular_buffer<bf16> y(h, y_config);
     arc::circular_buffer<bf16> x_partial(h, arc::share_pages, x);
     arc::circular_buffer<bf16> cb(h, arc::share_pages, y);
     h.create_kernel<aliased_share_kernel>(
         arc::data_movement_config{.cores = {{1, 0}},
                                   .processor = arc::data_movement_processor::riscv_0,
                                   .noc = arc::noc::noc_0},
         [=] {
           arc::cb_reserve_back(cb, 2);
           arc::cb_push_back(cb, 2);
         });
   }).wait_and_throw();
}

// The first launch leaves one page in each core's circular buffer. The second
// submission's buffer has the same config, so its launch gives it the same
// stream. It needs both pages free, so it finishes only if launch empties the
// buffer on every core.
TEST_CASE("counters_reset") {
  arc::queue q;
  const arc::core_set cores{{2, 2}, {0, 1}, {1, 0}};
  const arc::data_movement_config config{
      .cores = cores, .processor = arc::data_movement_processor::riscv_0, .noc = arc::noc::noc_0};
  const arc::circular_buffer_config cb_config{
      .page_element_count = 32, .page_count = 2, .cores = cores};
  q.submit([&](arc::handler &h) {
    arc::circular_buffer<bf16> cb(h, cb_config);
    h.create_kernel<leave_page>(config, [=] {
      arc::cb_reserve_back(cb, 1);
      arc::cb_push_back(cb, 1);
    });
  });
  q.submit([&](arc::handler &h) {
     arc::circular_buffer<bf16> cb(h, cb_config);
     h.create_kernel<fill_and_drain>(config, [=] {
       arc::cb_reserve_back(cb, 2);
       arc::cb_push_back(cb, 2);
       arc::cb_wait_front(cb, 2);
       arc::cb_pop_front(cb, 2);
     });
   }).wait_and_throw();
}

// tt-metal's multicast matmul runs one writer kernel on two core sets with
// different NoCs. Here one lambda goes to two create_kernel calls with the same
// kernel name: the left column of a rectangle on NoC1 and the rest on NoC0.
// Each core writes its identity to the slot for its place in the rectangle,
// and the index and count must come from the core's own set.
TEST_CASE("shared_kernel") {
  arc::queue q;
  constexpr std::uint32_t width = 4, height = 3;
  const auto left = arc::core_set(arc::core_range{{0, 0}, {0, height - 1}});
  const auto rest = arc::core_set(arc::core_range{{1, 0}, {width - 1, height - 1}});
  recorder ids(q, arc::core_set(arc::core_range{{0, 0}, {width - 1, height - 1}}));
  q.submit([&](arc::handler &h) {
    auto id_dram = h.get_access(ids.slots);
    auto local = h.get_access(ids.scratch);
    auto writer = [=] {
      const auto me = arc::this_core();
      record_identity(me, me.y * width + me.x, local, id_dram);
    };
    h.create_kernel<shared_writer>(
        arc::data_movement_config{.cores = left,
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_1},
        writer);
    h.create_kernel<shared_writer>(
        arc::data_movement_config{.cores = rest,
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_0},
        writer);
  });
  const auto slots = ids.read(q);
  for (const auto *set : {&left, &rest}) {
    for (std::size_t i = 0; i < set->size(); ++i) {
      const auto [x, y] = (*set)[i];
      const auto *slot = slots.data() + (y * width + x) * slot_words;
      INFO(std::format("Core ({}, {})", x, y));
      const auto index = slot[0], count = slot[1], recorded_x = slot[2], recorded_y = slot[3];
      REQUIRE(index == i);
      REQUIRE(count == set->size());
      REQUIRE(recorded_x == x);
      REQUIRE(recorded_y == y);
    }
  }
}

// Only the second core of three fails, by reserving more pages than its
// circular buffer holds. The error names that core.
TEST_CASE("failure_reports_core", "[simulator_traps]") {
  arc::queue q;
  const arc::core_set cores{{2, 1}, {1, 2}, {0, 0}};
  REQUIRE_THROWS_MATCHES(
      q.submit([&](arc::handler &h) {
         arc::circular_buffer<bf16> cb(h,
                                       {.page_element_count = 32, .page_count = 2, .cores = cores});
         h.create_kernel<failing_kernel>(
             arc::data_movement_config{.cores = cores,
                                       .processor = arc::data_movement_processor::riscv_1,
                                       .noc = arc::noc::noc_0},
             [=] {
               const std::uint32_t count = arc::this_core().index == 1 ? 3 : 1;
               arc::cb_reserve_back(cb, count);
               arc::cb_push_back(cb, count);
             });
       }).wait_and_throw(),
      std::runtime_error,
      arc_test::message_contains("Device kernel on ncrisc of core (1, 2) failed: circular buffer "
                                 "call for no pages or past the end of the buffer"));
}

// matmul_host::split_work_cores lists cores in the order tt-metal's
// matmul_multi_core hands out work. The expected values follow
// split_work_to_cores in tt_metal/common/work_split.cpp.
TEST_CASE("work_split") {
  const auto expect = [&](arc::core_coord grid, std::size_t units, std::size_t count,
                          const arc::core_set &prefix) {
    const auto cores = matmul_host::split_work_cores(grid, units);
    INFO(std::format("Grid {}x{} with {} units", grid.x, grid.y, units));
    CHECK(cores.size() == count);
    const auto compared = static_cast<std::ptrdiff_t>(std::min(prefix.size(), cores.size()));
    CHECK(arc::core_set(cores.begin(), cores.begin() + compared) == prefix);
  };
  // 400 % 120 = 40: group 1 is columns 0 to 3, one range, walked row by row.
  expect({12, 10}, 400, 120, {{0, 0}, {1, 0}, {2, 0}, {3, 0}, {0, 1}});
  // 400 % 130 = 10: group 1 is column 0 alone, then columns 1 to 12.
  expect({13, 10}, 400, 130,
         {{0, 0},
          {0, 1},
          {0, 2},
          {0, 3},
          {0, 4},
          {0, 5},
          {0, 6},
          {0, 7},
          {0, 8},
          {0, 9},
          {1, 0},
          {2, 0}});
  // 400 % 64 = 16: group 1 is columns 0 and 1; group 2 starts at column 2.
  expect({8, 8}, 400, 64, {{0, 0}, {1, 0}, {0, 1}});
  // 25 % 8 = 1: group 1 is core (0, 0); group 2 starts below it, with a
  // partial column, then column 1.
  expect({2, 4}, 25, 8, {{0, 0}, {0, 1}, {0, 2}, {0, 3}, {1, 0}, {1, 1}, {1, 2}, {1, 3}});
  // Fewer units than cores: one unit each on the first 13 cores in column
  // order, as one full column range and a partial column.
  expect({4, 10}, 13, 13,
         {{0, 0},
          {0, 1},
          {0, 2},
          {0, 3},
          {0, 4},
          {0, 5},
          {0, 6},
          {0, 7},
          {0, 8},
          {0, 9},
          {1, 0},
          {1, 1},
          {1, 2}});
  // Each split lists min(units, grid cores) distinct cores.
  for (const arc::core_coord grid : {arc::core_coord{12, 10}, {13, 10}, {14, 10}, {8, 8}}) {
    for (std::size_t units : {1u, 7u, 100u, 400u, 1000u}) {
      auto cores = matmul_host::split_work_cores(grid, units);
      const auto count = cores.size();
      std::sort(cores.begin(), cores.end(),
                [](auto a, auto b) { return std::pair{a.x, a.y} < std::pair{b.x, b.y}; });
      INFO(std::format("Grid {}x{} with {} units", grid.x, grid.y, units));
      CHECK(count == std::min<std::size_t>(units, grid.x * grid.y));
      CHECK(std::adjacent_find(cores.begin(), cores.end()) == cores.end());
    }
  }
}

// A small matmul split over a core set with this_core(), as
// test/matmul_multi_core does, on an uneven split and on more cores than
// output tiles. Entries in {-1, 0, 1} keep every sum exact in bfloat16, so the
// output must equal the golden result.
void matmul_split(arc::queue &q, const arc::core_set &cores, std::uint32_t seed) {
  constexpr std::uint32_t Mt = 2, Kt = 3, Nt = 3, M = Mt * 32, K = Kt * 32, N = Nt * 32;
  constexpr std::uint32_t out_tiles = Mt * Nt;
  arc::buffer<bf16> a_dram(q, {.element_count = M * K, .page_element_count = tile});
  arc::buffer<bf16> b_dram(q, {.element_count = K * N, .page_element_count = tile});
  arc::buffer<bf16> c_dram(q, {.element_count = M * N, .page_element_count = tile});
  const arc::circular_buffer_config cb_config{
      .page_element_count = tile, .page_count = 2, .cores = cores};
  std::mt19937 rng(seed);
  const auto ternary = [&] { return matmul_host::to_bfloat16(static_cast<float>(rng() % 3) - 1); };
  std::vector<bf16> a(M * K), b(K * N);
  std::generate(a.begin(), a.end(), ternary);
  std::generate(b.begin(), b.end(), ternary);
  const auto golden = matmul_host::golden_matmul(a, b, M, N, K);
  const auto a_tiled = matmul_host::tilize(a, M, K);
  const auto b_tiled = matmul_host::tilize(b, K, N);
  std::vector<bf16> c(M * N, 0xffff);
  q.copy(std::span(a_tiled), a_dram);
  q.copy(std::span(b_tiled), b_dram);
  q.copy(std::span<const bf16>(c), c_dram);
  q.submit([&](arc::handler &h) {
    auto src0 = h.get_access(a_dram);
    auto src1 = h.get_access(b_dram);
    auto dst = h.get_access(c_dram);
    arc::circular_buffer<bf16> in0(h, cb_config);
    arc::circular_buffer<bf16> in1(h, cb_config);
    arc::circular_buffer<bf16> out(h, cb_config);
    h.create_kernel<matmul_reader>(
        arc::data_movement_config{.cores = cores,
                                  .processor = arc::data_movement_processor::riscv_1,
                                  .noc = arc::noc::noc_1},
        [=] {
          const auto me = arc::this_core();
          const auto [begin, end] = matmul_host::output_tiles(out_tiles, me);
          for (std::uint32_t t = begin; t < end; ++t) {
            for (std::uint32_t k = 0; k < Kt; ++k) {
              arc::cb_reserve_back(in0, 1);
              arc::noc_async_read_page(t / Nt * Kt + k, src0, in0);
              arc::noc_async_read_barrier();
              arc::cb_push_back(in0, 1);
              arc::cb_reserve_back(in1, 1);
              arc::noc_async_read_page(k * Nt + t % Nt, src1, in1);
              arc::noc_async_read_barrier();
              arc::cb_push_back(in1, 1);
            }
          }
        });
    h.create_kernel<matmul_writer>(
        arc::data_movement_config{.cores = cores,
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_0},
        [=] {
          const auto me = arc::this_core();
          const auto [begin, end] = matmul_host::output_tiles(out_tiles, me);
          for (std::uint32_t t = begin; t < end; ++t) {
            arc::cb_wait_front(out, 1);
            arc::noc_async_write_page(t, dst, out);
            arc::noc_async_write_barrier();
            arc::cb_pop_front(out, 1);
          }
        });
    h.create_kernel<matmul_compute>(arc::compute_config{.cores = cores}, [=] {
      const auto me = arc::this_core();
      const auto [begin, end] = matmul_host::output_tiles(out_tiles, me);
      arc::compute_kernel_hw_startup<arc::src_order::reverse>(in0, in1, out);
      arc::matmul_init(in0, in1);
      for (std::uint32_t t = begin; t < end; ++t) {
        arc::tile_regs_acquire();
        for (std::uint32_t k = 0; k < Kt; ++k) {
          arc::cb_wait_front(in0, 1);
          arc::cb_wait_front(in1, 1);
          arc::matmul_tiles(in0, in1, 0, 0, 0);
          arc::cb_pop_front(in0, 1);
          arc::cb_pop_front(in1, 1);
        }
        arc::tile_regs_commit();
        arc::tile_regs_wait();
        arc::cb_reserve_back(out, 1);
        arc::pack_tile(0, out);
        arc::cb_push_back(out, 1);
        arc::tile_regs_release();
      }
    });
  });
  q.copy(c_dram, std::span(c)).wait_and_throw();
  c = matmul_host::untilize(c, M, N);
  for (std::size_t i = 0; i < c.size(); ++i) {
    if (c[i] != golden[i]) {
      FAIL(std::format("{} cores: C[{}][{}] is {}, expected {}", cores.size(), i / N, i % N,
                       matmul_host::to_float(c[i]), matmul_host::to_float(golden[i])));
    }
  }
}

// get_large_matmul_params against an independent transcription of
// bmm_op.hpp. The 640^3 reuse example blocks the same on every Blackhole grid
// ARC reports (12x10 on ttsim, 13x10 on the test card) as on tt-metal's
// 14x10. The other cases cover the mcast example's sizes, each branch (a
// prime factor of Mt, of Nt, or of both larger than the grid), and failure.
TEST_CASE("large_matmul_params") {
  const struct {
    std::uint32_t Mt, Nt, num_cores_y, num_cores_x, in0_block_w;
    matmul_host::matmul_blocking expected;
  } cases[] = {
      {20, 20, 8, 8, 2, {20, 4, 4, 2}},    {20, 20, 10, 11, 2, {20, 2, 4, 2}},
      {20, 20, 10, 12, 2, {20, 2, 4, 2}},  {20, 20, 10, 13, 2, {20, 2, 4, 2}},
      {20, 20, 10, 14, 2, {20, 2, 4, 2}},  {20, 20, 10, 9, 2, {20, 4, 4, 2}},
      {20, 20, 10, 4, 2, {20, 5, 5, 1}},   {20, 20, 10, 12, 4, {20, 2, 4, 2}},
      {64, 32, 8, 8, 2, {32, 4, 4, 2}},    {64, 32, 10, 14, 2, {32, 4, 4, 2}},
      {112, 96, 8, 8, 2, {16, 12, 4, 2}},  {112, 96, 10, 11, 2, {16, 12, 4, 2}},
      {112, 96, 10, 12, 2, {28, 8, 4, 2}}, {112, 96, 10, 13, 2, {28, 8, 4, 2}},
      {22, 8, 10, 12, 2, {11, 8, 1, 8}},   {46, 4, 10, 12, 2, {23, 4, 1, 4}},
      {8, 26, 10, 12, 2, {8, 13, 8, 1}},   {22, 26, 10, 12, 2, {11, 13, 1, 1}},
      {101, 101, 10, 12, 2, {0, 0, 0, 0}},
  };
  for (const auto &c : cases) {
    const auto actual = matmul_host::get_large_matmul_params(c.Mt, c.Nt, c.num_cores_y,
                                                             c.num_cores_x, c.in0_block_w);
    if (actual != c.expected) {
      FAIL_CHECK(std::format(
          "Mt {} Nt {} on {}x{}, in0_block_w {}: got ({}, {}, {}, {}), expected ({}, {}, "
          "{}, {})",
          c.Mt, c.Nt, c.num_cores_x, c.num_cores_y, c.in0_block_w, actual.per_core_M,
          actual.per_core_N, actual.out_subblock_h, actual.out_subblock_w, c.expected.per_core_M,
          c.expected.per_core_N, c.expected.out_subblock_h, c.expected.out_subblock_w));
    }
  }
}

// Six output tiles on five cores, then on the whole grid, where most cores
// have no tile, then on the six cores split_work_cores picks.
TEST_CASE("matmul_split") {
  arc::queue q;
  const auto size = q.compute_grid_size();
  matmul_split(q, scattered, 6);
  matmul_split(q, arc::core_set(arc::core_range{{0, 0}, {size.x - 1, size.y - 1}}), 7);
  matmul_split(q, matmul_host::split_work_cores(size, 6), 8);
}

} // namespace
