// Circular buffers whose pages are an L1 buffer's: weights loaded once by
// one submission and read by compute in later ones, several circular buffers
// at page offsets of one buffer, a compute kernel packing into a buffer that
// started filled, and the submissions that must be rejected.
#include "../common/arc_catch.hpp"
#include "../common/matmul_host.hpp"

#include <algorithm>
#include <arc/arc.hpp>
#include <cstdint>
#include <format>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using bf16 = arc::bfloat16;
constexpr std::size_t tile_elements = 32 * 32;

// Kernel names declared inside a function can mangle differently on the host
// and the device.
struct load_pages;
struct resident_reader;
struct resident_writer;
struct resident_compute;
struct offsets_writer;
struct offsets_compute;
struct budget_writer;
struct refill_reader;
struct refill_writer;
struct refill_compute;
struct drain_writer;
struct uncovered_kernel;

arc::buffer_config dram_tiles(std::size_t tiles) {
  return {.element_count = tiles * tile_elements, .page_element_count = tile_elements};
}

arc::buffer_config l1_tiles(std::size_t tiles, const arc::core_set &cores) {
  return {.element_count = tiles * tile_elements,
          .page_element_count = tile_elements,
          .location = arc::address_space::l1,
          .cores = cores};
}

arc::data_movement_config reader_on(const arc::core_set &cores) {
  return {
      .cores = cores, .processor = arc::data_movement_processor::riscv_0, .noc = arc::noc::noc_0};
}

arc::data_movement_config writer_on(const arc::core_set &cores) {
  return {
      .cores = cores, .processor = arc::data_movement_processor::riscv_1, .noc = arc::noc::noc_1};
}

// Random integers in [low, high] as bfloat16, so sums of a few hundred
// products are exact.
std::vector<bf16> random_integers(std::mt19937 &rng, std::size_t count, int low, int high) {
  std::uniform_int_distribution<int> distribution(low, high);
  std::vector<bf16> values(count);
  for (auto &value : values) {
    value = matmul_host::to_bfloat16(static_cast<float>(distribution(rng)));
  }
  return values;
}

// Copies DRAM page `per_core * index + page` into page `page` of `local` on
// each core of `cores`, for `per_core` pages, so each core holds its own
// share of `source`.
void load(arc::queue &q, arc::buffer<bf16> &source, arc::buffer<bf16> &local,
          const arc::core_set &cores, std::uint32_t per_core) {
  q.submit([&](arc::handler &h) {
     auto src = h.get_access(source);
     auto dst = h.get_access(local);
     h.create_kernel<load_pages>(reader_on(cores), [=] {
       const auto me = arc::this_core();
       for (std::uint32_t page = 0; page < per_core; ++page) {
         arc::noc_async_read_page(me.index * per_core + page, src, dst, page);
       }
       arc::noc_async_read_barrier();
     });
   }).wait_and_throw();
}

void require_tiles(const std::vector<bf16> &got, const std::vector<bf16> &expected,
                   std::string_view what) {
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (got[i] != expected[i]) {
      FAIL(std::format("{}: tile {}, element {}: expected {:#06x}, got {:#06x}", what,
                       i / tile_elements, i % tile_elements, expected[i], got[i]));
    }
  }
}

// Resident weights. Each of four cores keeps its K x Nc tiles of B in
// an L1 buffer, loaded by one submission. Two later submissions each multiply
// a new 32 x K row block A by the resident B through a backed circular
// buffer, and each core writes its Nc output tiles. The first starts the
// backed buffer filled; the second starts it empty, and the reader pushes the
// pages without moving data, as tt-metal's kernels do for a sharded input.
// Entries are in {-1, 0, 1} and K is 128, so the output is exact. With
// `sharded`, the host uploads all four shares into a sharded buffer instead,
// and each backed circular buffer covers its core's block.
void resident_matmul(bool sharded) {
  arc::queue q;
  constexpr std::uint32_t Kt = 4, Nc = 2, core_count = 4, Nt = Nc * core_count;
  constexpr std::uint32_t resident_tiles = Kt * Nc;
  constexpr std::size_t M = 32, K = Kt * 32, N = Nt * 32;
  const arc::core_set cores(arc::core_range{{0, 0}, {1, 1}});
  std::mt19937 rng(11);
  const auto b = random_integers(rng, K * N, -1, 1);

  // Page n * Kt + k of a core's share is tile (k, index * Nc + n) of B, so
  // each output tile's K tiles are adjacent.
  const auto b_tiled = matmul_host::tilize(b, K, N);
  std::vector<bf16> shares(b_tiled.size());
  for (std::uint32_t c = 0; c < core_count; ++c) {
    for (std::uint32_t n = 0; n < Nc; ++n) {
      for (std::uint32_t k = 0; k < Kt; ++k) {
        const auto from = (k * Nt + c * Nc + n) * tile_elements;
        const auto to = (c * resident_tiles + n * Kt + k) * tile_elements;
        std::copy_n(b_tiled.begin() + from, tile_elements, shares.begin() + to);
      }
    }
  }
  arc::buffer<bf16> b_dram(q, dram_tiles(shares.size() / tile_elements));
  auto weights_config = l1_tiles(resident_tiles, cores);
  if (sharded) {
    weights_config.element_count = shares.size();
    weights_config.layout = arc::layout::sharded;
  }
  arc::buffer<bf16> weights(q, weights_config);
  if (sharded) {
    q.copy(std::span<const bf16>(shares), weights);
  } else {
    q.copy(std::span<const bf16>(shares), b_dram);
    load(q, b_dram, weights, cores, resident_tiles);
  }

  arc::buffer<bf16> a_dram(q, dram_tiles(Kt));
  arc::buffer<bf16> out_dram(q, dram_tiles(Nt));
  for (const std::uint32_t filled : {1u, 0u}) {
    const auto a = random_integers(rng, M * K, -1, 1);
    const auto a_tiled = matmul_host::tilize(a, M, K);
    std::vector<bf16> output(M * N, 0xffff);
    q.copy(std::span(a_tiled), a_dram);
    q.copy(std::span<const bf16>(output), out_dram);
    q.submit([&](arc::handler &h) {
      auto a_in = h.get_access(a_dram);
      auto c_out = h.get_access(out_dram);
      arc::circular_buffer<bf16> in0(
          h, {.page_element_count = tile_elements, .page_count = Kt, .cores = cores});
      arc::circular_buffer<bf16> in1(h, arc::backed_by, weights,
                                     {.page_count = resident_tiles, .filled = filled != 0});
      arc::circular_buffer<bf16> out(
          h, {.page_element_count = tile_elements, .page_count = 2, .cores = cores});
      h.create_kernel<resident_reader>(reader_on(cores), [=] {
        if (filled == 0) {
          arc::cb_reserve_back(in1, resident_tiles);
          arc::cb_push_back(in1, resident_tiles);
        }
        arc::cb_reserve_back(in0, Kt);
        for (std::uint32_t k = 0; k < Kt; ++k) {
          arc::noc_async_read_page(k, a_in, in0, k);
        }
        arc::noc_async_read_barrier();
        arc::cb_push_back(in0, Kt);
      });
      h.create_kernel<resident_writer>(writer_on(cores), [=] {
        const auto me = arc::this_core();
        for (std::uint32_t n = 0; n < Nc; ++n) {
          arc::cb_wait_front(out, 1);
          arc::noc_async_write_page(me.index * Nc + n, c_out, out);
          arc::noc_async_write_barrier();
          arc::cb_pop_front(out, 1);
        }
      });
      h.create_kernel<resident_compute>(arc::compute_config{.cores = cores}, [=] {
        arc::compute_kernel_hw_startup<arc::src_order::reverse>(in0, in1, out);
        arc::matmul_init(in0, in1);
        arc::cb_wait_front(in0, Kt);
        arc::cb_wait_front(in1, resident_tiles);
        for (std::uint32_t n = 0; n < Nc; ++n) {
          arc::tile_regs_acquire();
          for (std::uint32_t k = 0; k < Kt; ++k) {
            arc::matmul_tiles(in0, in1, k, n * Kt + k, 0);
          }
          arc::tile_regs_commit();
          arc::tile_regs_wait();
          arc::cb_reserve_back(out, 1);
          arc::pack_tile(0, out);
          arc::cb_push_back(out, 1);
          arc::tile_regs_release();
        }
        arc::cb_pop_front(in0, Kt);
        arc::cb_pop_front(in1, resident_tiles);
      });
    });
    q.copy(out_dram, std::span(output)).wait_and_throw();
    // The output tiles are in order, so the row block is a 32 x N matrix.
    const auto expected = matmul_host::golden_matmul(a, b, M, N, K);
    require_tiles(matmul_host::untilize(output, M, N), expected,
                  filled ? "filled" : "pushed by the reader");
  }
}

TEST_CASE("resident_matmul") { resident_matmul(false); }
TEST_CASE("sharded_matmul") { resident_matmul(true); }

// Two backed circular buffers over one 7-page buffer on two cores: `low`
// over pages 1 and 2, which compute copies to `out`, and `high` over pages 3
// to 6, which the writer sends straight to DRAM. Page 0 belongs to neither.
// Each core loads its own pages, so a wrong core or offset shows.
TEST_CASE("offsets") {
  arc::queue q;
  constexpr std::uint32_t pages = 7, low_first = 1, low_count = 2, high_first = 3, high_count = 4,
                          per_core = low_count + high_count;
  const arc::core_set cores{{0, 0}, {3, 2}};
  std::mt19937 rng(12);
  const auto input = random_integers(rng, cores.size() * pages * tile_elements, -100, 100);
  arc::buffer<bf16> in_dram(q, dram_tiles(cores.size() * pages));
  arc::buffer<bf16> resident(q, l1_tiles(pages, cores));
  q.copy(std::span(input), in_dram);
  load(q, in_dram, resident, cores, pages);

  arc::buffer<bf16> out_dram(q, dram_tiles(cores.size() * per_core));
  std::vector<bf16> output(cores.size() * per_core * tile_elements, 0xffff);
  q.copy(std::span<const bf16>(output), out_dram);
  q.submit([&](arc::handler &h) {
    auto c_out = h.get_access(out_dram);
    arc::circular_buffer<bf16> low(
        h, arc::backed_by, resident,
        {.first_page = low_first, .page_count = low_count, .filled = true});
    arc::circular_buffer<bf16> high(
        h, arc::backed_by, resident,
        {.first_page = high_first, .page_count = high_count, .filled = true});
    arc::circular_buffer<bf16> out(
        h, {.page_element_count = tile_elements, .page_count = low_count, .cores = cores});
    h.create_kernel<offsets_writer>(writer_on(cores), [=] {
      const auto first = arc::this_core().index * per_core;
      arc::cb_wait_front(out, low_count);
      for (std::uint32_t i = 0; i < low_count; ++i) {
        arc::noc_async_write_page(first + i, c_out, out, i);
      }
      arc::cb_wait_front(high, high_count);
      for (std::uint32_t i = 0; i < high_count; ++i) {
        arc::noc_async_write_page(first + low_count + i, c_out, high, i);
      }
      arc::noc_async_write_barrier();
      arc::cb_pop_front(out, low_count);
      arc::cb_pop_front(high, high_count);
    });
    h.create_kernel<offsets_compute>(arc::compute_config{.cores = cores}, [=] {
      arc::compute_kernel_hw_startup(low, out);
      arc::copy_init(low);
      arc::cb_wait_front(low, low_count);
      arc::cb_reserve_back(out, low_count);
      arc::tile_regs_acquire();
      for (std::uint32_t i = 0; i < low_count; ++i) {
        arc::copy_tile(low, i, i);
      }
      arc::tile_regs_commit();
      arc::tile_regs_wait();
      for (std::uint32_t i = 0; i < low_count; ++i) {
        arc::pack_tile(i, out);
      }
      arc::tile_regs_release();
      arc::cb_push_back(out, low_count);
      arc::cb_pop_front(low, low_count);
    });
  });
  q.copy(out_dram, std::span(output)).wait_and_throw();
  std::vector<bf16> expected;
  for (std::size_t c = 0; c < cores.size(); ++c) {
    const auto from = input.begin() + (c * pages + low_first) * tile_elements;
    expected.insert(expected.end(), from, from + per_core * tile_elements);
  }
  require_tiles(output, expected, "offsets");
}

// A 1 MiB resident buffer, nearly all of a core's 1.25 MiB of user L1, with
// three backed circular buffers over it, together twice its size, beside a
// 128 KiB ordinary one. Backed buffers take no L1 of their own, so submit
// does not count them against the core's L1, and launch places only the
// ordinary one. The writer sends the buffer's last page through the whole
// buffer and through a one-page buffer at its end, and its first page
// through the first half.
TEST_CASE("l1_budget") {
  arc::queue q;
  constexpr std::uint32_t pages = 512, last = pages - 1;
  const arc::core_coord at{1, 0};
  std::mt19937 rng(13);
  const auto input = random_integers(rng, pages * tile_elements, -100, 100);
  arc::buffer<bf16> in_dram(q, dram_tiles(pages));
  arc::buffer<bf16> resident(q, l1_tiles(pages, {at}));
  q.copy(std::span(input), in_dram);
  load(q, in_dram, resident, {at}, pages);

  arc::buffer<bf16> out_dram(q, dram_tiles(3));
  std::vector<bf16> output(3 * tile_elements, 0xffff);
  q.copy(std::span<const bf16>(output), out_dram);
  q.submit([&](arc::handler &h) {
    auto c_out = h.get_access(out_dram);
    arc::circular_buffer<bf16> whole(h, arc::backed_by, resident,
                                     {.page_count = pages, .filled = true});
    arc::circular_buffer<bf16> tail(h, arc::backed_by, resident,
                                    {.first_page = last, .page_count = 1, .filled = true});
    arc::circular_buffer<bf16> head(h, arc::backed_by, resident,
                                    {.page_count = pages / 2, .filled = true});
    arc::circular_buffer<bf16> scratch(
        h, {.page_element_count = tile_elements, .page_count = 64, .cores = {at}});
    h.create_kernel<budget_writer>(writer_on({at}), [=] {
      arc::cb_wait_front(whole, pages);
      arc::noc_async_write_page(0, c_out, whole, last);
      arc::cb_wait_front(tail, 1);
      arc::noc_async_write_page(1, c_out, tail);
      arc::cb_wait_front(head, pages / 2);
      arc::noc_async_write_page(2, c_out, head);
      arc::noc_async_write_barrier();
      arc::cb_reserve_back(scratch, 64);
      arc::cb_push_back(scratch, 64);
    });
  });
  q.copy(out_dram, std::span(output)).wait_and_throw();
  std::vector<bf16> expected;
  const auto page = [&](std::uint32_t p) { return input.begin() + p * tile_elements; };
  expected.insert(expected.end(), page(last), page(last) + tile_elements);
  expected.insert(expected.end(), page(last), page(last) + tile_elements);
  expected.insert(expected.end(), page(0), page(0) + tile_elements);
  require_tiles(output, expected, "L1 budget");
}

// A compute kernel packs new tiles into a backed buffer that started filled,
// while the writer drains the old ones. Pack must wait for the writer's pops:
// its count of pages pushed starts at the page count the launch set, not at
// zero. Counting from zero, pack would see free pages at once and overwrite
// pages the writer has not sent, and its push would leave the pushed count
// where it was, so the writer's second wait would never end. A later
// submission reads the new tiles in place.
TEST_CASE("refill") {
  arc::queue q;
  constexpr std::uint32_t pages = 2;
  const arc::core_coord at{2, 1};
  std::mt19937 rng(14);
  const auto old_tiles = random_integers(rng, pages * tile_elements, -100, 100);
  const auto new_tiles = random_integers(rng, pages * tile_elements, -100, 100);
  arc::buffer<bf16> old_dram(q, dram_tiles(pages));
  arc::buffer<bf16> new_dram(q, dram_tiles(pages));
  arc::buffer<bf16> resident(q, l1_tiles(pages, {at}));
  q.copy(std::span(old_tiles), old_dram);
  q.copy(std::span(new_tiles), new_dram);
  load(q, old_dram, resident, {at}, pages);

  arc::buffer<bf16> out_dram(q, dram_tiles(2 * pages));
  std::vector<bf16> output(2 * pages * tile_elements, 0xffff);
  q.copy(std::span<const bf16>(output), out_dram);
  q.submit([&](arc::handler &h) {
    auto fresh = h.get_access(new_dram);
    auto c_out = h.get_access(out_dram);
    arc::circular_buffer<bf16> in(
        h, {.page_element_count = tile_elements, .page_count = pages, .cores = {at}});
    arc::circular_buffer<bf16> kept(h, arc::backed_by, resident,
                                    {.page_count = pages, .filled = true});
    h.create_kernel<refill_reader>(reader_on({at}), [=] {
      arc::cb_reserve_back(in, pages);
      for (std::uint32_t i = 0; i < pages; ++i) {
        arc::noc_async_read_page(i, fresh, in, i);
      }
      arc::noc_async_read_barrier();
      arc::cb_push_back(in, pages);
    });
    h.create_kernel<refill_writer>(writer_on({at}), [=] {
      for (std::uint32_t round = 0; round < 2; ++round) {
        arc::cb_wait_front(kept, pages);
        for (std::uint32_t i = 0; i < pages; ++i) {
          arc::noc_async_write_page(round * pages + i, c_out, kept, i);
        }
        arc::noc_async_write_barrier();
        arc::cb_pop_front(kept, pages);
      }
    });
    h.create_kernel<refill_compute>(arc::compute_config{.cores = {at}}, [=] {
      arc::compute_kernel_hw_startup(in, kept);
      arc::copy_init(in);
      arc::cb_wait_front(in, pages);
      arc::tile_regs_acquire();
      for (std::uint32_t i = 0; i < pages; ++i) {
        arc::copy_tile(in, i, i);
      }
      arc::tile_regs_commit();
      arc::tile_regs_wait();
      arc::cb_reserve_back(kept, pages);
      for (std::uint32_t i = 0; i < pages; ++i) {
        arc::pack_tile(i, kept);
      }
      arc::cb_push_back(kept, pages);
      arc::tile_regs_release();
      arc::cb_pop_front(in, pages);
    });
  });
  q.copy(out_dram, std::span(output)).wait_and_throw();
  std::vector<bf16> expected(old_tiles);
  expected.insert(expected.end(), new_tiles.begin(), new_tiles.end());
  require_tiles(output, expected, "drained, then refilled");

  std::vector<bf16> after(pages * tile_elements, 0xffff);
  q.copy(std::span<const bf16>(after), old_dram);
  q.submit([&](arc::handler &h) {
    auto c_out = h.get_access(old_dram);
    arc::circular_buffer<bf16> kept(h, arc::backed_by, resident,
                                    {.page_count = pages, .filled = true});
    h.create_kernel<drain_writer>(writer_on({at}), [=] {
      arc::cb_wait_front(kept, pages);
      for (std::uint32_t i = 0; i < pages; ++i) {
        arc::noc_async_write_page(i, c_out, kept, i);
      }
      arc::noc_async_write_barrier();
      arc::cb_pop_front(kept, pages);
    });
  });
  q.copy(old_dram, std::span(after)).wait_and_throw();
  require_tiles(after, new_tiles, "kept in place");
}

// Submit rejects a backed circular buffer that names pages the buffer does
// not have, on a core it is not on, or in DRAM, and a kernel on a core the
// circular buffer leaves out, though its buffer is there. A submission keeps
// the buffer allocated after the application drops it.
TEST_CASE("rejected") {
  arc::queue q;
  const arc::core_coord a{0, 0}, b{1, 0};
  arc::buffer<bf16> one_core(q, l1_tiles(4, {a}));
  arc::buffer<bf16> two_cores(q, l1_tiles(4, {a, b}));
  arc::buffer<bf16> dram(q, dram_tiles(4));
  const auto rejects = [&](const arc::backed_circular_buffer_config &config,
                           arc::buffer<bf16> &with, std::string_view message) {
    CHECK_THROWS_MATCHES(q.submit([&](arc::handler &h) {
      arc::circular_buffer<bf16>(h, arc::backed_by, with, config);
    }),
                         std::invalid_argument, arc_test::message_contains(message));
  };
  rejects({.page_count = 4, .cores = {a, b}}, one_core,
          "A backed circular buffer's buffer is not on core (1, 0)");
  rejects({.first_page = 2, .page_count = 3}, one_core,
          "pages 2 to 4 pass the end of its buffer, which has 4 pages");
  rejects({.first_page = 5, .page_count = 1}, one_core, "pass the end of its buffer");
  rejects({.page_count = 0}, one_core, "Circular buffers hold 1 to");
  rejects({.page_count = 1}, dram, "only by an L1 buffer");
  CHECK_THROWS_MATCHES(q.submit([&](arc::handler &h) {
    arc::circular_buffer<bf16> cb(h, arc::backed_by, two_cores,
                                  {.page_count = 4, .cores = {a}, .filled = true});
    h.create_kernel<uncovered_kernel>(writer_on({a, b}), [=] { arc::cb_wait_front(cb, 1); });
  }),
                       std::invalid_argument,
                       arc_test::message_contains("Kernel circular buffer is not on core (1, 0)"));

  // The handler holds the dropped buffer's range, so a buffer allocated after
  // it is dropped, in the same submission, gets another address.
  std::uint32_t dropped_address = 0, next_address = 0;
  q.submit([&](arc::handler &h) {
     {
       arc::buffer<bf16> dropped(q, l1_tiles(4, {b}));
       dropped_address = dropped.device_descriptor().base_address;
       arc::circular_buffer<bf16>(h, arc::backed_by, dropped, {.page_count = 4});
     }
     const arc::buffer<bf16> next(q, l1_tiles(4, {b}));
     next_address = next.device_descriptor().base_address;
   }).wait_and_throw();
  CHECK(dropped_address != next_address);
}

} // namespace
