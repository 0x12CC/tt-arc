// Most cases run one kernel on every core of the grid. Every core fills its
// reserved circular-buffer pages with a sentinel of its own, the sender then
// fills its pages with a pattern and multicasts them, and every core writes
// its pages to DRAM. Cores in the destination rectangle must hold the
// pattern, and every other core except the sender its sentinel.
#include "../common/arc_catch.hpp"

#include <arc/arc.hpp>

#include <cstdint>
#include <cstdlib>
#include <format>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t page_words = 256; // 1 KiB pages
constexpr std::uint32_t pattern_tag = 0xa5000000, sentinel_tag = 0x5a000000;

// Kernel names declared inside a function can mangle differently on the host
// and the device.
struct multicast_kernel;
struct exiting_sender;
struct drain_kernel;
struct clear_kernel;
struct rejected_kernel;
struct row_traffic;
struct column_traffic;
struct router_registers_kernel;

// What a test fills its DRAM output with before the launch. No pattern,
// sentinel or record matches it, so a word no kernel writes fails the check,
// whatever an earlier run left in DRAM.
constexpr std::uint32_t unwritten = 0xffffffff;

std::uint32_t pattern(std::uint32_t word) { return pattern_tag | word; }
std::uint32_t sentinel(std::uint32_t core, std::uint32_t word) {
  return sentinel_tag | core << 16 | (word & 0xffff);
}

struct grid {
  std::uint32_t width, height;
  arc::core_set cores;
};

grid full_grid(arc::queue &q) {
  const auto size = q.compute_grid_size();
  std::println("Grid {}x{}", size.x, size.y);
  return {size.x, size.y, arc::core_set(arc::core_range{{0, 0}, {size.x - 1, size.y - 1}})};
}

std::uint32_t rectangle_size(const arc::core_range &r) {
  return (r.end.x - r.start.x + 1) * (r.end.y - r.start.y + 1);
}

// Checks every core's pages in `words`, which holds `pages` pages per core in
// the order of `cores`. The sender holds the pattern, and so do pages from
// `first` on of the cores in `dests`. Every other page holds its core's
// sentinel.
void check_pages(const std::vector<std::uint32_t> &words, const arc::core_set &cores,
                 std::uint32_t pages, arc::core_coord sender, const arc::core_range &dests,
                 std::uint32_t first = 0) {
  const std::uint32_t per_core = pages * page_words;
  for (std::uint32_t i = 0; i < cores.size(); ++i) {
    const auto [x, y] = cores[i];
    const bool is_sender = x == sender.x && y == sender.y;
    const bool is_dest =
        arc::contains(dests, static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y));
    for (std::uint32_t w = 0; w < per_core; ++w) {
      const bool written = is_sender || (is_dest && w >= first * page_words);
      const auto expected = written ? pattern(w) : sentinel(i, w);
      const auto actual = words[i * per_core + w];
      // Asserting only on a mismatch keeps Catch2 from counting each of the
      // up to four million words.
      if (actual != expected) {
        INFO(std::format("Core ({}, {}) word {}", x, y, w));
        REQUIRE(actual == expected);
      }
    }
  }
}

// A multicast's sender and destination rectangle on a grid of a given size.
struct placement {
  arc::core_coord sender;
  arc::core_range dests;
};

// Multicasts reserved pages `first` to `pages` - 1 from the sender to the
// rectangle that `where` places on the grid, on `selected`, with every core
// of the grid running the kernel. Receivers signal the sender when their
// sentinel is in place, and the sender announces the data with
// noc_semaphore_set_multicast.
void multicast_case(placement (*where)(arc::core_coord grid), arc::noc selected, bool loopback,
                    std::uint32_t pages = 2, std::uint32_t first = 0) {
  arc::queue q;
  const auto [width, height, cores] = full_grid(q);
  const placement at = where({width, height});
  const auto sender = at.sender;
  const auto dests = at.dests;
  arc::buffer<std::uint32_t> out(
      q, {.element_count = cores.size() * pages * page_words, .page_element_count = page_words});
  std::vector<std::uint32_t> words(out.size(), unwritten);
  q.copy(std::span<const std::uint32_t>(words), out);
  const auto sx = sender.x, sy = sender.y;
  const auto receivers = rectangle_size(dests) - (arc::contains(dests, sx, sy) ? 1 : 0);
  q.submit([&](arc::handler &h) {
    arc::circular_buffer<std::uint32_t> cb(
        h, {.page_element_count = page_words, .page_count = pages, .cores = cores});
    arc::semaphore ready(h, {.cores = cores});
    arc::semaphore done(h, {.cores = cores});
    auto dram = h.get_access(out);
    h.create_kernel<multicast_kernel>(
        arc::data_movement_config{
            .cores = cores, .processor = arc::data_movement_processor::riscv_0, .noc = selected},
        [=] {
          const auto me = arc::this_core();
          const bool is_sender = me.x == sx && me.y == sy;
          arc::cb_reserve_back(cb, pages);
          auto *words = arc::get_write_ptr(cb);
          for (std::uint32_t w = 0; w < pages * page_words; ++w) {
            words[w] = sentinel(me.index, w);
          }
          if (is_sender) {
            arc::noc_semaphore_wait(ready, receivers);
            for (std::uint32_t w = 0; w < pages * page_words; ++w) {
              words[w] = pattern(w);
            }
            if (loopback) {
              arc::noc_async_write_multicast_loopback_src(cb, pages - first, dests, first);
            } else {
              arc::noc_async_write_multicast(cb, pages - first, dests, first);
            }
            arc::noc_semaphore_set(done, 1);
            arc::noc_semaphore_set_multicast(done, dests);
            arc::noc_async_write_barrier();
          } else if (arc::contains(dests, me.x, me.y)) {
            // The set reads L1 back, so the sentinel lands before the sender
            // hears from this core.
            arc::noc_semaphore_set(done, 0);
            arc::noc_semaphore_inc(ready, sx, sy, 1);
            arc::noc_semaphore_wait(done, 1);
          }
          arc::cb_push_back(cb, pages);
          arc::cb_wait_front(cb, pages);
          for (std::uint32_t i = 0; i < pages; ++i) {
            arc::noc_async_write_page(me.index * pages + i, dram, cb, i);
          }
          arc::noc_async_write_barrier();
          arc::cb_pop_front(cb, pages);
        });
  });
  q.copy(out, std::span(words)).wait_and_throw();
  check_pages(words, cores, pages, sender, dests, first);
}

// The example's two shapes: a row from the left column, and a column from the
// top row.
TEST_CASE("row_noc0") {
  multicast_case([](arc::core_coord grid) { return placement{{0, 1}, {1, 1, grid.x - 1, 1}}; },
                 arc::noc::noc_0, false);
}

TEST_CASE("column_noc1") {
  multicast_case([](arc::core_coord grid) { return placement{{1, 0}, {1, 1, 1, grid.y - 1}}; },
                 arc::noc::noc_1, false);
}

// A rectangle that spans the DRAM and router columns, on each NoC.
placement spanning(arc::core_coord grid) { return {{0, 0}, {1, 2, grid.x - 2, grid.y - 2}}; }
TEST_CASE("rectangle_noc0") { multicast_case(spanning, arc::noc::noc_0, false); }
TEST_CASE("rectangle_noc1") { multicast_case(spanning, arc::noc::noc_1, false); }

// The sender is inside the rectangle. The plain variant expects one fewer
// acknowledgement than the loopback variant. If ARC expects more than the
// hardware sends, boot's write barrier times out; if fewer, boot finds the
// extra acknowledgements after it and fails the kernel.
placement inside(arc::core_coord) { return {{2, 2}, {1, 1, 4, 3}}; }
TEST_CASE("inside_plain") { multicast_case(inside, arc::noc::noc_0, false); }
TEST_CASE("inside_loopback") { multicast_case(inside, arc::noc::noc_1, true); }

// The loopback variant with the sender outside the rectangle writes only the
// rectangle, and expects no acknowledgement from the sender.
TEST_CASE("loopback_outside") {
  multicast_case([](arc::core_coord grid) { return placement{{0, 1}, {1, 1, grid.x - 1, 1}}; },
                 arc::noc::noc_0, true);
}

// The last two of four reserved pages, which leaves the first two of every
// receiver's pages alone: from outside the rectangle on NoC0, and with
// loopback from inside it on NoC1.
TEST_CASE("page_index_noc0") {
  multicast_case([](arc::core_coord) { return placement{{0, 0}, {1, 1, 3, 2}}; }, arc::noc::noc_0,
                 false, 4, 2);
}
TEST_CASE("page_index_noc1") {
  multicast_case([](arc::core_coord) { return placement{{2, 1}, {1, 1, 3, 2}}; }, arc::noc::noc_1,
                 true, 4, 2);
}

// 128 KiB, eight 16 KiB packets, as one block of the example's in0 operand.
TEST_CASE("packets") {
  multicast_case([](arc::core_coord grid) { return placement{{0, 2}, {1, 2, grid.x - 1, 2}}; },
                 arc::noc::noc_1, false, 128);
}

// A whole row of the grid from a core outside it.
placement full_row(arc::core_coord grid) { return {{0, 1}, {0, 0, grid.x - 1, 0}}; }
TEST_CASE("full_row_noc0") { multicast_case(full_row, arc::noc::noc_0, false); }
TEST_CASE("full_row_noc1") { multicast_case(full_row, arc::noc::noc_1, false); }

// What a sender at logical (x, y) writes to word `w` in round `round`.
std::uint32_t traffic_word(std::uint32_t x, std::uint32_t y, std::uint32_t round, std::uint32_t w) {
  return (x * 0x9e3779b1u) ^ (y * 0x7f4a7c15u) ^ (round * 0x85ebca77u) ^ w;
}

// Both NoCs at once, as in the multicast matmul: each left-column core sends
// a row-sized block along its row on NoC0, while each other top-row core sends
// a block down its column on NoC1. Every round, the sender rewrites its 4 KiB
// block with words unique to it and the round, multicasts it, and multicasts a
// flag. Every receiver that sees the flag checks every word.
TEST_CASE("concurrent") {
  constexpr std::uint32_t rounds = 300, pages = 4;
  arc::queue q;
  const auto [width, height, cores] = full_grid(q);
  arc::buffer<std::uint32_t> scratch(q, {.element_count = 32,
                                         .page_element_count = 16,
                                         .location = arc::address_space::l1,
                                         .cores = cores});
  arc::buffer<std::uint32_t> out(q, {.element_count = cores.size() * 32, .page_element_count = 16});
  std::vector<std::uint32_t> words(out.size(), unwritten);
  q.copy(std::span<const std::uint32_t>(words), out);
  q.submit([&](arc::handler &h) {
    arc::circular_buffer<std::uint32_t> rows(
        h, {.page_element_count = page_words, .page_count = pages, .cores = cores});
    arc::circular_buffer<std::uint32_t> columns(
        h, {.page_element_count = page_words, .page_count = pages, .cores = cores});
    arc::semaphore row_ready(h, {.cores = cores});
    arc::semaphore row_flag(h, {.cores = cores});
    arc::semaphore column_ready(h, {.cores = cores});
    arc::semaphore column_flag(h, {.cores = cores});
    auto local = h.get_access(scratch);
    auto dram = h.get_access(out);
    // Runs one direction's traffic on this core and records its errors in
    // slot `slot` of this core's two DRAM pages. The sender of this core's
    // line is at (sender_x, sender_y), and `dests` is the line it sends to.
    const auto traffic = [=](const arc::circular_buffer<std::uint32_t> &cb,
                             const arc::semaphore &ready, const arc::semaphore &flag,
                             std::uint32_t sender_x, std::uint32_t sender_y,
                             const arc::core_range &dests, std::uint32_t slot) {
      const auto me = arc::this_core();
      const bool sends = me.x == sender_x && me.y == sender_y;
      const bool receives = arc::contains(dests, me.x, me.y);
      const auto receivers = (dests.end.x - dests.start.x + 1) * (dests.end.y - dests.start.y + 1);
      arc::cb_reserve_back(cb, pages);
      auto *words = arc::get_write_ptr(cb);
      std::uint32_t errors = 0, first_bad = rounds;
      for (std::uint32_t round = 0; round < rounds && (sends || receives); ++round) {
        if (sends) {
          arc::noc_semaphore_wait(ready, receivers);
          arc::noc_semaphore_set(ready, 0);
          for (std::uint32_t w = 0; w < pages * page_words; ++w) {
            words[w] = traffic_word(me.x, me.y, round, w);
          }
          arc::noc_async_write_multicast(cb, pages, dests);
          arc::noc_semaphore_set(flag, round + 1);
          arc::noc_semaphore_set_multicast(flag, dests);
        } else {
          arc::noc_semaphore_inc(ready, sender_x, sender_y, 1);
          arc::noc_semaphore_wait(flag, round + 1);
          for (std::uint32_t w = 0; w < pages * page_words; ++w) {
            if (words[w] != traffic_word(sender_x, sender_y, round, w)) {
              ++errors;
              first_bad = first_bad < round ? first_bad : round;
            }
          }
        }
      }
      auto *record = reinterpret_cast<std::uint32_t *>(
          static_cast<std::uintptr_t>(local.descriptor.base_address) + slot * 64);
      record[0] = errors;
      record[1] = first_bad;
      record[2] = receives ? 1 : 0;
      const arc::accessor<std::uint32_t> page{
          .descriptor = {.base_address = local.descriptor.base_address + slot * 64,
                         .page_bytes = 64,
                         .bank_count = 0,
                         .bank_table_address = 0}};
      arc::noc_async_write_page(me.index * 2 + slot, dram, page);
      arc::noc_async_write_barrier();
    };
    h.create_kernel<row_traffic>(
        arc::data_movement_config{.cores = cores,
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_0},
        [=] {
          const auto me = arc::this_core();
          traffic(rows, row_ready, row_flag, 0, me.y, {1, me.y, width - 1, me.y}, 0);
        });
    h.create_kernel<column_traffic>(
        arc::data_movement_config{.cores = cores,
                                  .processor = arc::data_movement_processor::riscv_1,
                                  .noc = arc::noc::noc_1},
        [=] {
          const auto me = arc::this_core();
          // The left column takes no part.
          const auto x = me.x == 0 ? width : me.x;
          traffic(columns, column_ready, column_flag, x, 0, {x, 1, x, height - 1}, 1);
        });
  });
  q.copy(out, std::span(words)).wait_and_throw();
  for (std::uint32_t i = 0; i < cores.size(); ++i) {
    for (std::uint32_t slot = 0; slot < 2; ++slot) {
      const auto *record = words.data() + (i * 2 + slot) * 16;
      const bool expect_receive = slot == 0 ? cores[i].x != 0 : cores[i].x != 0 && cores[i].y != 0;
      INFO(std::format("Core ({}, {}) {}, first wrong word in round {}", cores[i].x, cores[i].y,
                       slot == 0 ? "row" : "column", record[1]));
      const auto wrong_words = record[0];
      const auto received = record[2];
      REQUIRE(wrong_words == 0);
      REQUIRE(received == (expect_receive ? 1u : 0u));
    }
  }
}

// The sender multicasts and returns without a barrier, with no kernel on the
// receivers. Its launch completes only after boot's write barrier counts every
// acknowledgement, so the next submission finds the data on every receiver.
// A first submission puts sentinels in the receivers' pages, because L1 keeps
// the pattern from earlier runs. Each submission has its own circular buffer
// with the same config, so each launch gives it the same pages and stream.
TEST_CASE("sender_exits") {
  constexpr std::uint32_t pages = 16;
  arc::queue q;
  const auto [width, height, all] = full_grid(q);
  (void)height;
  const arc::core_range dests{{1, 1}, {width - 1, 1}};
  const auto receivers = arc::core_set(dests);
  auto cores = receivers;
  cores.insert(cores.begin(), {0, 1});
  arc::buffer<std::uint32_t> out(q, {.element_count = receivers.size() * pages * page_words,
                                     .page_element_count = page_words});
  std::vector<std::uint32_t> words(out.size(), unwritten);
  q.copy(std::span<const std::uint32_t>(words), out);
  const arc::circular_buffer_config cb_config{
      .page_element_count = page_words, .page_count = pages, .cores = cores};
  q.submit([&](arc::handler &h) {
    arc::circular_buffer<std::uint32_t> cb(h, cb_config);
    h.create_kernel<clear_kernel>(
        arc::data_movement_config{.cores = receivers,
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_0},
        [=] {
          const auto me = arc::this_core();
          arc::cb_reserve_back(cb, pages);
          auto *words = arc::get_write_ptr(cb);
          for (std::uint32_t w = 0; w < pages * page_words; ++w) {
            words[w] = sentinel(me.index, w);
          }
          arc::cb_push_back(cb, pages);
        });
  });
  q.submit([&](arc::handler &h) {
    arc::circular_buffer<std::uint32_t> cb(h, cb_config);
    h.create_kernel<exiting_sender>(
        arc::data_movement_config{.cores = {{0, 1}},
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_0},
        [=] {
          arc::cb_reserve_back(cb, pages);
          auto *words = arc::get_write_ptr(cb);
          for (std::uint32_t w = 0; w < pages * page_words; ++w) {
            words[w] = pattern(w);
          }
          arc::noc_async_write_multicast(cb, pages, dests);
        });
  });
  q.submit([&](arc::handler &h) {
    arc::circular_buffer<std::uint32_t> cb(h, cb_config);
    auto dram = h.get_access(out);
    h.create_kernel<drain_kernel>(
        arc::data_movement_config{.cores = receivers,
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_0},
        [=] {
          const auto me = arc::this_core();
          arc::cb_reserve_back(cb, pages);
          arc::cb_push_back(cb, pages);
          arc::cb_wait_front(cb, pages);
          for (std::uint32_t i = 0; i < pages; ++i) {
            arc::noc_async_write_page(me.index * pages + i, dram, cb, i);
          }
          arc::noc_async_write_barrier();
          arc::cb_pop_front(cb, pages);
        });
  });
  q.copy(out, std::span(words)).wait_and_throw();
  check_pages(words, receivers, pages, {0, 1}, dests);
}

// The device rejects a rectangle it cannot multicast to. `kind` 0 is only the
// sender itself, 1 runs past the grid, and 2 has first > last.
void rejected(int kind) {
  arc::queue q;
  const auto width = q.compute_grid_size().x;
  const arc::core_range cases[] = {{{0, 0}, {0, 0}}, {{1, 0}, {width, 0}}, {{2, 0}, {1, 0}}};
  const char *errors[] = {"multicast rectangle with no core but the sender",
                          "multicast rectangle outside the grid or with first after last",
                          "multicast rectangle outside the grid or with first after last"};
  const auto dests = cases[kind];
  REQUIRE_THROWS_MATCHES(
      q.submit([&](arc::handler &h) {
         arc::circular_buffer<std::uint32_t> cb(
             h, {.page_element_count = page_words, .page_count = 1, .cores = {{0, 0}}});
         arc::semaphore a(h, {});
         h.create_kernel<rejected_kernel>(
             arc::data_movement_config{.cores = {{0, 0}},
                                       .processor = arc::data_movement_processor::riscv_0,
                                       .noc = arc::noc::noc_0},
             [=] {
               if (kind == 0) {
                 arc::noc_semaphore_set_multicast(a, dests);
               } else {
                 arc::cb_reserve_back(cb, 1);
                 arc::noc_async_write_multicast(cb, 1, dests);
               }
             });
       }).wait_and_throw(),
      std::runtime_error,
      arc_test::message_contains(std::string("Device kernel on brisc of core (0, 0) failed: ") +
                                 errors[kind]));
}
TEST_CASE("reject_self_only", "[simulator_traps]") { rejected(0); }
TEST_CASE("reject_outside", "[simulator_traps]") { rejected(1); }
TEST_CASE("reject_reversed", "[simulator_traps]") { rejected(2); }

// NoC registers that read_noc_configuration in src/runtime/context_impl.cpp
// reads, at the offsets in src/device/blackhole_abi.hpp. NoC1's follow
// NoC0's at noc_stride.
constexpr std::uint32_t noc0_registers = 0xffb20000, noc_stride = 0x10000;
constexpr std::uint32_t noc_node_id = 0x44;              // NOC_NODE_ID
constexpr std::uint32_t noc_niu_config = 0x100;          // NOC_CFG(NIU_CFG_0)
constexpr std::uint32_t noc_broadcast_disable_x = 0x108; // NOC_CFG(ROUTER_CFG_1)
constexpr std::uint32_t noc_broadcast_disable_y = 0x110; // NOC_CFG(ROUTER_CFG_3)
constexpr std::uint32_t noc_translate_enable = 1u << 14; // NIU_CFG_0_NOC_ID_TRANSLATE_EN

std::uint32_t read_register(std::uint32_t noc, std::uint32_t offset) {
  return *reinterpret_cast<volatile std::uint32_t *>(
      static_cast<std::uintptr_t>(noc0_registers + noc * noc_stride + offset));
}

// Blackhole's NoC grid is 17 nodes by 12. NoC1 runs the opposite way, so
// NoC0's x is NoC1's 16 - x, and NoC0's y is NoC1's 11 - y.
constexpr std::uint32_t noc_width = 17, noc_height = 12;

// The mask whose bit side - 1 - b is bit b of `mask`. Bits at `side` and up
// have no mirror; the caller checks that there are none.
std::uint32_t mirror_mask(std::uint32_t mask, std::uint32_t side) {
  std::uint32_t mirrored = 0;
  for (std::uint32_t bit = 0; bit < side; ++bit) {
    if (mask >> bit & 1) {
      mirrored |= std::uint32_t{1} << (side - 1 - bit);
    }
  }
  return mirrored;
}

// Core (0, 0) reads its own NIU and router configuration for both NoCs, and
// the host checks the routers' broadcast-disable masks, which gate multicast.
// Hardware reports each NoC's masks in that NoC's own coordinates, so NoC1's
// are NoC0's mirrored.
// Workaround for ttsim v1.11.5: ttsim reports NoC0's masks, in NoC0
// coordinates, on both NoCs, so on a simulator this test expects that, and
// routers_exclude_gaps in src/runtime/context.cpp works around it. When a ttsim
// release reports NoC1's own masks, this test fails on ttsim: remove the
// workaround and its entry in docs/ttsim.md, and expect the hardware values
// on both.
TEST_CASE("router_masks") {
  constexpr std::uint32_t words = 16, fields = 4;
  arc::queue q;
  arc::buffer<std::uint32_t> out(q, {.element_count = words, .page_element_count = words});
  std::vector<std::uint32_t> record(words, unwritten);
  q.copy(std::span<const std::uint32_t>(record), out);
  q.submit([&](arc::handler &h) {
    arc::circular_buffer<std::uint32_t> cb(
        h, {.page_element_count = words, .page_count = 1, .cores = {{0, 0}}});
    auto dram = h.get_access(out);
    h.create_kernel<router_registers_kernel>(
        arc::data_movement_config{.cores = {{0, 0}},
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_0},
        [=] {
          arc::cb_reserve_back(cb, 1);
          auto *values = arc::get_write_ptr(cb);
          for (std::uint32_t noc = 0; noc < 2; ++noc) {
            values[noc * fields + 0] = read_register(noc, noc_broadcast_disable_x);
            values[noc * fields + 1] = read_register(noc, noc_broadcast_disable_y);
            values[noc * fields + 2] = read_register(noc, noc_niu_config);
            values[noc * fields + 3] = read_register(noc, noc_node_id);
          }
          arc::cb_push_back(cb, 1);
          arc::cb_wait_front(cb, 1);
          arc::noc_async_write_page(0, dram, cb, 0);
          arc::noc_async_write_barrier();
          arc::cb_pop_front(cb, 1);
        });
  });
  q.copy(out, std::span(record)).wait_and_throw();

  struct noc_values {
    std::uint32_t x_mask, y_mask, niu_config, node_x, node_y;
  };
  noc_values nocs[2];
  for (std::uint32_t noc = 0; noc < 2; ++noc) {
    const auto *values = record.data() + noc * fields;
    nocs[noc] = {values[0], values[1], values[2], values[3] & 0x3f, values[3] >> 6 & 0x3f};
    std::println("NoC{}: ROUTER_CFG_1 (x) {:#010x}, ROUTER_CFG_3 (y) {:#010x}, NIU_CFG_0 {:#010x} "
                 "(translation {}), NOC_NODE_ID {:#010x} ({}, {})",
                 noc, values[0], values[1], values[2],
                 values[2] & noc_translate_enable ? "on" : "off", values[3], nocs[noc].node_x,
                 nocs[noc].node_y);
  }
  const auto &noc0 = nocs[0], &noc1 = nocs[1];
  // Hardware and the simulator report the masks in different coordinates,
  // and this test can tell which only if NoC0's masks differ from their
  // mirror image.
  for (std::uint32_t noc = 0; noc < 2; ++noc) {
    INFO(std::format("NoC{}'s masks must fit Blackhole's 17x12 NoC grid", noc));
    CHECK(nocs[noc].x_mask >> noc_width == 0);
    CHECK(nocs[noc].y_mask >> noc_height == 0);
  }
  {
    INFO("If NoC0's masks are their own mirror image, this test cannot tell the platforms apart");
    CHECK((mirror_mask(noc0.x_mask, noc_width) != noc0.x_mask ||
           mirror_mask(noc0.y_mask, noc_height) != noc0.y_mask));
  }
  // noc_address in src/runtime/context.cpp relies on this mirror for
  // untranslated NoC1 coordinates.
  CHECK(noc1.node_x == noc_width - 1 - noc0.node_x);
  CHECK(noc1.node_y == noc_height - 1 - noc0.node_y);
  const char *simulator = std::getenv("ARC_SIMULATOR_PATH");
  if (simulator && *simulator) {
    INFO("Simulator: expecting NoC0's masks, in NoC0 coordinates, on NoC1. If NoC1's are NoC0's "
         "mirrored, this ttsim reports each NoC's own masks: remove the simulator case in "
         "routers_exclude_gaps and read_noc_configuration, and its entry in docs/ttsim.md");
    CHECK(noc1.x_mask == noc0.x_mask);
    CHECK(noc1.y_mask == noc0.y_mask);
  } else {
    INFO("Hardware: expecting NoC0's masks mirrored into NoC1 coordinates on NoC1");
    CHECK(noc1.x_mask == mirror_mask(noc0.x_mask, noc_width));
    CHECK(noc1.y_mask == mirror_mask(noc0.y_mask, noc_height));
  }
}

// A core_set of a core_range lists its cores row by row, and contains
// includes both corners.
TEST_CASE("rectangle_host") {
  const arc::core_range r{{1, 2}, {3, 4}};
  CHECK(arc::core_set(r) ==
        arc::core_set{{1, 2}, {2, 2}, {3, 2}, {1, 3}, {2, 3}, {3, 3}, {1, 4}, {2, 4}, {3, 4}});
  CHECK(arc::contains(r, 1, 2));
  CHECK(arc::contains(r, 3, 4));
  CHECK_FALSE(arc::contains(r, 0, 2));
  CHECK_FALSE(arc::contains(r, 4, 4));
  CHECK_FALSE(arc::contains(r, 1, 5));
  CHECK_THROWS_MATCHES(arc::core_set(arc::core_range{{2, 0}, {1, 0}}), std::invalid_argument,
                       arc_test::message_contains("start <= end"));
}

} // namespace
