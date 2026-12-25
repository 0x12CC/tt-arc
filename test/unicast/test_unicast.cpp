// Kernels check what they received themselves and write a record of errors to
// their core's slot of a DRAM buffer: slot i belongs to the core with
// this_core().index i.
#include "../common/arc_catch.hpp"
#include "../common/recorder.hpp"

#include <arc/arc.hpp>

#include <cstdint>
#include <format>
#include <initializer_list>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arc_test::record;
using arc_test::recorder;
using arc_test::slot_words;
using arc_test::unwritten;

// Kernel names declared inside a function can mangle differently on the host
// and the device.
struct exchange_kernel;
struct scatter_kernel;
struct ring_kernel;
struct wait_min_kernel;
struct rejected_kernel;

// What core `core` sends in word `w`.
std::uint32_t pattern(std::uint32_t core, std::uint32_t w) {
  return (core * 0x9e3779b1u) ^ (w * 0x85ebca77u) ^ 0xa5a5a5a5u;
}
std::uint32_t sentinel(std::uint32_t core, std::uint32_t w) { return 0x5a000000 | core << 16 | w; }

struct grid {
  std::uint32_t width, height;
  arc::core_set cores;
};

grid full_grid(arc::queue &q) {
  const auto size = q.compute_grid_size();
  std::println("Grid {}x{}", size.x, size.y);
  return {size.x, size.y, arc::core_set(arc::core_range{{0, 0}, {size.x - 1, size.y - 1}})};
}

// Checks that every core recorded `expected` in its slot's first words.
void check_records(const std::vector<std::uint32_t> &words, const arc::core_set &cores,
                   std::initializer_list<std::uint32_t> expected,
                   std::initializer_list<std::string_view> names) {
  for (std::size_t i = 0; i < cores.size(); ++i) {
    const auto *slot = words.data() + i * slot_words;
    std::size_t k = 0;
    for (const auto value : expected) {
      if (slot[k] != value) {
        FAIL(std::format("Core ({}, {}): {} is {:#x}, expected {:#x}", cores[i].x, cores[i].y,
                         names.begin()[k], slot[k], value));
      }
      ++k;
    }
  }
}

// Every core of the grid exchanges a 20 KiB block with the core opposite it,
// so (0, 0) pairs with the far corner. Each core writes its block into the
// second region of its partner's L1 buffer, and reads its partner's block
// into its own third region, so neither transfer has the same address at
// both ends. 20 KiB takes a 16 KiB and a 4 KiB packet.
void exchange(arc::noc selected) {
  constexpr std::uint32_t region_bytes = 20 * 1024, region_words = region_bytes / 4;
  arc::queue q;
  const auto [width, height, cores] = full_grid(q);
  const auto total = static_cast<std::uint32_t>(cores.size());
  recorder out(q, cores);
  arc::buffer<std::uint32_t> area(q, {.element_count = 3 * region_words,
                                      .page_element_count = region_words,
                                      .location = arc::address_space::l1,
                                      .cores = cores});
  q.submit([&](arc::handler &h) {
    arc::semaphore ready(h, {.cores = cores});
    arc::semaphore arrived(h, {.cores = cores});
    auto regions = h.get_access(area);
    auto slots = h.get_access(out.slots);
    auto scratch = h.get_access(out.scratch);
    h.create_kernel<exchange_kernel>(
        arc::data_movement_config{
            .cores = cores, .processor = arc::data_movement_processor::riscv_0, .noc = selected},
        [=] {
          const auto me = arc::this_core();
          const auto partner_x = width - 1 - me.x, partner_y = height - 1 - me.y;
          // core_set lists the grid row by row, so the partner's index is
          // total - 1 - me.index.
          const auto partner = total - 1 - me.index;
          const auto base = regions.descriptor.base_address;
          auto *words = reinterpret_cast<std::uint32_t *>(static_cast<std::uintptr_t>(base));
          for (std::uint32_t w = 0; w < region_words; ++w) {
            words[w] = pattern(me.index, w);
            words[region_words + w] = sentinel(me.index, w);
            words[2 * region_words + w] = sentinel(me.index, w);
          }
          // The set reads L1 back, so the stores above land before the
          // partner hears that this core is ready.
          arc::noc_semaphore_set(arrived, 0);
          arc::noc_semaphore_inc(ready, partner_x, partner_y, 1);
          arc::noc_semaphore_wait(ready, 1);
          arc::noc_async_write(words, partner_x, partner_y, base + region_bytes, region_bytes);
          // The increment does not wait for the write, so barrier first.
          arc::noc_async_write_barrier();
          arc::noc_semaphore_inc(arrived, partner_x, partner_y, 1);
          // The partner filled its first region before it signalled ready.
          arc::noc_async_read(partner_x, partner_y, base, words + 2 * region_words, region_bytes);
          arc::noc_async_read_barrier();
          arc::noc_semaphore_wait(arrived, 1);
          std::uint32_t written = 0, read = 0;
          for (std::uint32_t w = 0; w < region_words; ++w) {
            written += words[region_words + w] != pattern(partner, w) ? 1 : 0;
            read += words[2 * region_words + w] != pattern(partner, w) ? 1 : 0;
          }
          record({written, read}, me.index, scratch, slots);
        });
  });
  check_records(out.read(q), cores, {0, 0}, {"wrong words written", "wrong words read"});
}
TEST_CASE("exchange_noc0") { exchange(arc::noc::noc_0); }
TEST_CASE("exchange_noc1") { exchange(arc::noc::noc_1); }

// Core (0, 0) writes reserved pages 1 and 2 of four to the same pages of every
// other core, with different words for each, and announces each with
// noc_semaphore_set_remote. That waits for the write's acknowledgement, so
// the sender can then rewrite its pages for the next core. Each receiver
// checks that pages 1 and 2 hold its words and that pages 0 and 3 kept their
// sentinel.
void scatter(arc::noc selected) {
  constexpr std::uint32_t page_words = 256, pages = 4;
  arc::queue q;
  const auto [width, height, cores] = full_grid(q);
  (void)height;
  const auto total = static_cast<std::uint32_t>(cores.size());
  recorder out(q, cores);
  q.submit([&](arc::handler &h) {
    arc::circular_buffer<std::uint32_t> cb(
        h, {.page_element_count = page_words, .page_count = pages, .cores = cores});
    arc::semaphore ready(h, {.cores = cores});
    arc::semaphore done(h, {.cores = cores});
    auto slots = h.get_access(out.slots);
    auto scratch = h.get_access(out.scratch);
    h.create_kernel<scatter_kernel>(
        arc::data_movement_config{
            .cores = cores, .processor = arc::data_movement_processor::riscv_0, .noc = selected},
        [=] {
          const auto me = arc::this_core();
          arc::cb_reserve_back(cb, pages);
          auto *words = arc::get_write_ptr(cb);
          std::uint32_t errors = 0;
          if (me.index == 0) {
            arc::noc_semaphore_wait(ready, total - 1);
            arc::noc_semaphore_set(done, 1);
            for (std::uint32_t d = 1; d < total; ++d) {
              for (std::uint32_t w = 0; w < 2 * page_words; ++w) {
                words[page_words + w] = pattern(d, w);
              }
              arc::noc_async_write(cb, 2, d % width, d / width, 1);
              arc::noc_semaphore_set_remote(done, d % width, d / width);
            }
          } else {
            for (std::uint32_t w = 0; w < pages * page_words; ++w) {
              words[w] = sentinel(me.index, w);
            }
            // The set reads L1 back, so the sentinels land before the sender
            // hears from this core.
            arc::noc_semaphore_set(done, 0);
            arc::noc_semaphore_inc(ready, 0, 0, 1);
            arc::noc_semaphore_wait(done, 1);
            for (std::uint32_t w = 0; w < pages * page_words; ++w) {
              const bool sent = w >= page_words && w < 3 * page_words;
              const auto expected =
                  sent ? pattern(me.index, w - page_words) : sentinel(me.index, w);
              errors += words[w] != expected ? 1 : 0;
            }
          }
          arc::cb_push_back(cb, pages);
          record({errors}, me.index, scratch, slots);
        });
  });
  check_records(out.read(q), cores, {0}, {"wrong words"});
}
TEST_CASE("scatter_noc0") { scatter(arc::noc::noc_0); }
TEST_CASE("scatter_noc1") { scatter(arc::noc::noc_1); }

// A 1 KiB token in reserved page 1 of a circular buffer passes around every
// core of the grid in index order, `laps` times. Each core waits until its
// `turn` reaches the number of hops the token has made when it arrives,
// checks the token, adds 1 to every word, writes it to the next core, and
// sets the next core's `turn` to one more hop. `turn` only grows, so the
// wait is noc_semaphore_wait_min. A core's own copy of `turn` is free while
// the token is elsewhere, so the core can set it before sending it on.
void ring(arc::noc selected) {
  constexpr std::uint32_t page_words = 256, laps = 8;
  arc::queue q;
  const auto [width, height, cores] = full_grid(q);
  (void)height;
  const auto total = static_cast<std::uint32_t>(cores.size());
  recorder out(q, cores);
  q.submit([&](arc::handler &h) {
    arc::circular_buffer<std::uint32_t> cb(
        h, {.page_element_count = page_words, .page_count = 2, .cores = cores});
    arc::semaphore turn(h, {.cores = cores});
    auto slots = h.get_access(out.slots);
    auto scratch = h.get_access(out.scratch);
    h.create_kernel<ring_kernel>(
        arc::data_movement_config{
            .cores = cores, .processor = arc::data_movement_processor::riscv_0, .noc = selected},
        [=] {
          const auto me = arc::this_core();
          const auto next = (me.index + 1) % total;
          const auto next_x = next % width, next_y = next / width;
          arc::cb_reserve_back(cb, 2);
          auto *token = arc::get_write_ptr(cb) + page_words;
          std::uint32_t errors = 0, first_bad = unwritten;
          const auto check = [&](std::uint32_t hops) {
            for (std::uint32_t w = 0; w < page_words; ++w) {
              if (token[w] != pattern(0, w) + hops) {
                ++errors;
                first_bad = first_bad < hops ? first_bad : hops;
              }
            }
          };
          for (std::uint32_t lap = 0; lap < laps; ++lap) {
            const auto hops = lap * total + me.index;
            if (hops == 0) {
              for (std::uint32_t w = 0; w < page_words; ++w) {
                token[w] = pattern(0, w);
              }
            }
            arc::noc_semaphore_wait_min(turn, hops);
            check(hops);
            for (std::uint32_t w = 0; w < page_words; ++w) {
              ++token[w];
            }
            arc::noc_async_write(cb, 1, next_x, next_y, 1);
            arc::noc_semaphore_set(turn, hops + 1);
            arc::noc_semaphore_set_remote(turn, next_x, next_y);
          }
          if (me.index == 0) {
            arc::noc_semaphore_wait_min(turn, laps * total);
            check(laps * total);
          }
          arc::cb_push_back(cb, 2);
          record({errors, first_bad}, me.index, scratch, slots);
        });
  });
  check_records(out.read(q), cores, {0, unwritten}, {"wrong words", "first bad hop"});
}
TEST_CASE("ring_noc0") { ring(arc::noc::noc_0); }
TEST_CASE("ring_noc1") { ring(arc::noc::noc_1); }

// noc_semaphore_wait_min returns once the value is at least the one it waits
// for, compared as unsigned integers, as in tt-metal. Core (0, 0) sets the far
// corner's `count` to 1, 2, ... 100 and only then tells it to look, so the
// far corner's wait for 50 finds 100, which an equality wait would never
// return from. A start value of 0x80000000 already satisfies a wait for 1.
TEST_CASE("wait_min") {
  constexpr std::uint32_t sets = 100, high = 0x80000000;
  arc::queue q;
  const auto [width, height, all] = full_grid(q);
  (void)all;
  const auto far_x = width - 1, far_y = height - 1;
  const arc::core_set cores{{0, 0}, {far_x, far_y}};
  recorder out(q, cores);
  q.submit([&](arc::handler &h) {
    arc::semaphore count(h, {.cores = cores});
    arc::semaphore go(h, {.cores = cores});
    arc::semaphore large(h, {.initial_value = high, .cores = cores});
    auto slots = h.get_access(out.slots);
    auto scratch = h.get_access(out.scratch);
    h.create_kernel<wait_min_kernel>(
        arc::data_movement_config{.cores = cores,
                                  .processor = arc::data_movement_processor::riscv_1,
                                  .noc = arc::noc::noc_1},
        [=] {
          const auto me = arc::this_core();
          if (me.index == 0) {
            for (std::uint32_t value = 1; value <= sets; ++value) {
              arc::noc_semaphore_set(count, value);
              arc::noc_semaphore_set_remote(count, far_x, far_y);
            }
            // set_remote waits for the writes before its own, not for its
            // own, so barrier before the increment: the far corner then
            // holds 100 before it looks.
            arc::noc_async_write_barrier();
            arc::noc_semaphore_inc(go, far_x, far_y, 1);
            record({sets, high}, me.index, scratch, slots);
          } else {
            arc::noc_semaphore_wait(go, 1);
            arc::noc_semaphore_wait_min(count, sets / 2);
            arc::noc_semaphore_wait_min(large, 1);
            // The read barrier ends with a fence, which drops stale lines
            // from the L0 data cache.
            arc::noc_async_read_barrier();
            record({*reinterpret_cast<volatile std::uint32_t *>(
                        static_cast<std::uintptr_t>(count.descriptor.address)),
                    *reinterpret_cast<volatile std::uint32_t *>(
                        static_cast<std::uintptr_t>(large.descriptor.address))},
                   me.index, scratch, slots);
          }
        });
  });
  check_records(out.read(q), cores, {sets, high}, {"count", "large"});
}

// The device fails a unicast that it cannot carry out. `kind` 0 writes to a
// core past the grid's last row, 1 reads from one past its last column, 2
// writes 32 bytes, 3 writes between addresses 16 bytes apart modulo 64, and
// 4 writes circular-buffer pages past the end of the buffer.
void rejected(int kind) {
  arc::queue q;
  const auto width = q.compute_grid_size().x, height = q.compute_grid_size().y;
  const char *errors[] = {
      "core outside the worker grid",
      "core outside the worker grid",
      "NoC transfer of no bytes, of bytes not a multiple of 64",
      "NoC transfer of no bytes, of bytes not a multiple of 64",
      "circular buffer call for no pages or past the end of the buffer",
  };
  REQUIRE_THROWS_MATCHES(
      q.submit([&](arc::handler &h) {
         arc::circular_buffer<std::uint32_t> cb(
             h, {.page_element_count = 64, .page_count = 2, .cores = {{0, 0}, {1, 0}}});
         h.create_kernel<rejected_kernel>(
             arc::data_movement_config{.cores = {{0, 0}},
                                       .processor = arc::data_movement_processor::riscv_0,
                                       .noc = arc::noc::noc_0},
             [=] {
               arc::cb_reserve_back(cb, 2);
               auto *page = arc::get_write_ptr(cb);
               const auto address = cb.descriptor.storage.base_address;
               switch (kind) {
               case 0:
                 arc::noc_async_write(page, 0, height, address, 256);
                 break;
               case 1:
                 arc::noc_async_read(width, 0, address, page, 256);
                 break;
               case 2:
                 arc::noc_async_write(page, 1, 0, address, 32);
                 break;
               case 3:
                 arc::noc_async_write(page, 1, 0, address + 16, 256);
                 break;
               default:
                 arc::noc_async_write(cb, 1, 1, 0, 2);
                 break;
               }
             });
       }).wait_and_throw(),
      std::runtime_error,
      arc_test::message_contains(std::string("Device kernel on brisc of core (0, 0) failed: ") +
                                 errors[kind]));
}
TEST_CASE("reject_outside_write", "[simulator_traps]") { rejected(0); }
TEST_CASE("reject_outside_read", "[simulator_traps]") { rejected(1); }
TEST_CASE("reject_size", "[simulator_traps]") { rejected(2); }
TEST_CASE("reject_misaligned", "[simulator_traps]") { rejected(3); }
TEST_CASE("reject_past_end", "[simulator_traps]") { rejected(4); }

} // namespace
