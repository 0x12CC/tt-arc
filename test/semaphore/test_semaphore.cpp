// Kernels record what they saw in a 64-byte L1 page per core and write it to
// that core's slot of a DRAM buffer: slot i belongs to the core with
// this_core().index i.
#include "../common/arc_catch.hpp"
#include "../common/recorder.hpp"

#include <arc/arc.hpp>

#include <cstdint>
#include <format>
#include <initializer_list>
#include <optional>
#include <print>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using arc_test::record;
using arc_test::recorder;
using arc_test::slot_words;

constexpr std::uint32_t initial = 0x5e3a0001;

// Kernel names declared inside a function can mangle differently on the host
// and the device.
struct read_and_clobber;
struct fan_in;
struct fan_in_second;
struct ping_pong;
struct outside_grid;
struct rejected_kernel;
struct rejected_compute;
struct rejected_reuse;

// This core's copy of `s`. The read barrier ends with a fence, which drops
// stale lines from the L0 data cache.
std::uint32_t peek(const arc::semaphore &s) {
  arc::noc_async_read_barrier();
  return *reinterpret_cast<volatile std::uint32_t *>(
      static_cast<std::uintptr_t>(s.descriptor.address));
}

arc::core_set full_grid(arc::queue &q) {
  const auto size = q.compute_grid_size();
  std::println("Grid {}x{}", size.x, size.y);
  return arc::core_set(arc::core_range{{0, 0}, {size.x - 1, size.y - 1}});
}

// Every core of the grid reads its copy of the semaphore and records where it
// is, then overwrites it. Launch gives the second submission's semaphore the
// same L1 word, and both submissions must see the initial value everywhere.
TEST_CASE("initial_value") {
  arc::queue q;
  const auto cores = full_grid(q);
  recorder out(q, cores);
  std::uint32_t addresses[2] = {};
  for (int submission = 0; submission < 2; ++submission) {
    q.submit([&](arc::handler &h) {
      arc::semaphore s(h, {.initial_value = initial, .cores = cores});
      auto slots = h.get_access(out.slots);
      auto scratch = h.get_access(out.scratch);
      h.create_kernel<read_and_clobber>(
          arc::data_movement_config{.cores = cores,
                                    .processor = arc::data_movement_processor::riscv_0,
                                    .noc = arc::noc::noc_0},
          [=] {
            const auto me = arc::this_core();
            record({peek(s), s.descriptor.address}, me.index, scratch, slots);
            arc::noc_semaphore_set(s, 0xdead0000 | me.index);
          });
    });
    const auto words = out.read(q);
    for (std::size_t i = 0; i < cores.size(); ++i) {
      INFO(std::format("Submission {}, core ({}, {})", submission, cores[i].x, cores[i].y));
      const auto value = words[i * slot_words];
      const auto address = words[i * slot_words + 1];
      const auto address_on_first_core = words[1];
      REQUIRE(value == initial);
      REQUIRE(address == address_on_first_core);
    }
    addresses[submission] = words[1];
  }
  REQUIRE(addresses[0] == addresses[1]);
}

struct placement {
  arc::data_movement_processor processor;
  arc::noc noc;
};

// Adds the fan-in kernel `Name` to `h`. `kernels` is how many fan-in kernels
// the submission runs on each core.
template <typename Name>
void create_fan_in(arc::handler &h, const arc::core_set &cores, placement where,
                   const arc::semaphore &count, const arc::semaphore &mirror, recorder &out,
                   std::uint32_t width, std::uint32_t height, std::uint32_t kernels) {
  const auto total = static_cast<std::uint32_t>(cores.size());
  auto slots = h.get_access(out.slots);
  auto scratch = h.get_access(out.scratch);
  h.create_kernel<Name>(
      arc::data_movement_config{.cores = cores, .processor = where.processor, .noc = where.noc},
      [=] {
        const auto me = arc::this_core();
        arc::noc_semaphore_inc(count, 0, 0, 1);
        arc::noc_semaphore_inc(mirror, width - 1 - me.x, height - 1 - me.y, me.index + 1);
        // core_set lists the grid row by row, so the mirror's index is
        // total - 1 - me.index.
        arc::noc_semaphore_wait(mirror, kernels * (total - me.index));
        if (me.x == 0 && me.y == 0) {
          arc::noc_semaphore_wait(count, kernels * total);
        }
        record({peek(count), peek(mirror)}, me.index, scratch, slots);
      });
}

// Every core of the grid adds 1 to `count` on core (0, 0), and its index plus
// one to `mirror` on the core opposite it in the grid, once from each kernel
// in `kernels`. Core (0, 0) waits for every increment, and each core waits for
// its mirror's. A full grid spans the router and DRAM columns between NoC
// columns 7 and 10. `kernels` holds one or two placements on different RISCs,
// and each kernel records into its own recorder.
void run_fan_in(std::span<const placement> kernels) {
  arc::queue q;
  const auto cores = full_grid(q);
  const auto size = q.compute_grid_size();
  const auto width = size.x, height = size.y;
  const auto total = static_cast<std::uint32_t>(cores.size());
  const auto copies = static_cast<std::uint32_t>(kernels.size());
  std::vector<recorder> out;
  for (std::size_t k = 0; k < kernels.size(); ++k) {
    out.emplace_back(q, cores);
  }
  q.submit([&](arc::handler &h) {
    arc::semaphore count_sem(h, {.initial_value = 0, .cores = cores});
    arc::semaphore mirror_sem(h, {.initial_value = 0, .cores = cores});
    create_fan_in<fan_in>(h, cores, kernels[0], count_sem, mirror_sem, out[0], width, height,
                          copies);
    if (copies > 1) {
      create_fan_in<fan_in_second>(h, cores, kernels[1], count_sem, mirror_sem, out[1], width,
                                   height, copies);
    }
  });
  for (std::uint32_t k = 0; k < copies; ++k) {
    const auto words = out[k].read(q);
    for (std::uint32_t i = 0; i < total; ++i) {
      const auto expected_count = i == 0 ? copies * total : 0;
      const auto expected_mirror = copies * (total - i);
      INFO(std::format("Kernel {} on core ({}, {})", k, cores[i].x, cores[i].y));
      const auto count = words[i * slot_words];
      const auto mirror = words[i * slot_words + 1];
      REQUIRE(count == expected_count);
      REQUIRE(mirror == expected_mirror);
    }
  }
}

TEST_CASE("fan_in_noc0") {
  const placement kernels[] = {{arc::data_movement_processor::riscv_0, arc::noc::noc_0}};
  run_fan_in(kernels);
}
TEST_CASE("fan_in_noc1") {
  const placement kernels[] = {{arc::data_movement_processor::riscv_0, arc::noc::noc_1}};
  run_fan_in(kernels);
}
// Both data-movement RISCs of every core increment the same words at once,
// one on each NoC.
TEST_CASE("fan_in_both") {
  const placement kernels[] = {{arc::data_movement_processor::riscv_0, arc::noc::noc_0},
                               {arc::data_movement_processor::riscv_1, arc::noc::noc_1}};
  run_fan_in(kernels);
}

// Opposite corners of the grid hand a token back and forth. Exercises the
// clear-then-signal pattern 1000 times; the read-back that makes it safe
// follows MemoryOrdering.md rather than this test.
TEST_CASE("ping_pong") {
  constexpr std::uint32_t rounds = 1000;
  arc::queue q;
  const auto size = q.compute_grid_size();
  const auto last_x = size.x - 1;
  const auto last_y = size.y - 1;
  const arc::core_set cores{{0, 0}, {size.x - 1, size.y - 1}};
  recorder out(q, cores);
  q.submit([&](arc::handler &h) {
    arc::semaphore token(h, {.initial_value = 0, .cores = cores});
    auto slots = h.get_access(out.slots);
    auto scratch = h.get_access(out.scratch);
    h.create_kernel<ping_pong>(
        arc::data_movement_config{.cores = cores,
                                  .processor = arc::data_movement_processor::riscv_1,
                                  .noc = arc::noc::noc_1},
        [=] {
          const auto me = arc::this_core();
          const bool first = me.index == 0;
          std::uint32_t round = 0;
          for (; round < rounds; ++round) {
            if (first) {
              arc::noc_semaphore_set(token, 0);
              arc::noc_semaphore_inc(token, last_x, last_y, 1);
              arc::noc_semaphore_wait(token, 1);
            } else {
              arc::noc_semaphore_wait(token, 1);
              arc::noc_semaphore_set(token, 0);
              arc::noc_semaphore_inc(token, 0, 0, 1);
            }
          }
          record({round, peek(token)}, me.index, scratch, slots);
        });
  });
  const auto words = out.read(q);
  // The first core ends holding the last reply; the second cleared its copy.
  const std::uint32_t expected[][2] = {{rounds, 1}, {rounds, 0}};
  for (std::size_t i = 0; i < cores.size(); ++i) {
    INFO(std::format("Core ({}, {})", cores[i].x, cores[i].y));
    const auto rounds_run = words[i * slot_words];
    const auto token = words[i * slot_words + 1];
    REQUIRE(rounds_run == expected[i][0]);
    REQUIRE(token == expected[i][1]);
  }
}

// The device rejects an increment to a core outside the grid.
TEST_CASE("outside_grid", "[simulator_traps]") {
  arc::queue q;
  const auto width = q.compute_grid_size().x;
  REQUIRE_THROWS_MATCHES(
      q.submit([&](arc::handler &h) {
         arc::semaphore a(h, {});
         h.create_kernel<outside_grid>(
             arc::data_movement_config{.cores = {{0, 0}},
                                       .processor = arc::data_movement_processor::riscv_0,
                                       .noc = arc::noc::noc_0},
             [=] { arc::noc_semaphore_inc(a, width, 0, 1); });
       }).wait_and_throw(),
      std::runtime_error,
      arc_test::message_contains(
          "Device kernel on brisc of core (0, 0) failed: core outside the worker grid"));
}

// Submit rejects a semaphore missing from one of the kernel's cores, a forged
// descriptor, a semaphore kept from an earlier submission even beside a new one
// with the same config, and a compute kernel that captures a semaphore. The
// queue stays usable.
TEST_CASE("rejected") {
  arc::queue q;
  const arc::semaphore_config config{.initial_value = 1, .cores = {{0, 0}}};
  const auto submit = [&](const arc::core_set &cores, std::uint32_t forge) {
    return q.submit([&](arc::handler &h) {
      arc::semaphore a(h, config);
      a.descriptor.address += forge;
      h.create_kernel<rejected_kernel>(
          arc::data_movement_config{.cores = cores,
                                    .processor = arc::data_movement_processor::riscv_0,
                                    .noc = arc::noc::noc_0},
          [=] { arc::noc_semaphore_wait(a, 1); });
    });
  };
  CHECK_THROWS_MATCHES(submit({{0, 0}, {1, 0}}, 0), std::invalid_argument,
                       arc_test::message_contains("Kernel semaphore is not on core (1, 0)"));
  CHECK_THROWS_MATCHES(
      submit({{0, 0}}, 64), std::invalid_argument,
      arc_test::message_contains("Kernel semaphore was not created by this submission's handler"));
  std::optional<arc::semaphore> kept;
  q.submit([&](arc::handler &h) { kept.emplace(h, config); }).wait_and_throw();
  const auto reuse = [&, reused = *kept](arc::handler &h) {
    arc::semaphore fresh(h, config);
    h.create_kernel<rejected_reuse>(
        arc::data_movement_config{.cores = {{0, 0}},
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_0},
        [=] { arc::noc_semaphore_wait(reused, 1); });
  };
  CHECK_THROWS_MATCHES(
      q.submit(reuse), std::invalid_argument,
      arc_test::message_contains("Kernel semaphore was not created by this submission's handler"));
  const auto capture_in_compute = [&](arc::handler &h) {
    arc::semaphore a(h, config);
    h.create_kernel<rejected_compute>(arc::compute_config{.cores = {{0, 0}}}, [a] { (void)a; });
  };
  CHECK_THROWS_MATCHES(q.submit(capture_in_compute), std::invalid_argument,
                       arc_test::message_contains("A compute kernel cannot capture a semaphore"));
  submit({{0, 0}}, 0).wait_and_throw();
}

} // namespace
