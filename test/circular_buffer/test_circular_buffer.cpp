#include "../common/arc_catch.hpp"
#include "../common/recorder.hpp"

#include <algorithm>
#include <arc/arc.hpp>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using arc_test::record;
using arc_test::recorder;
using arc_test::slot_words;

using bf16 = arc::bfloat16;
constexpr arc::core_coord core{0, 0};
constexpr std::uint32_t tile = 32 * 32;

// Kernel names declared inside a function can mangle differently on the host
// and the device.
struct pipeline_reader;
struct pipeline_writer;
struct same_kernel;
struct two_cb_reader;
struct two_cb_writer;
struct placement_a;
struct placement_b;
struct forged_kernel;
struct reused_kernel;
struct shared_reader;
struct shared_writer;
struct release_kernel;
struct queued_reader;
struct queued_writer;

struct pipeline_options {
  std::uint32_t pages = 200;
  std::uint32_t page_elements = tile;
  std::uint32_t depth = 2;
  std::uint32_t batch = 1;
  bool swap = false; // BRISC reads and NCRISC writes
  bool cpu_fill = false;
};

std::vector<bf16> random_data(std::size_t count, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<bf16> data(count);
  for (auto &value : data) {
    value = static_cast<bf16>(rng());
  }
  return data;
}

// The complement of `data`, to fill an output before a launch. Every element
// differs from the one expected, so an element the kernels do not write fails
// the comparison, whatever an earlier run left in DRAM.
std::vector<bf16> complement(const std::vector<bf16> &data) {
  std::vector<bf16> result(data.size());
  std::ranges::transform(data, result.begin(),
                         [](bf16 value) { return static_cast<bf16>(~value); });
  return result;
}

bool pipeline(arc::queue &q, const pipeline_options &options, std::uint32_t seed) {
  const std::size_t elements = std::size_t{options.pages} * options.page_elements;
  arc::buffer<bf16> in(q, {.element_count = elements, .page_element_count = options.page_elements});
  arc::buffer<bf16> out(q,
                        {.element_count = elements, .page_element_count = options.page_elements});
  arc::buffer<bf16> staging(q, {.element_count = options.page_elements,
                                .page_element_count = options.page_elements,
                                .location = arc::address_space::l1,
                                .cores = {core}});
  const auto input = random_data(elements, seed);
  auto output = complement(input);
  q.copy(std::span<const bf16>(input), in);
  q.copy(std::span<const bf16>(output), out);

  // 32-bit captures: the plugin rejects a host closure with tail padding.
  const std::uint32_t total = options.pages;
  const std::uint32_t batch = options.batch;
  const std::uint32_t page_elements = options.page_elements;
  const std::uint32_t cpu_fill = options.cpu_fill;
  auto copied = q.submit([&](arc::handler &h) {
    auto src = h.get_access(in);
    auto dst = h.get_access(out);
    auto stage = h.get_access(staging);
    arc::circular_buffer<bf16> cb(h, {.page_element_count = options.page_elements,
                                      .page_count = options.depth,
                                      .cores = {core}});
    const auto reader = options.swap ? arc::data_movement_processor::riscv_0
                                     : arc::data_movement_processor::riscv_1;
    const auto writer = options.swap ? arc::data_movement_processor::riscv_1
                                     : arc::data_movement_processor::riscv_0;
    h.create_kernel<pipeline_reader>(
        arc::data_movement_config{.cores = {core}, .processor = reader, .noc = arc::noc::noc_0},
        [=] {
          for (std::uint32_t i = 0; i < total; i += batch) {
            arc::cb_reserve_back(cb, batch);
            for (std::uint32_t k = 0; k < batch; ++k) {
              if (cpu_fill) {
                arc::noc_async_read_page(i + k, src, stage);
                arc::noc_async_read_barrier();
                const auto *from = reinterpret_cast<const bf16 *>(
                    static_cast<std::uintptr_t>(stage.descriptor.base_address));
                auto *to = arc::get_write_ptr(cb) + k * page_elements;
                for (std::uint32_t e = 0; e < page_elements; ++e) {
                  to[e] = from[e];
                }
              } else {
                arc::noc_async_read_page(i + k, src, cb, k);
              }
            }
            arc::noc_async_read_barrier();
            arc::cb_push_back(cb, batch);
          }
        });
    h.create_kernel<pipeline_writer>(
        arc::data_movement_config{.cores = {core}, .processor = writer, .noc = arc::noc::noc_1},
        [=] {
          for (std::uint32_t i = 0; i < total; i += batch) {
            arc::cb_wait_front(cb, batch);
            for (std::uint32_t k = 0; k < batch; ++k) {
              arc::noc_async_write_page(i + k, dst, cb, k);
            }
            arc::noc_async_write_barrier();
            arc::cb_pop_front(cb, batch);
          }
        });
  });
  // A kernel that fails on the device fails only this event, so the copy
  // after it still runs.
  copied.wait_and_throw();
  q.copy(out, std::span(output)).wait_and_throw();
  return input == output;
}

TEST_CASE("pipeline") {
  arc::queue q;
  std::uint32_t seed = 1;
  for (std::uint32_t depth : {1u, 2u, 4u}) {
    for (bool swap : {false, true}) {
      const pipeline_options options{.depth = depth, .swap = swap};
      INFO(std::format("depth={} swap={}", depth, swap));
      CHECK(pipeline(q, options, seed++));
    }
  }
  for (bool swap : {false, true}) {
    for (bool cpu_fill : {false, true}) {
      const pipeline_options options{.depth = 4, .batch = 2, .swap = swap, .cpu_fill = cpu_fill};
      INFO(std::format("batch=2 swap={} cpu_fill={}", swap, cpu_fill));
      CHECK(pipeline(q, options, seed++));
    }
  }
}

// 140000 pages wrap the page counters, which compare modulo 2^16.
TEST_CASE("counter_wrap") {
  arc::queue q;
  REQUIRE(pipeline(q, {.pages = 140000, .page_elements = 32, .depth = 4, .batch = 2}, 1));
}

// `fillers` unused circular buffers take the lowest streams first. The kernels
// record the streams launch gave the two they use.
void copy_through(bool one_kernel, int fillers) {
  arc::queue q;
  constexpr std::uint32_t tiles = 100;
  arc::buffer<bf16> in(q, {.element_count = tiles * tile, .page_element_count = tile});
  arc::buffer<bf16> out(q, {.element_count = tiles * tile, .page_element_count = tile});
  const auto input = random_data(tiles * tile, 2);
  auto output = complement(input);
  q.copy(std::span<const bf16>(input), in);
  q.copy(std::span<const bf16>(output), out);
  recorder seen(q, {core});
  q.submit([&](arc::handler &h) {
    auto src = h.get_access(in);
    auto dst = h.get_access(out);
    auto slots = h.get_access(seen.slots);
    auto scratch = h.get_access(seen.scratch);
    for (int i = 0; i < fillers; ++i) {
      arc::circular_buffer<bf16>(h, {.page_element_count = 32, .page_count = 1, .cores = {core}});
    }
    arc::circular_buffer<bf16> a(h, {.page_element_count = tile, .page_count = 2, .cores = {core}});
    arc::circular_buffer<bf16> b(h, {.page_element_count = tile, .page_count = 2, .cores = {core}});
    if (one_kernel) {
      h.create_kernel<same_kernel>(
          arc::data_movement_config{.cores = {core},
                                    .processor = arc::data_movement_processor::riscv_0,
                                    .noc = arc::noc::noc_0},
          [=] {
            for (std::uint32_t i = 0; i < tiles; ++i) {
              arc::cb_reserve_back(a, 1);
              arc::noc_async_read_page(i, src, a);
              arc::noc_async_read_barrier();
              arc::cb_push_back(a, 1);
              arc::cb_wait_front(a, 1);
              arc::noc_async_write_page(i, dst, a);
              arc::noc_async_write_barrier();
              arc::cb_pop_front(a, 1);
            }
            record({a.descriptor.stream, b.descriptor.stream}, 0, scratch, slots);
          });
      return;
    }
    h.create_kernel<two_cb_reader>(
        arc::data_movement_config{.cores = {core},
                                  .processor = arc::data_movement_processor::riscv_1,
                                  .noc = arc::noc::noc_0},
        [=] {
          for (std::uint32_t i = 0; i < tiles; ++i) {
            const auto &cb = i % 2 ? b : a;
            arc::cb_reserve_back(cb, 1);
            arc::noc_async_read_page(i, src, cb);
            arc::noc_async_read_barrier();
            arc::cb_push_back(cb, 1);
          }
        });
    h.create_kernel<two_cb_writer>(
        arc::data_movement_config{.cores = {core},
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_1},
        [=] {
          for (std::uint32_t i = 0; i < tiles; ++i) {
            const auto &cb = i % 2 ? b : a;
            arc::cb_wait_front(cb, 1);
            arc::noc_async_write_page(i, dst, cb);
            arc::noc_async_write_barrier();
            arc::cb_pop_front(cb, 1);
          }
          record({a.descriptor.stream, b.descriptor.stream}, 0, scratch, slots);
        });
  });
  q.copy(out, std::span(output)).wait_and_throw();
  const auto words = seen.read(q);
  const auto stream_a = words[0], stream_b = words[1];
  REQUIRE(stream_a == static_cast<std::uint32_t>(fillers));
  REQUIRE(stream_b == static_cast<std::uint32_t>(fillers + 1));
  REQUIRE(std::ranges::equal(output, input));
}

TEST_CASE("same_kernel") { copy_through(true, 0); }

// Streams 62 and 63, the last two.
TEST_CASE("high_streams") { copy_through(false, 62); }

// Creates `count` one-page circular buffers on `at`.
void fill_streams(arc::handler &h, int count, arc::core_coord at = core) {
  for (int i = 0; i < count; ++i) {
    arc::circular_buffer<bf16>(h, {.page_element_count = 32, .page_count = 1, .cores = {at}});
  }
}

// A submission holds at most 64 circular buffers on a core. test_queued shows
// that queued submissions do not add up toward the limit.
TEST_CASE("limit") {
  arc::queue q;
  REQUIRE_THROWS_MATCHES(q.submit([&](arc::handler &h) { fill_streams(h, 65); }), std::length_error,
                         arc_test::message_contains("at most 64 circular buffers"));
}

// A circular buffer needs one stream free on all its cores. 32 buffers on A
// and B take streams 0 to 31, and 32 on B and C take 32 to 63, so one on A and
// C finds no stream, though A and C each hold only 33. Submit rejects it.
TEST_CASE("streams_exhausted") {
  arc::queue q;
  const arc::core_coord a{0, 0}, b{1, 0}, c{2, 0};
  const auto fill = [](arc::handler &h, const arc::core_set &cores, int count) {
    for (int i = 0; i < count; ++i) {
      arc::circular_buffer<bf16>(h, {.page_element_count = 32, .page_count = 1, .cores = cores});
    }
  };
  REQUIRE_THROWS_MATCHES(
      q.submit([&](arc::handler &h) {
        fill(h, {a, b}, 32);
        fill(h, {b, c}, 32);
        fill(h, {a, c}, 1);
      }),
      std::length_error,
      arc_test::message_contains("a circular buffer needs a stream free on all its cores"));
}

// Submit rejects circular buffers that could not fit in a core's user L1 even
// with no queue buffers there: 64 pages of 32 KiB need 2 MiB. The queue stays
// usable.
TEST_CASE("too_large") {
  arc::queue q;
  REQUIRE_THROWS_MATCHES(q.submit([&](arc::handler &h) {
    arc::circular_buffer<bf16>(
        h, {.page_element_count = 16 * 1024, .page_count = 64, .cores = {core}});
  }),
                         std::length_error,
                         arc_test::message_contains("need 2097152 bytes of L1 on core (0, 0)"));
  REQUIRE(pipeline(q, {.pages = 50}, 6));
}

TEST_CASE("placement_rejected") {
  arc::queue q;
  const struct {
    arc::core_coord second_core;
    arc::data_movement_processor processor;
    arc::noc noc;
    std::string_view message;
  } cases[] = {
      {core, arc::data_movement_processor::riscv_1, arc::noc::noc_0, "different NoCs"},
      {core, arc::data_movement_processor::riscv_0, arc::noc::noc_1,
       "at most one kernel per processor"},
  };
  for (const auto &c : cases) {
    const auto place = [&](arc::handler &h) {
      arc::circular_buffer<bf16> cb(h,
                                    {.page_element_count = 32, .page_count = 2, .cores = {core}});
      h.create_kernel<placement_a>(
          arc::data_movement_config{.cores = {core},
                                    .processor = arc::data_movement_processor::riscv_0,
                                    .noc = arc::noc::noc_0},
          [=] { arc::cb_reserve_back(cb, 1); });
      h.create_kernel<placement_b>(arc::data_movement_config{.cores = {c.second_core},
                                                             .processor = c.processor,
                                                             .noc = c.noc},
                                   [=] { arc::cb_wait_front(cb, 1); });
    };
    CHECK_THROWS_MATCHES(q.submit(place), std::invalid_argument,
                         arc_test::message_contains(c.message));
  }
  REQUIRE(pipeline(q, {.pages = 50}, 3));
}

enum class forgery { page_count, storage, stream };

void forged(forgery field) {
  arc::queue q;
  arc::buffer<bf16> plain(q, {.element_count = 64,
                              .page_element_count = 32,
                              .location = arc::address_space::l1,
                              .cores = {core}});
  const auto forge = [&](arc::handler &h) {
    arc::circular_buffer<bf16> cb(h, {.page_element_count = 32, .page_count = 2, .cores = {core}});
    switch (field) {
    case forgery::page_count:
      cb.descriptor.page_count += 1;
      break;
    case forgery::storage:
      cb.descriptor.storage = h.get_access(plain).descriptor;
      break;
    case forgery::stream:
      // Not the placeholder stream submit gave it.
      cb.descriptor.stream += 1;
      break;
    }
    h.create_kernel<forged_kernel>(
        arc::data_movement_config{.cores = {core},
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_0},
        [=] { arc::cb_reserve_back(cb, 1); });
  };
  REQUIRE_THROWS_MATCHES(
      q.submit(forge).wait_and_throw(), std::invalid_argument,
      arc_test::message_contains("was not created by this submission's handler"));
}

TEST_CASE("forged_page_count") { forged(forgery::page_count); }
TEST_CASE("forged_storage") { forged(forgery::storage); }
TEST_CASE("forged_stream") { forged(forgery::stream); }

// A circular buffer belongs to the submission whose handler made it. A copy
// kept for a later submission carries an identity that no buffer there has,
// even one with the same config, so no kernel there can capture it and no
// buffer there can share its pages.
TEST_CASE("reuse_rejected") {
  arc::queue q;
  const arc::circular_buffer_config config{
      .page_element_count = 32, .page_count = 2, .cores = {core}};
  std::optional<arc::circular_buffer<bf16>> kept;
  q.submit([&](arc::handler &h) { kept.emplace(h, config); }).wait_and_throw();
  const auto reused = *kept;
  const auto capture = [&](arc::handler &h) {
    arc::circular_buffer<bf16> fresh(h, config);
    h.create_kernel<reused_kernel>(
        arc::data_movement_config{.cores = {core},
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_0},
        [=] { arc::cb_reserve_back(reused, 1); });
  };
  REQUIRE_THROWS_MATCHES(
      q.submit(capture), std::invalid_argument,
      arc_test::message_contains("was not created by this submission's handler"));
  const auto share = [&](arc::handler &h) {
    arc::circular_buffer<bf16> fresh(h, config);
    arc::circular_buffer<bf16>(h, arc::share_pages, reused);
  };
  REQUIRE_THROWS_MATCHES(q.submit(share), std::invalid_argument,
                         arc_test::message_contains("same submission"));
}

// A 3-page reservation in a 4-page buffer wraps on its second use. The failed
// kernel ends the context, so later work fails with the same error.
TEST_CASE("wrap_rejected", "[simulator_traps]") {
  arc::queue q;
  constexpr auto message =
      "failed: circular buffer call for no pages or past the end of the buffer";
  REQUIRE_THROWS_MATCHES(pipeline(q, {.pages = 6, .depth = 4, .batch = 3}, 4), std::runtime_error,
                         arc_test::message_contains(message));
  REQUIRE_THROWS_MATCHES(pipeline(q, {.pages = 50}, 5), std::runtime_error,
                         arc_test::message_contains(message));
}

// A circular buffer and one that shares its pages, on three cores, as
// tt-metal's matmul examples share an output and a partial-result buffer.
// Each round, the reader fills four pages through `partial`. The writer pops
// them, then reserves and pushes the same four pages through `out`, and
// writes them to DRAM from there. The reader captures only `partial`, which
// the handler holds after `out`, so submit must tell the two apart. The
// writer records where launch put both.
TEST_CASE("shared_pages") {
  arc::queue q;
  const arc::core_set cores{{1, 0}, {0, 2}, {3, 1}};
  constexpr std::uint32_t page_elements = 32, pages_per_round = 4, rounds = 2;
  constexpr std::uint32_t pages_per_core = pages_per_round * rounds;
  const std::size_t elements = cores.size() * pages_per_core * page_elements;
  arc::buffer<bf16> in(q, {.element_count = elements, .page_element_count = page_elements});
  arc::buffer<bf16> out_dram(q, {.element_count = elements, .page_element_count = page_elements});
  const auto input = random_data(elements, 5);
  auto output = complement(input);
  q.copy(std::span<const bf16>(input), in);
  q.copy(std::span<const bf16>(output), out_dram);
  recorder seen(q, cores);
  q.submit([&](arc::handler &h) {
    auto src = h.get_access(in);
    auto dst = h.get_access(out_dram);
    auto slots = h.get_access(seen.slots);
    auto scratch = h.get_access(seen.scratch);
    arc::circular_buffer<bf16> whole(
        h, {.page_element_count = page_elements, .page_count = pages_per_core, .cores = cores});
    arc::circular_buffer<bf16> part(h, arc::share_pages, whole);
    h.create_kernel<shared_reader>(
        arc::data_movement_config{.cores = cores,
                                  .processor = arc::data_movement_processor::riscv_1,
                                  .noc = arc::noc::noc_1},
        [=] {
          const auto first = arc::this_core().index * pages_per_core;
          for (std::uint32_t round = 0; round < rounds; ++round) {
            arc::cb_reserve_back(part, pages_per_round);
            for (std::uint32_t i = 0; i < pages_per_round; ++i) {
              arc::noc_async_read_page(first + round * pages_per_round + i, src, part, i);
            }
            arc::noc_async_read_barrier();
            arc::cb_push_back(part, pages_per_round);
          }
        });
    h.create_kernel<shared_writer>(
        arc::data_movement_config{.cores = cores,
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_0},
        [=] {
          const auto first = arc::this_core().index * pages_per_core;
          for (std::uint32_t round = 0; round < rounds; ++round) {
            arc::cb_wait_front(part, pages_per_round);
            arc::cb_pop_front(part, pages_per_round);
            arc::cb_reserve_back(whole, pages_per_round);
            arc::cb_push_back(whole, pages_per_round);
            arc::cb_wait_front(whole, pages_per_round);
            for (std::uint32_t i = 0; i < pages_per_round; ++i) {
              arc::noc_async_write_page(first + round * pages_per_round + i, dst, whole, i);
            }
            arc::noc_async_write_barrier();
            arc::cb_pop_front(whole, pages_per_round);
          }
          record({whole.descriptor.storage.base_address, part.descriptor.storage.base_address,
                  whole.descriptor.stream, part.descriptor.stream},
                 arc::this_core().index, scratch, slots);
        });
  });
  q.copy(out_dram, std::span(output)).wait_and_throw();
  const auto words = seen.read(q);
  for (std::size_t i = 0; i < cores.size(); ++i) {
    INFO(std::format("Core ({}, {})", cores[i].x, cores[i].y));
    const auto *slot = words.data() + i * slot_words;
    const auto whole_address = slot[0], part_address = slot[1];
    const auto whole_stream = slot[2], part_stream = slot[3];
    REQUIRE(whole_address == part_address);
    REQUIRE(whole_stream != part_stream);
  }
  REQUIRE(std::ranges::equal(output, input));
}

// A circular buffer that shares another's pages takes its own stream but no
// L1. Launch places the submission's circular buffers above the queue's L1
// buffers on the core, and frees their L1 when the submission completes.
TEST_CASE("shared_release") {
  arc::queue q;
  const arc::core_coord at{2, 1};
  constexpr std::uint32_t buffer_bytes = 4 * 32 * sizeof(bf16);
  recorder seen(q, {at});
  const auto scratch_end = seen.scratch.device_descriptor().base_address + slot_words * 4;
  q.submit([&](arc::handler &h) {
     auto slots = h.get_access(seen.slots);
     auto scratch = h.get_access(seen.scratch);
     arc::circular_buffer<bf16> owner(h,
                                      {.page_element_count = 32, .page_count = 4, .cores = {at}});
     arc::circular_buffer<bf16> sharer(h, arc::share_pages, owner);
     arc::circular_buffer<bf16> next(h, {.page_element_count = 32, .page_count = 4, .cores = {at}});
     h.create_kernel<release_kernel>(
         arc::data_movement_config{.cores = {at},
                                   .processor = arc::data_movement_processor::riscv_0,
                                   .noc = arc::noc::noc_0},
         [=] {
           record({owner.descriptor.storage.base_address, sharer.descriptor.storage.base_address,
                   next.descriptor.storage.base_address, owner.descriptor.stream,
                   sharer.descriptor.stream, next.descriptor.stream},
                  0, scratch, slots);
         });
   }).wait_and_throw();
  const auto words = seen.read(q);
  const arc::buffer<bf16> after(q, {.element_count = 4 * 32,
                                    .page_element_count = 32,
                                    .location = arc::address_space::l1,
                                    .cores = {at}});
  const auto after_address = after.device_descriptor().base_address;
  const auto owner_address = words[0], sharer_address = words[1], next_address = words[2];
  const auto owner_stream = words[3], sharer_stream = words[4], next_stream = words[5];
  CHECK(owner_address == scratch_end);
  CHECK(sharer_address == scratch_end);
  CHECK(next_address == scratch_end + buffer_bytes);
  CHECK(owner_stream == 0);
  CHECK(sharer_stream == 1);
  CHECK(next_stream == 2);
  CHECK(after_address == scratch_end);
}

// Each submission's circular buffers fill most of a core's L1, and the
// submissions go in without waiting. Holding all of their L1 at once would
// not fit, so this passes only if each launch places its buffers and frees
// them when it ends. Each also has 40 small circular buffers, more than 64
// across two submissions.
TEST_CASE("queued") {
  arc::queue q;
  // 64 pages of 16 KiB, the largest page a NoC read takes: 1 MiB.
  constexpr std::uint32_t submissions = 4, page_elements = 8 * 1024, pages = 64;
  constexpr std::size_t elements = std::size_t{pages} * page_elements;
  std::vector<std::vector<bf16>> inputs, outputs;
  std::vector<arc::buffer<bf16>> ins, outs;
  for (std::uint32_t i = 0; i < submissions; ++i) {
    inputs.push_back(random_data(elements, 10 + i));
    outputs.push_back(complement(inputs.back()));
    ins.emplace_back(
        q, arc::buffer_config{.element_count = elements, .page_element_count = page_elements});
    outs.emplace_back(
        q, arc::buffer_config{.element_count = elements, .page_element_count = page_elements});
    q.copy(std::span<const bf16>(inputs.back()), ins.back());
    q.copy(std::span<const bf16>(outputs.back()), outs.back());
  }
  for (std::uint32_t i = 0; i < submissions; ++i) {
    q.submit([&](arc::handler &h) {
      auto src = h.get_access(ins[i]);
      auto dst = h.get_access(outs[i]);
      fill_streams(h, 40);
      arc::circular_buffer<bf16> cb(
          h, {.page_element_count = page_elements, .page_count = pages, .cores = {core}});
      h.create_kernel<queued_reader>(
          arc::data_movement_config{.cores = {core},
                                    .processor = arc::data_movement_processor::riscv_1,
                                    .noc = arc::noc::noc_0},
          [=] {
            arc::cb_reserve_back(cb, pages);
            for (std::uint32_t page = 0; page < pages; ++page) {
              arc::noc_async_read_page(page, src, cb, page);
            }
            arc::noc_async_read_barrier();
            arc::cb_push_back(cb, pages);
          });
      h.create_kernel<queued_writer>(
          arc::data_movement_config{.cores = {core},
                                    .processor = arc::data_movement_processor::riscv_0,
                                    .noc = arc::noc::noc_1},
          [=] {
            arc::cb_wait_front(cb, pages);
            for (std::uint32_t page = 0; page < pages; ++page) {
              arc::noc_async_write_page(page, dst, cb, page);
            }
            arc::noc_async_write_barrier();
            arc::cb_pop_front(cb, pages);
          });
    });
  }
  for (std::uint32_t i = 0; i < submissions; ++i) {
    q.copy(outs[i], std::span(outputs[i])).wait_and_throw();
    INFO(std::format("Submission {}", i));
    CHECK(std::ranges::equal(outputs[i], inputs[i]));
  }
}

} // namespace
