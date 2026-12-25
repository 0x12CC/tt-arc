// Sharded L1 buffers: host copies to and from every core of the grid,
// checked against what kernels see on each core, a buffer whose last core
// holds fewer pages and whose last page is partial, and a kernel page index
// past the end of L1.
#include "../common/arc_catch.hpp"

#include <arc/arc.hpp>
#include <chrono>
#include <cstdint>
#include <format>
#include <print>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

// 2048-byte pages, a bfloat16 tile's size.
constexpr std::uint32_t page_words = 512;

struct shard_writer;
struct shard_reader;
struct bad_index_reader;

arc::data_movement_config on(const arc::core_set &cores) {
  return {
      .cores = cores, .processor = arc::data_movement_processor::riscv_0, .noc = arc::noc::noc_0};
}

// Distinct words, so a page that lands on the wrong core or offset differs
// from the one expected. The multiplier is odd, so no two indices collide.
std::vector<std::uint32_t> distinct_words(std::size_t count, std::uint32_t seed) {
  std::vector<std::uint32_t> words(count);
  for (std::size_t i = 0; i < count; ++i) {
    words[i] = static_cast<std::uint32_t>(i) * 0x9e3779b1u + seed;
  }
  return words;
}

void require_words(std::span<const std::uint32_t> got, std::span<const std::uint32_t> expected,
                   std::string_view what) {
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (got[i] != expected[i]) {
      FAIL(std::format("{}: page {}, word {}: expected {:#010x}, got {:#010x}", what,
                       i / page_words, i % page_words, expected[i], got[i]));
    }
  }
}

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// Uploads `words` into a sharded buffer on `cores` and checks it three ways:
// the host reads it back; each core's kernel writes its block, page by local
// index, to DRAM page index * block + i; and each core's kernel reads other
// words from DRAM into its block, which the host then reads. The kernels
// see a page where the host put it only if both use the same mapping.
void round_trip(const arc::core_set &cores, std::size_t element_count, bool report_time) {
  arc::queue q;
  const auto pages = (element_count + page_words - 1) / page_words;
  const auto block = static_cast<std::uint32_t>((pages + cores.size() - 1) / cores.size());
  const auto total = static_cast<std::uint32_t>(pages);
  arc::buffer<std::uint32_t> sharded(q, {.element_count = element_count,
                                         .page_element_count = page_words,
                                         .location = arc::address_space::l1,
                                         .layout = arc::layout::sharded,
                                         .cores = cores});
  // Whole pages, so the device's zeroed padding of a partial last page shows.
  arc::buffer<std::uint32_t> dram(
      q, {.element_count = pages * page_words, .page_element_count = page_words});

  const auto input = distinct_words(element_count, 1);
  std::vector<std::uint32_t> output(element_count);
  auto start = std::chrono::steady_clock::now();
  q.copy(std::span(input), sharded).wait_and_throw();
  const auto upload = seconds_since(start);
  start = std::chrono::steady_clock::now();
  q.copy(sharded, std::span(output)).wait_and_throw();
  const auto download = seconds_since(start);
  if (report_time) {
    const auto mib = static_cast<double>(element_count * sizeof(std::uint32_t)) / (1 << 20);
    std::println("{:.1f} MiB on {} cores: upload {:.3f} s ({:.0f} MiB/s), download {:.3f} s "
                 "({:.0f} MiB/s)",
                 mib, cores.size(), upload, mib / upload, download, mib / download);
  }
  require_words(output, input, "host round trip");

  std::vector<std::uint32_t> written(pages * page_words, 0xdeadbeef);
  q.copy(std::span<const std::uint32_t>(written), dram);
  q.submit([&](arc::handler &h) {
    auto local = h.get_access(sharded);
    auto out = h.get_access(dram);
    h.create_kernel<shard_writer>(on(cores), [=] {
      const auto first = arc::this_core().index * block;
      for (std::uint32_t i = 0; i < block && first + i < total; ++i) {
        arc::noc_async_write_page(first + i, out, local, i);
      }
      arc::noc_async_write_barrier();
    });
  });
  q.copy(dram, std::span(written)).wait_and_throw();
  auto expected = input;
  expected.resize(written.size(), 0);
  require_words(written, expected, "written by each core");

  const auto other = distinct_words(pages * page_words, 2);
  q.copy(std::span(other), dram);
  q.submit([&](arc::handler &h) {
    auto local = h.get_access(sharded);
    auto in = h.get_access(dram);
    h.create_kernel<shard_reader>(on(cores), [=] {
      const auto first = arc::this_core().index * block;
      for (std::uint32_t i = 0; i < block && first + i < total; ++i) {
        arc::noc_async_read_page(first + i, in, local, i);
      }
      arc::noc_async_read_barrier();
    });
  });
  q.copy(sharded, std::span(output)).wait_and_throw();
  require_words(output, std::span(other).first(element_count), "read by each core");
}

// Every worker core holds 512 pages, 1 MiB, except the last, which holds 505,
// so the upload is about 130 MiB on a 130-core grid.
TEST_CASE("grid") {
  const auto grid = arc::queue().compute_grid_size();
  const arc::core_set cores(arc::core_range{{0, 0}, {grid.x - 1, grid.y - 1}});
  round_trip(cores, (cores.size() * 512 - 7) * page_words, true);
}

// 10 pages on 4 cores are blocks of 3, 3, 3, and 1, and the last page holds
// 507 of its 512 words.
TEST_CASE("uneven") { round_trip({{0, 0}, {3, 2}, {1, 4}, {6, 1}}, 10 * page_words - 5, false); }

// A backed circular buffer over a sharded buffer counts one core's block.
// context's buffer_rejected checks that a sharded DRAM buffer is rejected.
TEST_CASE("rejected") {
  arc::queue q;
  arc::buffer<std::uint32_t> sharded(q, {.element_count = 10 * page_words,
                                         .page_element_count = page_words,
                                         .location = arc::address_space::l1,
                                         .layout = arc::layout::sharded,
                                         .cores = {{0, 0}, {1, 0}, {2, 0}, {3, 0}}});
  CHECK_THROWS_MATCHES(
      q.submit([&](arc::handler &h) {
        arc::circular_buffer<std::uint32_t>(h, arc::backed_by, sharded, {.page_count = 4});
      }),
      std::invalid_argument,
      arc_test::message_contains(
          "pages 0 to 3 pass the end of its buffer, which has 3 pages on each core"));
  q.submit([&](arc::handler &h) {
     arc::circular_buffer<std::uint32_t>(h, arc::backed_by, sharded, {.page_count = 3});
   }).wait_and_throw();
}

// A page index that reaches past the end of L1 fails the kernel.
TEST_CASE("index_rejected", "[simulator_traps]") {
  arc::queue q;
  const arc::core_coord core{0, 0};
  arc::buffer<std::uint32_t> local(q, {.element_count = page_words,
                                       .page_element_count = page_words,
                                       .location = arc::address_space::l1,
                                       .layout = arc::layout::sharded,
                                       .cores = {core}});
  arc::buffer<std::uint32_t> dram(q,
                                  {.element_count = page_words, .page_element_count = page_words});
  // 768 pages of 2048 bytes cover all 1.5 MiB of L1, so this one starts past
  // its end from any user address.
  constexpr std::uint32_t past_l1 = 768;
  REQUIRE_THROWS_MATCHES(q.submit([&](arc::handler &h) {
                            auto src = h.get_access(dram);
                            auto dst = h.get_access(local);
                            h.create_kernel<bad_index_reader>(on({core}), [=] {
                              arc::noc_async_read_page(0, src, dst, past_l1);
                            });
                          }).wait_and_throw(),
                         std::runtime_error, arc_test::message_contains("invalid argument"));
}

} // namespace
