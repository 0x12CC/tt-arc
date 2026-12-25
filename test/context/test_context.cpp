// Checks how a context's queue behaves when a submission fails, that buffers
// do not wait for a running kernel, that submit rejects an image built for
// another ABI but runs the others, the buffers and copies the runtime
// rejects, that a DRAM buffer survives a round trip, that a RISC running an
// image again starts from its initial data, and queues on an explicit
// context.
// Workaround for ttsim's speed: the timeout case is [hardware_only], because
// a simulator's launch deadline is a minute.
#include "../common/arc_catch.hpp"

#include <algorithm>
#include <arc/arc.hpp>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <format>
#include <limits>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// The ABI versions this ARC builds images with, which the runtime expects.
#include "../../src/compiler/blackhole_target.hpp"

namespace {

namespace blackhole = arc::detail::blackhole;

using namespace std::chrono_literals;
using steady = std::chrono::steady_clock;

constexpr arc::core_coord core{0, 0};
constexpr std::uint32_t page_words = 1024; // 4 KiB pages

// Kernel names declared inside a function can mangle differently on the host
// and the device.
struct copy_reader;
struct copy_writer;
struct too_large;
struct wraps;
struct blocked;
struct spin;
struct never_released;
struct bad_pack;
struct any_kernel;
struct rerun_kernel;
struct rerun_other;

// Device globals of the rerun case, in .data and in .bss.
volatile std::uint32_t rerun_data = 7;
volatile std::uint32_t rerun_bss;

// Copies 50 pages from DRAM to DRAM through a circular buffer on `core`, and
// checks the result.
void copy_through(arc::queue &q, std::uint32_t seed) {
  constexpr std::uint32_t pages = 50;
  constexpr std::size_t elements = std::size_t{pages} * page_words;
  arc::buffer<std::uint32_t> in(q, {.element_count = elements, .page_element_count = page_words});
  arc::buffer<std::uint32_t> out(q, {.element_count = elements, .page_element_count = page_words});
  std::vector<std::uint32_t> input(elements), output(elements);
  for (std::size_t i = 0; i < elements; ++i) {
    input[i] = static_cast<std::uint32_t>(i * 2654435761u + seed);
    // Every word differs from the input's, so a page the kernels do not copy
    // fails the check, whatever an earlier run left in DRAM.
    output[i] = ~input[i];
  }
  q.copy(std::span<const std::uint32_t>(input), in);
  q.copy(std::span<const std::uint32_t>(output), out);
  q.submit([&](arc::handler &h) {
    auto src = h.get_access(in);
    auto dst = h.get_access(out);
    arc::circular_buffer<std::uint32_t> cb(
        h, {.page_element_count = page_words, .page_count = 2, .cores = {core}});
    h.create_kernel<copy_reader>(
        arc::data_movement_config{.cores = {core},
                                  .processor = arc::data_movement_processor::riscv_1,
                                  .noc = arc::noc::noc_0},
        [=] {
          for (std::uint32_t i = 0; i < pages; ++i) {
            arc::cb_reserve_back(cb, 1);
            arc::noc_async_read_page(i, src, cb);
            arc::noc_async_read_barrier();
            arc::cb_push_back(cb, 1);
          }
        });
    h.create_kernel<copy_writer>(
        arc::data_movement_config{.cores = {core},
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_1},
        [=] {
          for (std::uint32_t i = 0; i < pages; ++i) {
            arc::cb_wait_front(cb, 1);
            arc::noc_async_write_page(i, dst, cb);
            arc::noc_async_write_barrier();
            arc::cb_pop_front(cb, 1);
          }
        });
  });
  q.copy(out, std::span(output)).wait_and_throw();
  REQUIRE(std::ranges::equal(output, input));
}

// A 512 KiB circular buffer fits in a core's 1.25 MiB of user L1, so submit
// accepts it, but not beside a 1 MiB L1 buffer, so its launch fails. The
// failure is the submission's alone: the copy queued after it runs, with the
// L1 buffer still held, and is checked before the failed event.
TEST_CASE("l1_shortage") {
  arc::queue q;
  arc::buffer<std::uint32_t> held(q, {.element_count = 256 * page_words,
                                      .page_element_count = page_words,
                                      .location = arc::address_space::l1,
                                      .cores = {core}});
  auto failed = q.submit([&](arc::handler &h) {
    arc::circular_buffer<std::uint32_t> cb(
        h, {.page_element_count = page_words, .page_count = 128, .cores = {core}});
    h.create_kernel<too_large>(
        arc::data_movement_config{.cores = {core},
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_0},
        [=] {
          arc::cb_reserve_back(cb, 1);
          arc::cb_push_back(cb, 1);
        });
  });
  copy_through(q, 1);
  REQUIRE_THROWS_MATCHES(failed.wait_and_throw(), std::runtime_error,
                         arc_test::message_contains("needs 524288 bytes of L1 on core (0, 0)"));
  copy_through(q, 2);
}

// A kernel fails right after it starts a read, while another RISC waits on
// it. The context then fails the submission and all later work with the
// kernel's error.
TEST_CASE("kernel_error", "[simulator_traps]") {
  arc::queue q;
  arc::buffer<std::uint32_t> in(q, {.element_count = page_words, .page_element_count = page_words});
  std::vector<std::uint32_t> host(page_words);
  constexpr auto message = "Device kernel on brisc of core (0, 0) failed: circular buffer call "
                           "for no pages or past the end of the buffer";
  REQUIRE_THROWS_MATCHES(
      q.submit([&](arc::handler &h) {
         auto src = h.get_access(in);
         arc::circular_buffer<std::uint32_t> cb(
             h, {.page_element_count = page_words, .page_count = 1, .cores = {core}});
         h.create_kernel<wraps>(
             arc::data_movement_config{.cores = {core},
                                       .processor = arc::data_movement_processor::riscv_0,
                                       .noc = arc::noc::noc_0},
             [=] {
               arc::cb_reserve_back(cb, 1);
               arc::noc_async_read_page(0, src, cb);
               // Two pages of a one-page buffer wrap.
               arc::cb_reserve_back(cb, 2);
             });
         h.create_kernel<blocked>(
             arc::data_movement_config{.cores = {core},
                                       .processor = arc::data_movement_processor::riscv_1,
                                       .noc = arc::noc::noc_1},
             [=] { arc::cb_wait_front(cb, 1); });
       }).wait_and_throw(),
      std::runtime_error, arc_test::message_contains(message));
  REQUIRE_THROWS_MATCHES(q.copy(in, std::span(host)).wait_and_throw(), std::runtime_error,
                         arc_test::message_contains(message));
}

// A compute kernel that fails leaves its other TRISCs stopped mid-kernel,
// and the host cannot see what they left in the Tensix coprocessor, so the
// context fails all later work with the kernel's error.
TEST_CASE("compute_error", "[simulator_traps]") {
  arc::queue q;
  arc::buffer<std::uint32_t> data(q, {.element_count = 16, .page_element_count = 16});
  std::vector<std::uint32_t> host(16);
  constexpr auto message = "failed: DST index past the half of DST in use";
  REQUIRE_THROWS_MATCHES(q.submit([&](arc::handler &h) {
                            arc::circular_buffer<arc::bfloat16> cb(
                                h,
                                {.page_element_count = 32 * 32, .page_count = 2, .cores = {core}});
                            // DST holds 8 tiles, so index 8 is out of range.
                            h.create_kernel<bad_pack>(arc::compute_config{.cores = {core}},
                                                      [=] { arc::pack_tile(8, cb); });
                          }).wait_and_throw(),
                         std::runtime_error, arc_test::message_contains(message));
  REQUIRE_THROWS_MATCHES(q.copy(data, std::span(host)).wait_and_throw(), std::runtime_error,
                         arc_test::message_contains(message));
}

// A kernel that never finishes times out, and the device's state is then
// unknown, so the context fails all later work. Hardware only: a simulator's
// deadline is a minute.
TEST_CASE("timeout", "[hardware_only]") {
  arc::queue q;
  arc::buffer<std::uint32_t> data(q, {.element_count = 16, .page_element_count = 16});
  std::vector<std::uint32_t> host(16);
  REQUIRE_THROWS_MATCHES(
      q.submit([&](arc::handler &h) {
         arc::semaphore s(h, {.initial_value = 0, .cores = {core}});
         h.create_kernel<never_released>(
             arc::data_movement_config{.cores = {core},
                                       .processor = arc::data_movement_processor::riscv_0,
                                       .noc = arc::noc::noc_0},
             [=] { arc::noc_semaphore_wait(s, 1); });
       }).wait_and_throw(),
      std::runtime_error, arc_test::message_contains("Kernel launch timed out"));
  REQUIRE_THROWS_MATCHES(q.copy(data, std::span(host)).wait_and_throw(), std::runtime_error,
                         arc_test::message_contains("Kernel launch timed out"));
}

// Waits without std::this_thread, which the device pass's library lacks.
void pause(steady::duration length) {
  const auto until = steady::now() + length;
  while (steady::now() < until) {
  }
}

// Submits a kernel that counts to `iterations`, without waiting for it.
arc::event spin_for(arc::queue &q, std::uint32_t iterations) {
  return q.submit([&](arc::handler &h) {
    h.create_kernel<spin>(
        arc::data_movement_config{.cores = {core},
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_0},
        [=] {
          for (std::uint32_t i = 0; i < iterations; ++i) {
            asm volatile("");
          }
        });
  });
}

steady::duration time_spin(arc::queue &q, std::uint32_t iterations) {
  const auto start = steady::now();
  spin_for(q, iterations).wait_and_throw();
  return steady::now() - start;
}

// The iterations that take the spin kernel about `target`. It doubles the
// count until a launch takes 250 ms, and takes the time per iteration from
// the last two launches, whose difference cancels the launch's own cost. A
// RISC's speed varies with its clock, and ttsim runs one about 1000 times
// slower than hardware.
std::uint32_t iterations_for(arc::queue &q, steady::duration target) {
  std::uint32_t count = 10'000;
  auto last = time_spin(q, count);
  for (;;) {
    const auto now = time_spin(q, 2 * count);
    count *= 2;
    if (now >= 250ms || count >= 1u << 30) {
      const auto per_iteration = std::chrono::duration<double>(now - last) / (count / 2);
      const auto iterations = std::chrono::duration<double>(target) / per_iteration;
      return static_cast<std::uint32_t>(std::clamp(iterations, 1.0, 4e9));
    }
    last = now;
  }
}

// While a kernel spins for about three seconds, well inside the launch
// deadline, the host creates and drops an L1 and a DRAM buffer 20 times.
// Each pair must take well under a second, and the kernel must still be
// running when the last is gone: launch holds the pool mutex only to place
// and free, not while the kernel runs.
//
// The host cannot see the kernel start, because every copy queues behind it.
// The worker is idle when the submission arrives, so it places the
// submission, the start of the window in which launch used to hold the
// mutex, at once; the pairs begin 200 ms later.
TEST_CASE("buffer_during_kernel") {
  arc::queue q;
  const auto iterations = iterations_for(q, 3s);
  auto running = spin_for(q, iterations);
  pause(200ms);
  steady::duration longest{};
  for (int i = 0; i < 20; ++i) {
    const auto before = steady::now();
    {
      arc::buffer<std::uint32_t> l1(q, {.element_count = page_words,
                                        .page_element_count = page_words,
                                        .location = arc::address_space::l1,
                                        .cores = {core}});
      arc::buffer<std::uint32_t> dram(
          q, {.element_count = page_words, .page_element_count = page_words});
    }
    longest = std::max(longest, steady::now() - before);
    pause(10ms);
  }
  const auto buffers_done = steady::now();
  running.wait_and_throw();
  const auto remaining = steady::now() - buffers_done;
  const auto ms = [](steady::duration d) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(d).count();
  };
  std::println("{} iterations; the slowest buffer pair took {} ms; the kernel ran {} ms after "
               "the last",
               iterations, ms(longest), ms(remaining));
  // A kernel that ends sooner would not show that buffers stop waiting for it.
  REQUIRE(remaining >= 1s);
  REQUIRE(longest < 1s);
}

// `value` with its last digit changed, as text of the same length.
std::string other_version(unsigned value) {
  auto text = std::to_string(value);
  text.back() = text.back() == '9' ? '0' : static_cast<char>(text.back() + 1);
  return text;
}

// Registers a copy of this program's first device image with the manifest
// field `key` changed from `version` to another number of the same length,
// as if another ARC version had built it. Text of the same length keeps every
// ELF offset valid. Submit rejects that image on the host and still finds
// kernels in the program's own images, so a copy through the device works. A
// kernel that no accepted image has then fails with the rejected image's
// error, which names both versions. Each call registers its own copy, which
// the deque keeps at a fixed address for the life of the process, because
// the registry holds a span of it.
void rejects_image(std::string_view key, unsigned version, std::string_view what) {
  static std::deque<std::vector<std::byte>> images;
  const auto original = arc::detail::embedded_device_images().front();
  auto &image = images.emplace_back(original.begin(), original.end());
  const auto bad = other_version(version);
  const auto from = std::format("\"{}\":{},", key, version);
  const auto to = std::format("\"{}\":{},", key, bad);
  const auto at =
      std::string_view(reinterpret_cast<const char *>(image.data()), image.size()).find(from);
  if (at == std::string_view::npos) {
    FAIL(std::format("The device image has no {}", from));
  }
  std::memcpy(image.data() + at, to.data(), to.size());
  arc::detail::arc_register_device_image(reinterpret_cast<const unsigned char *>(image.data()),
                                         image.size());
  arc::queue q;
  copy_through(q, version);
  REQUIRE_THROWS_MATCHES(
      q.submit([&](arc::handler &h) {
        h.create_kernel<any_kernel>(
            arc::data_movement_config{.cores = {core},
                                      .processor = arc::data_movement_processor::riscv_0,
                                      .noc = arc::noc::noc_0},
            [] {});
        // Give the kernel an ID that no image has, so the lookup misses.
        auto &kernel = const_cast<arc::kernel_invocation &>(h.kernels().back());
        kernel.arguments.kernel_id += "-missing";
      }),
      std::runtime_error,
      arc_test::message_contains(std::format(
          "No embedded device image matches the requested kernel. Rejected an embedded device "
          "image: Embedded device image has {} {}, but this runtime expects {} {}",
          what, bad, what, version)));
}

TEST_CASE("image_launch_abi") { rejects_image("launch_abi", blackhole::launch_abi, "launch ABI"); }

TEST_CASE("image_capture_abi") {
  rejects_image("abi_version", blackhole::capture_abi, "capture ABI");
}

// The buffer constructor rejects a sharded DRAM buffer, an empty buffer, a
// DRAM buffer given cores, and a byte size that overflows size_t.
TEST_CASE("buffer_rejected") {
  arc::queue q;
  const auto make = [&q](const arc::buffer_config &config) {
    arc::buffer<std::uint32_t>(q, config);
  };
  CHECK_THROWS_MATCHES(make({.element_count = page_words,
                             .page_element_count = page_words,
                             .layout = arc::layout::sharded}),
                       std::invalid_argument,
                       arc_test::message_contains("A sharded buffer must be in L1"));
  CHECK_THROWS_MATCHES(
      make({.element_count = 0, .page_element_count = page_words}), std::invalid_argument,
      arc_test::message_contains("ARC requires nonempty buffers with nonzero pages"));
  CHECK_THROWS_MATCHES(
      make({.element_count = page_words, .page_element_count = page_words, .cores = {core}}),
      std::invalid_argument,
      arc_test::message_contains("A DRAM buffer uses every bank and takes no cores"));
  CHECK_THROWS_MATCHES(
      make({.element_count = std::numeric_limits<std::size_t>::max() / 2,
            .page_element_count = page_words}),
      std::length_error,
      arc_test::message_contains("Buffer size overflows the address representation"));
}

// A copy must cover the whole buffer in both directions. A rejected copy
// throws before it is queued, so a full copy afterwards still works.
TEST_CASE("copy_size_rejected") {
  arc::queue q;
  arc::buffer<std::uint32_t> buffer(
      q, {.element_count = page_words, .page_element_count = page_words});
  std::vector<std::uint32_t> shorter(page_words - 1), longer(page_words + 1);
  constexpr auto message = "Copy span must match the entire buffer size";
  for (auto *host : {&shorter, &longer}) {
    CHECK_THROWS_MATCHES(q.copy(std::span<const std::uint32_t>(*host), buffer),
                         std::invalid_argument, arc_test::message_contains(message));
    CHECK_THROWS_MATCHES(q.copy(buffer, std::span(*host)), std::invalid_argument,
                         arc_test::message_contains(message));
  }
  std::vector<std::uint32_t> input(page_words), output(page_words);
  for (std::uint32_t i = 0; i < page_words; ++i) {
    input[i] = i * 2654435761u;
  }
  q.copy(std::span<const std::uint32_t>(input), buffer);
  q.copy(buffer, std::span(output)).wait_and_throw();
  CHECK(std::ranges::equal(output, input));
}

// A DRAM buffer comes back from the device byte for byte. It is the first
// allocation, so page 0 sits at the lowest address ARC hands out, and it puts
// 512 KiB in each bank. Each copy runs UMD's DRAM barrier, which writes a flag
// below that address. Both catch a bank target that reaches DRISC L1 instead
// of GDDR, as a non-preferred DRAM endpoint does in stream mode: it wraps
// every 128 KiB, so pages overwrite each other and the flag lands in page 0.
// On a freshly reset chip every endpoint reaches GDDR and this cannot fail.
TEST_CASE("dram_round_trip") {
  arc::queue q;
  constexpr std::size_t pages = 1024;
  constexpr std::size_t elements = pages * page_words;
  arc::buffer<std::uint32_t> buffer(q,
                                    {.element_count = elements, .page_element_count = page_words});
  std::vector<std::uint32_t> input(elements), output(elements);
  for (std::size_t i = 0; i < elements; ++i) {
    input[i] = static_cast<std::uint32_t>(i * 2654435761u + 1);
  }
  q.copy(std::span<const std::uint32_t>(input), buffer);
  q.copy(buffer, std::span(output)).wait_and_throw();
  std::size_t wrong = 0;
  for (std::size_t i = 0; i < elements; ++i) {
    if (output[i] != input[i] && wrong++ < 4) {
      std::println("Page {} word {}: read {:#010x}, wrote {:#010x}", i / page_words, i % page_words,
                   output[i], input[i]);
    }
  }
  REQUIRE(wrong == 0);
}

// A RISC that runs an image it already holds keeps the image's code from the
// last launch, but each launch must start from the image's initial .data and
// a zeroed .bss. The kernel increments a global of each and records both,
// three times, the last after another kernel of the image zeroes the first.
TEST_CASE("rerun") {
  arc::queue q;
  arc::buffer<std::uint32_t> l1(q, {.element_count = page_words,
                                    .page_element_count = page_words,
                                    .location = arc::address_space::l1,
                                    .cores = {core}});
  const auto config = arc::data_movement_config{
      .cores = {core}, .processor = arc::data_movement_processor::riscv_0, .noc = arc::noc::noc_0};
  for (int run = 0; run < 3; ++run) {
    // No launch records this, so a launch that writes nothing fails.
    std::vector<std::uint32_t> result(page_words, 0xffffffff);
    q.copy(std::span<const std::uint32_t>(result), l1);
    if (run == 2) {
      q.submit(
          [&](arc::handler &h) { h.create_kernel<rerun_other>(config, [] { rerun_data = 0; }); });
    }
    q.submit([&](arc::handler &h) {
      auto out = h.get_access(l1);
      h.create_kernel<rerun_kernel>(config, [=] {
        auto *words = reinterpret_cast<volatile std::uint32_t *>(
            static_cast<std::uintptr_t>(out.descriptor.base_address));
        const std::uint32_t data = rerun_data + 1;
        const std::uint32_t bss = rerun_bss + 1;
        rerun_data = data;
        rerun_bss = bss;
        words[0] = data;
        words[1] = bss;
      });
    });
    q.copy(l1, std::span(result)).wait_and_throw();
    INFO(std::format("Launch {}", run));
    const auto data = result[0], bss = result[1];
    REQUIRE(data == 8);
    REQUIRE(bss == 1);
  }
}

// The options a default context would use: the simulator that
// ARC_SIMULATOR_PATH names, or hardware.
arc::discovery_options device_options() {
  arc::discovery_options options;
  if (const char *path = std::getenv("ARC_SIMULATOR_PATH"); path && *path) {
    options.backend = arc::backend::simulator;
    options.simulator_path = path;
  }
  return options;
}

// Two queues on one explicit context share its allocations and its FIFO.
// Each queue allocates a buffer and uploads to the other's, and the other
// queue downloads it with no wait in between. Separate pools would put both
// buffers at one address, and separate FIFOs could run a download before its
// upload. The second round swaps the data, so the stale contents of either
// buffer cannot pass. While the context lives, a second context for
// the same device fails.
TEST_CASE("explicit") {
  arc::context context(device_options());
  arc::queue a(context), b(context);
  const arc::buffer_config config{.element_count = page_words, .page_element_count = page_words};
  arc::buffer<std::uint32_t> on_a(a, config), on_b(b, config);
  std::vector<std::uint32_t> x(page_words), y(page_words);
  for (std::uint32_t i = 0; i < page_words; ++i) {
    x[i] = 0x10000000 | i;
    y[i] = 0x20000000 | i;
  }
  std::vector<std::vector<std::uint32_t>> results(4, std::vector<std::uint32_t>(page_words));
  b.copy(std::span<const std::uint32_t>(x), on_a);
  a.copy(std::span<const std::uint32_t>(y), on_b);
  a.copy(on_a, std::span(results[0]));
  b.copy(on_b, std::span(results[1]));
  a.copy(std::span<const std::uint32_t>(y), on_a);
  b.copy(std::span<const std::uint32_t>(x), on_b);
  b.copy(on_a, std::span(results[2]));
  a.copy(on_b, std::span(results[3])).wait_and_throw();
  const std::vector<std::uint32_t> *expected[] = {&x, &y, &y, &x};
  for (std::size_t i = 0; i < results.size(); ++i) {
    INFO(std::format("Download {} must hold the data uploaded before it", i));
    CHECK(std::ranges::equal(results[i], *expected[i]));
  }
  CHECK_THROWS_MATCHES(arc::context(device_options()), std::logic_error,
                       arc_test::message_contains("Device already has a live ARC queue context"));
}

} // namespace
