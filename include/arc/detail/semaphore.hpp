#pragma once

#include <cstdint>

#include "accessor.hpp"
#include "core.hpp"

namespace arc {

class handler;

// A semaphore lives on each core in `cores`, defaulting to core (0, 0).
struct semaphore_config {
  std::uint32_t initial_value = 0;
  core_set cores = {};
};

namespace detail {
semaphore_descriptor create_semaphore(handler &owner, const semaphore_config &config);

extern "C" void arc_device_semaphore_set(const semaphore_descriptor *semaphore,
                                         std::uint32_t value);
extern "C" void arc_device_semaphore_wait(const semaphore_descriptor *semaphore,
                                          std::uint32_t value);
extern "C" void arc_device_semaphore_wait_min(const semaphore_descriptor *semaphore,
                                              std::uint32_t value);
extern "C" void arc_device_semaphore_set_remote(const semaphore_descriptor *semaphore,
                                                std::uint32_t x, std::uint32_t y);
extern "C" void arc_device_semaphore_increment(const semaphore_descriptor *semaphore,
                                               std::uint32_t x, std::uint32_t y,
                                               std::uint32_t increment);
extern "C" void arc_device_semaphore_set_multicast(const semaphore_descriptor *semaphore,
                                                   std::uint32_t first_x, std::uint32_t first_y,
                                                   std::uint32_t last_x, std::uint32_t last_y);
} // namespace detail

// A 32-bit word in L1, at the same address on each core in its config's
// `cores`, like a semaphore from tt-metal's CreateSemaphore. It belongs to one
// kernel submission, like a circular buffer: construct it from the
// submission's handler and capture it in that submission's data-movement
// kernels. A compute kernel cannot capture one. Launch gives it its L1 word
// while the submission runs, and writes `initial_value` on every one of the
// cores before it starts any kernel.
class semaphore {
public:
  semaphore(handler &owner, const semaphore_config &config)
      : descriptor{detail::create_semaphore(owner, config)} {}

  detail::semaphore_descriptor descriptor;
};

// Device-side operations for data-movement kernels, named after tt-metal's
// dataflow API. Cores are logical coordinates, as in this_core() and
// core_set. A set lands in L1 before the same kernel's next increment, so a
// receiver can clear its flag and then signal the sender:
//
//   receiver: noc_semaphore_set(ready, 0);
//             noc_semaphore_inc(ready, sender_x, sender_y, 1);
//             noc_semaphore_wait(ready, 1);
//   sender:   noc_semaphore_wait(ready, 1);
//             noc_semaphore_set(ready, 0);
//             noc_semaphore_inc(ready, receiver_x, receiver_y, 1);

// Sets this core's copy of `s` to `value`.
inline void noc_semaphore_set(const semaphore &s, std::uint32_t value) {
  detail::arc_device_semaphore_set(&s.descriptor, value);
}

// Waits until this core's copy of `s` equals `value`. Like cb_wait_front, it
// waits as long as another core takes, so a value that never arrives ends in
// the launch deadline.
inline void noc_semaphore_wait(const semaphore &s, std::uint32_t value) {
  detail::arc_device_semaphore_wait(&s.descriptor, value);
}

// Waits until this core's copy of `s` is at least `value`, compared as
// unsigned integers, like tt-metal's noc_semaphore_wait_min. Use it for a
// counter that only grows, such as a phase number: a waiter that falls
// behind can find the counter already past the value it waits for, and an
// equality wait would then never return. Like noc_semaphore_wait, it fences
// before each read, because NoC writes do not invalidate the L0 data cache;
// CPU reads after it therefore see data that reached L1 before the value
// did, such as data the sender wrote before noc_semaphore_set_remote.
inline void noc_semaphore_wait_min(const semaphore &s, std::uint32_t value) {
  detail::arc_device_semaphore_wait_min(&s.descriptor, value);
}

// Writes this core's value of `s` to `s` on the core at logical (x, y), like
// tt-metal's noc_semaphore_set_remote. It first waits until every earlier
// write from this kernel has been acknowledged, which a destination does only
// once the bytes are in its L1, so a receiver that sees the value also sees
// everything this kernel wrote before it, to any core. Nothing weaker
// suffices: the NoC does not order two writes to different addresses even
// when they share a destination and a route. tt-metal leaves the barrier to
// the caller. The device checks that (x, y) is in the grid, but not that the
// core holds `s`.
inline void noc_semaphore_set_remote(const semaphore &s, std::uint32_t x, std::uint32_t y) {
  detail::arc_device_semaphore_set_remote(&s.descriptor, x, y);
}

// Atomically adds `increment` to the copy of `s` on the core at logical (x, y),
// which may be this core. It does not wait for the addition; the kernel's end
// does. The target must hold `s`: the device checks only that (x, y) is in the
// grid, and an increment to a core without `s` changes that core's user L1.
// An increment can reach its target before an earlier noc_async_write_page
// from the same kernel. Call noc_async_write_barrier() before an increment
// that tells another core its data has arrived.
inline void noc_semaphore_inc(const semaphore &s, std::uint32_t x, std::uint32_t y,
                              std::uint32_t increment) {
  detail::arc_device_semaphore_increment(&s.descriptor, x, y, increment);
}

// As noc_semaphore_set_remote, but to every core of `dests` except this one;
// the wait covers every destination of an earlier multicast. A flush is not
// enough: data that has left this core can still land after the value.
// tt-metal's kernels call noc_async_writes_flushed here instead.
inline void noc_semaphore_set_multicast(const semaphore &s, const core_range &dests) {
  detail::arc_device_semaphore_set_multicast(&s.descriptor, dests.start.x, dests.start.y,
                                             dests.end.x, dests.end.y);
}

} // namespace arc
