#pragma once

#include <cstddef>
#include <cstdint>

#include "accessor.hpp"

namespace arc {

namespace detail {
extern "C" void arc_device_read_page(std::uint32_t page, const accessor_descriptor *remote,
                                     const accessor_descriptor *local, std::uint32_t index);
extern "C" void arc_device_write_page(std::uint32_t page, const accessor_descriptor *remote,
                                      const accessor_descriptor *local, std::uint32_t index);
extern "C" void arc_device_write(std::uint32_t source, std::uint32_t x, std::uint32_t y,
                                 std::uint32_t target, std::uint32_t bytes);
extern "C" void arc_device_read(std::uint32_t x, std::uint32_t y, std::uint32_t source,
                                std::uint32_t target, std::uint32_t bytes);
extern "C" void arc_device_read_barrier();
extern "C" void arc_device_write_barrier();
extern "C" void arc_device_writes_flushed();

// Device addresses are 32 bits. The host never runs device operations, so the
// cast truncates nothing that runs.
inline std::uint32_t l1_address(const volatile void *pointer) {
  return static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(pointer));
}
} // namespace detail

// Reads page `page` of the DRAM buffer `src` into page `index` of `dst`, an L1
// buffer on this core, like the circular-buffer form's reserved page `index`.
// The device checks that the page lies in user L1, but not that `index` is
// below the buffer's page count on this core, which the accessor does not
// carry.
template <typename DataT>
void noc_async_read_page(std::size_t page, const accessor<DataT> &src, const accessor<DataT> &dst,
                         std::uint32_t index = 0) {
  detail::arc_device_read_page(static_cast<std::uint32_t>(page), &src.descriptor, &dst.descriptor,
                               index);
}

inline void noc_async_read_barrier() { detail::arc_device_read_barrier(); }

// Writes page `index` of `src`, an L1 buffer on this core, to page `page` of
// the DRAM buffer `dst`, with the same check on `index`.
template <typename DataT>
void noc_async_write_page(std::size_t page, const accessor<DataT> &dst, const accessor<DataT> &src,
                          std::uint32_t index = 0) {
  detail::arc_device_write_page(static_cast<std::uint32_t>(page), &dst.descriptor, &src.descriptor,
                                index);
}

inline void noc_async_write_barrier() { detail::arc_device_write_barrier(); }

// Unicast between this core's L1 and another core's, which device code names
// by logical coordinates, as in this_core() and core_set. A circular buffer,
// a semaphore, and an L1 buffer each sit at one address on every core that
// holds them, so their address on this core names the same bytes on another
// core, as in tt-metal's get_noc_addr(x, y, address).
//
// Both transfers move a positive multiple of 64 bytes between addresses that
// agree modulo 64, as the NoC requires for L1 on Blackhole; the device fails
// the kernel otherwise. Both ranges must lie in user L1, above ARC's
// reservation. The device fails the kernel for a core outside the grid. It
// does not check that the bytes belong to anything on the other core.
//
// Nothing orders two writes to different addresses on the destination, even
// from one kernel to one core: NoC Ordering.md promises per-byte order only
// for writes whose ranges overlap. Call noc_async_write_barrier before a
// write that tells the core its data has arrived, or signal with
// noc_semaphore_set_remote, which waits for that barrier itself.

// Writes `bytes` from this core's L1 at `src` to L1 address `dst` on the core
// at logical (x, y), like tt-metal's noc_async_write(src, get_noc_addr(x, y,
// dst), bytes). Call noc_async_writes_flushed before changing the source, and
// noc_async_write_barrier to wait for delivery.
inline void noc_async_write(const volatile void *src, std::uint32_t x, std::uint32_t y,
                            std::uint32_t dst, std::uint32_t bytes) {
  detail::arc_device_write(detail::l1_address(src), x, y, dst, bytes);
}

// Reads `bytes` from L1 address `src` on the core at logical (x, y) into this
// core's L1 at `dst`, like tt-metal's noc_async_read(get_noc_addr(x, y, src),
// dst, bytes). Call noc_async_read_barrier before using the data.
inline void noc_async_read(std::uint32_t x, std::uint32_t y, std::uint32_t src, volatile void *dst,
                           std::uint32_t bytes) {
  detail::arc_device_read(x, y, src, detail::l1_address(dst), bytes);
}

// Waits until the NoC has read the source of every write this kernel issued,
// so the source pages can change. Unlike noc_async_write_barrier, it does not
// wait for the destinations to acknowledge them, so it does not order the
// writes before a later signal. tt-metal's version polls a counter that the
// NIU raises before it finishes reading the source; ARC polls the one that
// falls after (NoC Counters.md).
inline void noc_async_writes_flushed() { detail::arc_device_writes_flushed(); }

} // namespace arc
