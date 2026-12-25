#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <type_traits>

#include "accessor.hpp"
#include "buffer.hpp"
#include "core.hpp"
#include "data_format.hpp"

namespace arc {

class handler;

// A circular buffer lives on each core in `cores`, defaulting to core (0, 0).
// It has the same L1 address and overlay stream on every core, so one
// descriptor serves a kernel on all of them, and each core's kernels use their
// own core's pages.
//
// `format` is the tile format of each page, which compute operations unpack
// and pack. Without it, the format follows the element type: bfp8_b for
// bfp8_b_tile, float16_b for a 2-byte type such as arc::bfloat16, and none
// for other types, which compute operations reject. A buffer that names a
// format must have pages of exactly one tile of it, tile_bytes(format).
struct circular_buffer_config {
  std::size_t page_element_count = 0;
  std::size_t page_count = 0;
  core_set cores = {};
  std::optional<data_format> format = {};
};

// Selects the circular_buffer constructor that shares another buffer's pages.
struct share_pages_t {
  explicit share_pages_t() = default;
};
inline constexpr share_pages_t share_pages{};

// Selects the circular_buffer constructor whose pages are an L1 buffer's.
struct backed_by_t {
  explicit backed_by_t() = default;
};
inline constexpr backed_by_t backed_by{};

// The pages of an L1 buffer that a backed circular buffer uses: `page_count`
// of them from `first_page`, on `cores`, which default to all of the buffer's.
// With `filled`, launch starts the circular buffer with every page pushed, so
// a consumer can wait on pages that are already in place without a producer.
// Otherwise it starts empty, like any circular buffer. `format` is as in
// circular_buffer_config, and when given, the buffer's pages must be one tile
// of it.
struct backed_circular_buffer_config {
  std::size_t first_page = 0;
  std::size_t page_count = 0;
  core_set cores = {};
  bool filled = false;
  std::optional<data_format> format = {};
};

namespace detail {
class buffer_impl;

circular_buffer_descriptor create_circular_buffer(handler &owner,
                                                  const circular_buffer_config &config,
                                                  std::size_t element_bytes,
                                                  std::uint32_t default_format);
circular_buffer_descriptor share_circular_buffer(handler &owner,
                                                 const circular_buffer_descriptor &pages);
circular_buffer_descriptor
create_backed_circular_buffer(handler &owner, const std::shared_ptr<buffer_impl> &pages,
                              const backed_circular_buffer_config &config,
                              std::uint32_t default_format);
circular_buffer_descriptor describe_circular_buffer(const buffer_impl &buffer);

extern "C" void arc_device_cb_reserve_back(const circular_buffer_descriptor *cb,
                                           std::uint32_t pages);
extern "C" void arc_device_cb_push_back(const circular_buffer_descriptor *cb, std::uint32_t pages);
extern "C" void arc_device_cb_wait_front(const circular_buffer_descriptor *cb, std::uint32_t pages);
extern "C" void arc_device_cb_pop_front(const circular_buffer_descriptor *cb, std::uint32_t pages);
extern "C" std::uint32_t arc_device_cb_write_address(const circular_buffer_descriptor *cb);
extern "C" std::uint32_t arc_device_cb_read_address(const circular_buffer_descriptor *cb);
extern "C" void arc_device_cb_read_page(std::uint32_t page, const accessor_descriptor *remote,
                                        const circular_buffer_descriptor *cb, std::uint32_t index);
extern "C" void arc_device_cb_write_page(std::uint32_t page, const accessor_descriptor *remote,
                                         const circular_buffer_descriptor *cb, std::uint32_t index);
extern "C" void arc_device_cb_write_unicast(const circular_buffer_descriptor *cb,
                                            std::uint32_t pages, std::uint32_t index,
                                            std::uint32_t x, std::uint32_t y);
extern "C" void arc_device_cb_write_multicast(const circular_buffer_descriptor *cb,
                                              std::uint32_t pages, std::uint32_t index,
                                              std::uint32_t first_x, std::uint32_t first_y,
                                              std::uint32_t last_x, std::uint32_t last_y,
                                              std::uint32_t loopback);
} // namespace detail

// A circular buffer belongs to one kernel submission, like a SYCL
// local_accessor: construct it from the submission's handler and capture it in
// that submission's kernels. Launch gives it L1 pages and a stream while the
// submission runs; until then its descriptor names it by an identity. It holds
// only plain data, so a kernel captures it by copy.
template <typename DataT>
  requires std::is_trivially_copyable_v<DataT>
class circular_buffer {
public:
  circular_buffer(handler &owner, const circular_buffer_config &config)
      : descriptor{detail::create_circular_buffer(owner, config, sizeof(DataT),
                                                  detail::default_format<DataT>())} {}

  // A second circular buffer over `other`'s pages: same cores, address, and
  // format, its own stream and page counters, like two CB indices in one tt-metal
  // CircularBufferConfig. The kernels must keep one buffer from overwriting
  // pages the other still holds. `other` must belong to the same submission.
  circular_buffer(handler &owner, share_pages_t, const circular_buffer &other)
      : descriptor{detail::share_circular_buffer(owner, other.descriptor)} {}

  // A circular buffer over pages of `pages`, an L1 buffer of the same context
  // on every core in `config.cores`, like tt-metal's globally allocated
  // circular buffer. Launch gives it a stream but no L1: its pages are the
  // buffer's, at the buffer's address, and keep their contents between
  // submissions. Its page size is the buffer's, and its format defaults from
  // DataT as for any circular buffer. The submission keeps the buffer alive
  // until it completes.
  circular_buffer(handler &owner, backed_by_t, buffer<DataT> &pages,
                  const backed_circular_buffer_config &config)
      : descriptor{detail::create_backed_circular_buffer(owner, pages.m_impl, config,
                                                         detail::default_format<DataT>())} {}

  std::size_t page_count() const noexcept { return descriptor.page_count; }

  detail::circular_buffer_descriptor descriptor;
};

// Device-side operations, named after tt-metal's dataflow API. Each circular
// buffer has one producer (reserve, fill, barrier, push) and one consumer
// (wait, drain, barrier, pop). They can be kernels on different RISCs or the
// same kernel, and a kernel can use any number of the core's circular buffers.
// Push and pop do not wait for NoC transfers, so call
// noc_async_read_barrier before cb_push_back and noc_async_write_barrier
// before cb_pop_front. As in tt-metal, a reservation or wait of `pages` cannot
// wrap past the end of the buffer, so use a page count that is a multiple of
// `pages`.

template <typename DataT>
void cb_reserve_back(const circular_buffer<DataT> &cb, std::uint32_t pages) {
  detail::arc_device_cb_reserve_back(&cb.descriptor, pages);
}

template <typename DataT> void cb_push_back(const circular_buffer<DataT> &cb, std::uint32_t pages) {
  detail::arc_device_cb_push_back(&cb.descriptor, pages);
}

template <typename DataT>
void cb_wait_front(const circular_buffer<DataT> &cb, std::uint32_t pages) {
  detail::arc_device_cb_wait_front(&cb.descriptor, pages);
}

template <typename DataT> void cb_pop_front(const circular_buffer<DataT> &cb, std::uint32_t pages) {
  detail::arc_device_cb_pop_front(&cb.descriptor, pages);
}

// Returns the first reserved page, valid between cb_reserve_back and
// cb_push_back.
template <typename DataT> DataT *get_write_ptr(const circular_buffer<DataT> &cb) {
  return reinterpret_cast<DataT *>(
      static_cast<std::uintptr_t>(detail::arc_device_cb_write_address(&cb.descriptor)));
}

// Returns the first received page, valid between cb_wait_front and
// cb_pop_front.
template <typename DataT> DataT *get_read_ptr(const circular_buffer<DataT> &cb) {
  return reinterpret_cast<DataT *>(
      static_cast<std::uintptr_t>(detail::arc_device_cb_read_address(&cb.descriptor)));
}

// Reads a remote page into the reserved page `index` past the back.
template <typename DataT>
void noc_async_read_page(std::size_t page, const accessor<DataT> &src,
                         const circular_buffer<DataT> &dst, std::uint32_t index = 0) {
  detail::arc_device_cb_read_page(static_cast<std::uint32_t>(page), &src.descriptor,
                                  &dst.descriptor, index);
}

// Writes the received page `index` past the front to a remote page.
template <typename DataT>
void noc_async_write_page(std::size_t page, const accessor<DataT> &dst,
                          const circular_buffer<DataT> &src, std::uint32_t index = 0) {
  detail::arc_device_cb_write_page(static_cast<std::uint32_t>(page), &dst.descriptor,
                                   &src.descriptor, index);
}

// Writes `pages` reserved pages of `cb`, starting `index` pages past the
// write pointer, to the same pages of `cb` on the core at logical (x, y),
// like tt-metal's noc_async_write(get_write_ptr(cb) + offset,
// get_noc_addr(x, y, get_write_ptr(cb) + offset), bytes). Call it between
// cb_reserve_back and cb_push_back. The destination must hold `cb` and have
// reserved the same pages, which holds when both cores reserve and push the
// same page counts. The device checks that (x, y) is in the grid, but not
// that it holds `cb`. As for any NoC write, call noc_async_writes_flushed
// before changing the pages and noc_async_write_barrier to wait for delivery,
// and signal the destination with noc_semaphore_set_remote.
template <typename DataT>
void noc_async_write(const circular_buffer<DataT> &cb, std::uint32_t pages, std::uint32_t x,
                     std::uint32_t y, std::uint32_t index = 0) {
  detail::arc_device_cb_write_unicast(&cb.descriptor, pages, index, x, y);
}

// As noc_async_write, but to every core of `dests` except this one, like
// tt-metal's noc_async_write_multicast from get_write_ptr(cb) plus an offset.
// The index lets a sender multicast part of its reservation without pushing
// the pages before it. The device also checks that `dests` has a core other
// than this one.
template <typename DataT>
void noc_async_write_multicast(const circular_buffer<DataT> &cb, std::uint32_t pages,
                               const core_range &dests, std::uint32_t index = 0) {
  detail::arc_device_cb_write_multicast(&cb.descriptor, pages, index, dests.start.x, dests.start.y,
                                        dests.end.x, dests.end.y, 0);
}

// Same, and also writes this core's own pages when it is inside `dests`.
template <typename DataT>
void noc_async_write_multicast_loopback_src(const circular_buffer<DataT> &cb, std::uint32_t pages,
                                            const core_range &dests, std::uint32_t index = 0) {
  detail::arc_device_cb_write_multicast(&cb.descriptor, pages, index, dests.start.x, dests.start.y,
                                        dests.end.x, dests.end.y, 1);
}

} // namespace arc
