#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "buffer.hpp"
#include "context.hpp"
#include "core.hpp"
#include "device.hpp"
#include "handler.hpp"

namespace arc {

namespace detail {

class event_impl;
class queue_impl;

std::shared_ptr<event_impl> queue_submit(const std::shared_ptr<queue_impl> &owner,
                                         handler submission);
// Copies `host` into the buffer if `to_device`, else the buffer into `host`.
std::shared_ptr<event_impl> queue_copy(const std::shared_ptr<queue_impl> &owner,
                                       const std::shared_ptr<buffer_impl> &buffer,
                                       std::span<const std::byte> host, bool to_device);

} // namespace detail

class event {
public:
  event() = default;
  void wait() const;

  void wait_and_throw() const;

private:
  friend class queue;
  explicit event(std::shared_ptr<detail::event_impl> implementation)
      : m_impl(std::move(implementation)) {}

  std::shared_ptr<detail::event_impl> m_impl;
};

class queue {
public:
  queue();
  explicit queue(const context &owner);
  queue(const queue &) noexcept = default;
  queue &operator=(const queue &) noexcept = default;
  queue(queue &&) noexcept = default;
  queue &operator=(queue &&) noexcept = default;

  // The logical worker grid: x columns by y rows. Every core in it is a
  // worker that kernels and L1 buffers can use. Like tt-metal's
  // compute_with_storage_grid_size, except that ARC reserves no cores.
  core_coord compute_grid_size() const;

  template <typename T> event submit(const T &cgf) {
    if (!m_impl) {
      throw std::logic_error("Cannot submit using a moved-from queue");
    }
    handler h{m_impl};
    cgf(h);
    return event(detail::queue_submit(m_impl, std::move(h)));
  }

  template <typename HostT, std::size_t Extent, typename DataT>
    requires std::is_same_v<std::remove_const_t<HostT>, DataT>
  event copy(std::span<HostT, Extent> source, const buffer<DataT> &destination) {
    return event(detail::queue_copy(m_impl, destination.m_impl, std::as_bytes(source), true));
  }

  template <typename DataT, std::size_t Extent>
  event copy(const buffer<DataT> &source, std::span<DataT, Extent> destination) {
    return event(
        detail::queue_copy(m_impl, source.m_impl, std::as_writable_bytes(destination), false));
  }

private:
  friend struct detail::access;
  std::shared_ptr<detail::queue_impl> m_impl;
};

} // namespace arc
