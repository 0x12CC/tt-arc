#pragma once

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <type_traits>

#include "accessor.hpp"
#include "core.hpp"

namespace arc {

class queue;
template <typename DataT>
  requires std::is_trivially_copyable_v<DataT>
class circular_buffer;

enum struct address_space {
  dram,
  l1,
};

enum struct layout {
  interleaved,
  sharded,
};

// A DRAM buffer interleaves its pages over every DRAM bank and takes no cores.
// An L1 buffer lives on each core in `cores`, at the same address on every
// core, defaulting to core (0, 0), and a kernel's accessor reaches its own
// core's pages. An interleaved L1 buffer holds all its pages on each core, and
// host copies reach it on one core only. A sharded L1 buffer gives each core
// a block of ceil(pages / cores) pages, as tt-metal's height sharding does:
// page p is page p % that count on core p / that count, in the order of
// `cores`. Host copies reach every core's block. Sharded DRAM buffers are not
// supported.
struct buffer_config {
  std::size_t element_count = 0;
  std::size_t page_element_count = 0;
  address_space location = address_space::dram;
  layout layout = layout::interleaved;
  core_set cores = {};
};

namespace detail {
class buffer_impl;

std::shared_ptr<buffer_impl> create_buffer(queue &owner, const buffer_config &config,
                                           std::size_t element_bytes);
std::size_t buffer_size_bytes(const std::shared_ptr<buffer_impl> &implementation) noexcept;
accessor_descriptor describe(const buffer_impl &buffer);
} // namespace detail

template <typename DataT>
  requires std::is_trivially_copyable_v<DataT>
class buffer {
public:
  buffer(queue &owner, const buffer_config &config)
      : m_impl{detail::create_buffer(owner, config, sizeof(DataT))} {}

  std::size_t size() const noexcept { return detail::buffer_size_bytes(m_impl) / sizeof(DataT); }
  std::size_t size_bytes() const noexcept { return detail::buffer_size_bytes(m_impl); }
  detail::accessor_descriptor device_descriptor() const {
    if (!m_impl) {
      throw std::logic_error("Cannot access a moved-from buffer");
    }
    return detail::describe(*m_impl);
  }

private:
  friend class queue;
  friend class handler;
  template <typename T>
    requires std::is_trivially_copyable_v<T>
  friend class circular_buffer;
  std::shared_ptr<detail::buffer_impl> m_impl;
};

} // namespace arc
