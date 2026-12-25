#pragma once

#include <cstdint>

namespace arc {

namespace detail {

struct accessor_descriptor {
  std::uint32_t base_address = 0;
  std::uint32_t page_bytes = 0;
  std::uint32_t bank_count = 0;
  std::uint32_t bank_table_address = 0;
};

static_assert(sizeof(accessor_descriptor) == 16);

// One overlay stream per circular buffer, as in tt-metal. Blackhole has 64.
inline constexpr std::uint32_t max_circular_buffers = 64;
// The device compares page counts modulo 2^16, as tt-metal does, so a buffer
// holds fewer than 2^16 pages.
inline constexpr std::uint32_t max_circular_buffer_pages = 0xffff;

// `format` is the data_format of each page's tile, or no_data_format.
// Compute operations read it to configure the unpacker.
struct circular_buffer_descriptor {
  accessor_descriptor storage;
  std::uint32_t page_count = 0;
  std::uint32_t stream = 0;
  std::uint32_t format = 0;
};

static_assert(sizeof(circular_buffer_descriptor) == 28);

// A semaphore's L1 address, the same on every core that holds it.
struct semaphore_descriptor {
  std::uint32_t address = 0;
};

static_assert(sizeof(semaphore_descriptor) == 4);

} // namespace detail

template <typename DataT> class accessor {
public:
  detail::accessor_descriptor descriptor;
};

} // namespace arc
