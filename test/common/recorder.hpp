#pragma once

// Some values only a kernel sees, such as where launch put a semaphore or a
// circular buffer. A kernel records them in a 64-byte L1 page on its core and
// copies the page to the core's slot of a DRAM buffer, which the host reads.

#include <arc/arc.hpp>

#include <cstdint>
#include <initializer_list>
#include <span>
#include <vector>

namespace arc_test {

constexpr std::uint32_t slot_words = 16;
// What the slots hold before a kernel records. A test whose kernels never
// record this value fails on a slot that no kernel wrote, whatever an earlier
// run left in DRAM.
constexpr std::uint32_t unwritten = 0xffffffff;

// Device code: writes `words` to slot `slot` of `slots` through the L1 page
// `scratch`.
inline void record(std::initializer_list<std::uint32_t> words, std::uint32_t slot,
                   const arc::accessor<std::uint32_t> &scratch,
                   const arc::accessor<std::uint32_t> &slots) {
  auto *page = reinterpret_cast<std::uint32_t *>(
      static_cast<std::uintptr_t>(scratch.descriptor.base_address));
  std::uint32_t i = 0;
  for (const auto word : words) {
    page[i++] = word;
  }
  arc::noc_async_write_page(slot, slots, scratch);
  arc::noc_async_write_barrier();
}

// DRAM slots, one for each of `cores`, filled with `unwritten`, and an L1
// scratch page on each of the cores.
struct recorder {
  arc::buffer<std::uint32_t> slots;
  arc::buffer<std::uint32_t> scratch;

  recorder(arc::queue &q, const arc::core_set &cores)
      : slots(q, {.element_count = cores.size() * slot_words, .page_element_count = slot_words}),
        scratch(q, {.element_count = slot_words,
                    .page_element_count = slot_words,
                    .location = arc::address_space::l1,
                    .cores = cores}) {
    const std::vector<std::uint32_t> words(slots.size(), unwritten);
    q.copy(std::span<const std::uint32_t>(words), slots);
  }

  std::vector<std::uint32_t> read(arc::queue &q) {
    std::vector<std::uint32_t> words(slots.size());
    q.copy(slots, std::span(words)).wait_and_throw();
    return words;
  }
};

} // namespace arc_test
