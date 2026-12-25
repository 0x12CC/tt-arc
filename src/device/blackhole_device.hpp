#pragma once

// Device code shared by the data-movement support library (blackhole.cpp) and
// the compute support library (blackhole_compute.cpp): the launch packet, MMIO,
// and each RISC's position in its circular buffers. Each support library is
// linked into an image on its own, so the definitions here appear once per
// image.

#include "blackhole_abi.hpp"

#include <arc/detail/accessor.hpp>

#include <cstdint>

namespace blackhole = arc::detail::blackhole;

extern "C" {
[[gnu::section(".arc.launch"), gnu::used]]
blackhole::launch_packet arc_launch = {.abi_version = blackhole::launch_abi,
                                       .capture_bytes = 0,
                                       .status = blackhole::launch_pending,
                                       .kernel_index = 0,
                                       .noc = 0,
                                       .core = {},
                                       .grid = {},
                                       .captures = {}};

// Declared in arc/detail/core.hpp, which is not freestanding.
const arc::core_identity *arc_device_this_core() { return &arc_launch.core; }

struct arc_kernel_record {
  void (*entry)(const void *);
  std::uint32_t capture_bytes;
};
extern const arc_kernel_record arc_kernel_table[];
extern const std::uint32_t arc_kernel_count;
}

namespace {
struct mmio {
  static std::uint32_t read(std::uint32_t address) {
    return *reinterpret_cast<volatile std::uint32_t *>(address);
  }
  static void write(std::uint32_t address, std::uint32_t value) {
    *reinterpret_cast<volatile std::uint32_t *>(address) = value;
  }
  static void fence() { asm volatile("fence iorw, iorw" ::: "memory"); }
  // The host polls the copy in the status summary.
  static void set_status(std::uint32_t status) {
    const auto window = reinterpret_cast<std::uintptr_t>(&arc_launch);
    write(window + blackhole::launch_status_offset, status);
    write(blackhole::status_summary_address +
              blackhole::status_summary_word(window) * sizeof(std::uint32_t),
          status);
    fence();
  }
  [[noreturn]] static void fail(std::uint32_t error) {
    set_status(blackhole::launch_failed | error);
    // Stop here, so a debugger can inspect the failure. On hardware, ebreak
    // pauses this RISC and the host reports the error code above. ttsim
    // v1.11.5 does not implement ebreak and aborts the host process instead.
    // The loop is reached only if a debugger resumes the RISC.
    asm volatile("ebreak");
    for (;;) {
      asm volatile("");
    }
  }
};

inline void require(bool ok, std::uint32_t error) {
  if (!ok) [[unlikely]] {
    mmio::fail(error);
  }
}

// The kernel that the launch packet names, after checking that the packet
// was built for this image's launch ABI and kernel table. A compute kernel's
// packet names NoC 0, though the TRISCs have no NoC.
inline const arc_kernel_record &launched_kernel() {
  require(arc_launch.abi_version == blackhole::launch_abi &&
              arc_launch.kernel_index < arc_kernel_count && arc_launch.noc < blackhole::noc_count &&
              arc_launch.core.index < arc_launch.core.count &&
              arc_launch.capture_bytes == arc_kernel_table[arc_launch.kernel_index].capture_bytes,
          blackhole::error_invalid_launch);
  return arc_kernel_table[arc_launch.kernel_index];
}

using cb_descriptor = arc::detail::circular_buffer_descriptor;

// This RISC's position in each circular buffer, like tt-metal's
// LocalCBInterface.
std::uint32_t cb_back[arc::detail::max_circular_buffers];
std::uint32_t cb_front[arc::detail::max_circular_buffers];

// Submit matched the page size, page count, and bank count to a circular
// buffer of the submission, so they are not checked again here. Launch
// wrote the address and stream, which are checked to keep a host bug from
// reaching outside user L1, the stream registers, or this RISC's positions.
// The pack and unpack addresses drop an address's low 4 bits, so an
// unaligned address would write below the buffer.
inline const cb_descriptor &checked(const cb_descriptor *cb) {
  const auto &storage = cb->storage;
  require(cb->stream < arc::detail::max_circular_buffers &&
              storage.base_address % blackhole::noc_alignment == 0 &&
              storage.base_address >= blackhole::user_l1_begin &&
              storage.base_address <= blackhole::l1_bytes &&
              std::uint64_t{cb->page_count} * storage.page_bytes <=
                  blackhole::l1_bytes - storage.base_address,
          blackhole::error_invalid_argument);
  return *cb;
}

// As in tt-metal, a reservation or wait never wraps.
inline void require_contiguous(const cb_descriptor &cb, std::uint32_t position,
                               std::uint32_t pages) {
  require(pages != 0 && pages <= cb.page_count - position, blackhole::error_circular_buffer_wrap);
}

// Counts compare modulo 2^16, as in tt-metal.
inline std::uint32_t pages_filled(const cb_descriptor &cb) {
  return static_cast<std::uint16_t>(
      mmio::read(blackhole::stream_register(cb.stream, blackhole::stream_pages_pushed)) -
      mmio::read(blackhole::stream_register(cb.stream, blackhole::stream_pages_popped)));
}

inline void advance(std::uint32_t &position, const cb_descriptor &cb,
                    std::uint32_t counter_register, std::uint32_t pages) {
  // The other RISC acts on the pages once it sees the counter. A fence alone
  // does not order an L1 store before a store to another region, so read L1
  // back first (tt-isa-documentation BlackholeA0 MemoryOrdering.md).
  mmio::fence();
  mmio::read(cb.storage.base_address);
  mmio::fence();
  const auto address = blackhole::stream_register(cb.stream, counter_register);
  mmio::write(address, mmio::read(address) + pages);
  position = (position + pages) % cb.page_count;
}

inline std::uint32_t page_address(const cb_descriptor &cb, std::uint32_t position) {
  return cb.storage.base_address + position * cb.storage.page_bytes;
}
} // namespace
