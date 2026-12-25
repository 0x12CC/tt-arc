#pragma once

#include "../../include/arc/detail/abi.hpp"

#include <cstdint>

// What arc++, its plugin, and its link mode need to know about a
// Blackhole Tensix worker: the device target, the device passes, the capture
// schema, and where each RISC's image goes. The runtime and device code build
// on this through blackhole_abi.hpp; nothing here depends on them. Device code
// includes this header freestanding, so it holds only constants and plain
// types.
//
// Register addresses follow tt-metal's Blackhole headers under
// tt_metal/hw/inc/internal/tt-1xx/blackhole. Comments give the tt-metal name.
namespace arc::detail::blackhole {

// How arc++ labels the device bitcode it packages into host objects, and how
// its link mode recognizes it.
inline constexpr char offload_producer[] = "arc";
inline constexpr char offload_kind[] = "kernel-ir";

inline constexpr char profile[] = "blackhole";
inline constexpr char target_triple[] = "riscv32-unknown-elf";
inline constexpr char target_arch[] = "rv32im";
inline constexpr char target_abi[] = "ilp32";

// The manifest formats. The plugin and arc++ write a translation unit's
// kernel catalogue in catalogue_format. arc++ --arc-link reads it and writes
// each linked image's manifest in linked_image_format, which the runtime
// reads. Each kernel schema carries capture_abi as its abi_version, and an
// image manifest carries launch_abi and profile. The link mode and the
// runtime reject other values.
inline constexpr char catalogue_format[] = "arc-device-catalogue-v1";
inline constexpr char linked_image_format[] = "arc-linked-image-v1";
// 6: each capture field's wire offset is a multiple of its size, up to 4.
// 7: a circular buffer descriptor ends with its tile format (capture_format).
inline constexpr int capture_abi = 7;

using detail::kernel_kind;
using enum detail::kernel_kind;

// arc++ compiles a translation unit's device code once per pass, with the
// pass's macro defined. BRISC and NCRISC share the data-movement pass, so a
// data-movement kernel can run on either. Each TRISC has its own pass, which
// arc++ runs only when the translation unit has a compute kernel.
struct device_pass {
  const char *name;
  const char *macro;
  kernel_kind kind;
};
inline constexpr device_pass data_movement_pass{"data-movement", "ARC_COMPILING_DATA_MOVEMENT",
                                                kernel_data_movement};
inline constexpr device_pass trisc_passes[] = {
    {"trisc0", "ARC_COMPILING_TRISC_UNPACK", kernel_compute},
    {"trisc1", "ARC_COMPILING_TRISC_MATH", kernel_compute},
    {"trisc2", "ARC_COMPILING_TRISC_PACK", kernel_compute},
};

// What each packed capture field is. The plugin tags the fields of an
// accessor_descriptor, a circular_buffer_descriptor, and a
// semaphore_descriptor, and launch uses the tags to find and check them.
enum capture_tag : int {
  capture_scalar = -1,
  capture_base_address = 0,
  capture_page_bytes = 1,
  capture_bank_count = 2,
  capture_bank_table_address = 3,
  capture_page_count = 4,
  capture_stream = 5,
  capture_semaphore = 6,
  capture_format = 7,
};

// 8: each RISC also reports its status in its core's status summary.
// 9: the launch packet drops noc_issued.
inline constexpr std::uint32_t launch_abi = 9;
inline constexpr std::uint32_t max_capture_bytes = 1024;
// The alignment of the launch packet's captures. The plugin's entries load
// each capture field with the alignment its wire offset gets from this, so a
// word field is one load rather than four byte loads.
inline constexpr std::uint32_t capture_alignment = 16;
// sizeof(launch_packet), which blackhole_abi.hpp defines and checks against
// this. The linker script reserves it at the start of each image window.
inline constexpr std::uint32_t launch_packet_bytes = 1136;

// Each RISC's image window in worker L1.
inline constexpr std::uint32_t image_window_bytes = 0x8000;

// Each RISC's private local data memory, which holds its stack.
inline constexpr std::uint32_t local_memory_begin = 0xffb00000; // MEM_LOCAL_BASE

// One image window per RISC, so two RISCs running at once never share a launch
// packet, globals, or BSS. The windows follow one another from 0x10000, in
// `processors` order.
struct processor_layout {
  const char *name;
  const device_pass *pass;         // the pass whose device code this RISC runs
  std::uint32_t window;            // image origin; the launch packet starts here
  std::uint32_t icache_mask;       // this RISC's RISCV_IC_INVALIDATE bit, or 0
  std::uint32_t local_bytes;       // MEM_*_LOCAL_SIZE
  std::uint32_t reset_pc;          // RISCV_DEBUG_REG_*_RESET_PC, or 0 for BRISC
  std::uint32_t reset_pc_override; // RISCV_DEBUG_REG_*_RESET_PC_OVERRIDE
  std::uint32_t reset_pc_override_bit;
};
constexpr std::uint32_t image_window(std::uint32_t index) {
  return 0x10000 + index * image_window_bytes;
}
// BRISC starts at address 0, where launch writes a jump to the image.
inline constexpr processor_layout brisc{
    "brisc", &data_movement_pass, image_window(0), 0x1, 0x2000, 0, 0, 0};
// TENSIX_CFG_BASE, and so RISCV_IC_INVALIDATE, is unmapped for NCRISC, which
// stalls on a store to it. Leaving soft reset already invalidates its
// instruction cache (tt-isa-documentation SoftReset.md).
inline constexpr processor_layout ncrisc{"ncrisc", &data_movement_pass, image_window(1), 0x0,
                                         0x2000,   0xffb12238,          0xffb1223c,      0x1};
// The TRISCs in thread order: TRISC0 unpacks, TRISC1 does math, and TRISC2
// packs. Their reset PCs are consecutive registers, and they share one
// reset-PC override register, a bit each.
constexpr processor_layout trisc_layout(std::uint32_t thread) {
  return {trisc_passes[thread].name,
          &trisc_passes[thread],
          image_window(2 + thread),
          0x2u << thread,
          0x1000,
          0xffb12228 + 4 * thread,
          0xffb12234,
          0x1u << thread};
}
inline constexpr processor_layout trisc0 = trisc_layout(0), trisc1 = trisc_layout(1),
                                  trisc2 = trisc_layout(2);
inline constexpr processor_layout processors[] = {brisc, ncrisc, trisc0, trisc1, trisc2};

inline constexpr std::uint32_t icache_invalidate_register = 0xffef02e4; // RISCV_IC_INVALIDATE

} // namespace arc::detail::blackhole
