// Compute support: what each compute operation does on one TRISC. CMake builds
// this file once per TRISC with ARC_TRISC set to 0, 1, or 2, and the linker
// wrapper links each build into that TRISC's image. TRISC0 unpacks tiles from
// L1 into SrcA and SrcB, TRISC1 copies or combines them into DST and runs the
// SFPU, and TRISC2 packs DST into L1. Each operation does its own TRISC's part
// and nothing on the others.
//
// The instruction sequences follow tt-llk's Blackhole LLK for 32x32 tiles,
// unpacked from Float16_b or Bfp8_b and packed to Float16_b, with DST split
// into halves (DstSync::SyncHalf), and DST in 16-bit mode
// or, with is_fp32_dest_acc_en, in 32-bit mode. tt-llk programs MOPs for
// unpack, datacopy, eltwise binary, and pack; ARC issues the expanded
// instructions instead.

#include "blackhole_device.hpp"
#include "blackhole_tensix.hpp"

#include <cstdint>

#ifndef ARC_TRISC
#error "Build blackhole_compute.cpp with ARC_TRISC set to 0, 1, or 2"
#endif

namespace tensix = arc::detail::tensix;

namespace {
constexpr bool unpack = ARC_TRISC == 0;
constexpr bool math = ARC_TRISC == 1;
constexpr bool pack = ARC_TRISC == 2;

constexpr std::uint32_t faces_per_tile = 4;
constexpr std::uint32_t face_datums = 16 * 16;

void issue(std::uint32_t instruction) { mmio::write(tensix::instruction_fifo, instruction); }

// Returns once the Tensix coprocessor has no instruction from this thread in
// flight. A STALLWAIT or SEMWAIT latched at the Wait Gate does not count. The
// store orders earlier instruction pushes before the load. The AND consumes
// the load, so the TRISC waits for it, and no other PC-buffer load (such as a
// semaphore read) starts while it is pending, which can hang the TRISC
// (tt-isa-documentation ManualTTSync.md). tt-llk's tensix_sync does the same.
void tensix_sync() {
  auto *const reg = reinterpret_cast<volatile std::uint32_t *>(tensix::tensix_sync_register);
  std::uint32_t value = 0;
  asm volatile("sw %0, 0(%1)\n\tlw %0, 0(%1)\n\tand x0, x0, %0"
               : "+r"(value)
               : "r"(reg)
               : "memory");
}

void write_config(std::uint32_t index, std::uint32_t value) {
  mmio::write(tensix::config_register(index), value);
}

void write_config_pair(std::uint32_t index, std::uint32_t low, std::uint32_t high) {
  write_config(index, low);
  write_config(index + 1, high);
}

void write_gpr(std::uint32_t index, std::uint32_t value) {
  mmio::write(tensix::gpr_file + 4 * index, value);
}

std::uint32_t semaphore(std::uint32_t index) {
  return mmio::read(tensix::semaphore_register(index));
}

// The pages this TRISC has popped (unpack) or pushed (pack). The stream
// registers lag behind these, because Tensix updates them only once the
// unpacker or packer is done with the pages.
std::uint16_t cb_popped[arc::detail::max_circular_buffers];
std::uint16_t cb_pushed[arc::detail::max_circular_buffers];
// The streams whose count pack has read from the pushed register. Launch
// sets that register to the page count for a backed circular buffer that
// starts filled, so pack's count starts there, not at zero. Only the producer
// writes the register, so it still holds the launch value when pack first
// uses the stream.
std::uint64_t cb_pushed_loaded = 0;
// Tiles packed into the current reservation.
std::uint32_t cb_packed[arc::detail::max_circular_buffers];

// Which half of DST this TRISC's next tiles use. Math and pack each keep their
// own copy and flip it at commit and release.
std::uint32_t dest_half = 0;

// The SFPU's general registers in use, one bit each.
std::uint32_t sfpu_registers = 0;
constexpr std::uint32_t sfpu_register_count = 8;
// Whether math is inside arc::sfpu::for_each_face, which owns the DST row
// counter until it ends.
bool sfpu_in_faces = false;

constexpr auto float16_b = static_cast<std::uint32_t>(arc::data_format::float16_b);
constexpr auto bfp8_b = static_cast<std::uint32_t>(arc::data_format::bfp8_b);
constexpr std::uint32_t tile_bytes(std::uint32_t format) {
  return arc::tile_bytes(arc::data_format{format});
}

bool tiles_of(const cb_descriptor &cb, std::uint32_t format) {
  return cb.format == format && cb.storage.page_bytes == tile_bytes(format);
}

// The circular-buffer operations use no format and run for every tile, so
// they check only that a page is one tile in size.
const cb_descriptor &tile_sized_cb(const cb_descriptor *cb) {
  const auto &valid = checked(cb);
  require(valid.storage.page_bytes == tile_bytes(float16_b) ||
              valid.storage.page_bytes == tile_bytes(bfp8_b),
          blackhole::error_invalid_argument);
  return valid;
}

// The format of an init's operand, after checking that its pages are each
// one tile of a format compute can unpack. Out of line, because the math
// TRISC's image of a large kernel, such as the SmolLM2 decode step, fills its
// window when every init inlines the checks.
[[gnu::noinline]] std::uint32_t operand_format(const cb_descriptor *cb) {
  const auto &valid = checked(cb);
  require(tiles_of(valid, float16_b) || tiles_of(valid, bfp8_b), blackhole::error_invalid_argument);
  return valid.format;
}

// The formats the unpackers write into SrcA and SrcB, as
// compute_kernel_hw_startup and the last init set them. tt-metal's unpack
// destination format for a Float16_b or Bfp8_b input is the input format
// itself (get_single_unpack_dst_format), so each is also the L1 format of the
// operand unpacked into that source.
std::uint32_t srca_format = 0;
std::uint32_t srcb_format = 0;

// datum_size_in_bytes of the unpack destination format.
constexpr std::uint32_t source_datum_bytes(std::uint32_t format) {
  return format == float16_b ? 2 : 1;
}

// The register-side strides the unpackers step by (configure_unpack_AB): Z
// moves one face, Y one 16-datum row.
constexpr std::uint32_t source_z_stride(std::uint32_t format) {
  return face_datums * source_datum_bytes(format);
}
constexpr std::uint32_t source_y_stride(std::uint32_t format) {
  return 16 * source_datum_bytes(format);
}

// Unpack configuration registers (cfg_defines.h).
constexpr std::uint32_t unp0_y_stride = 56;    // UNP0_ADDR_CTRL_XY_REG_1, Ystride in bits 16-31
constexpr std::uint32_t unp0_z_stride = 57;    // UNP0_ADDR_CTRL_ZW_REG_1, Zstride in bits 0-15
constexpr std::uint32_t unp1_z_stride = 59;    // UNP1_ADDR_CTRL_ZW_REG_1
constexpr std::uint32_t unp0_tile_desc = 64;   // THCON_SEC0_REG0_TileDescriptor
constexpr std::uint32_t unp0_out_format = 72;  // THCON_SEC0_REG2_Out_data_format
constexpr std::uint32_t unp1_tile_desc = 112;  // THCON_SEC1_REG0_TileDescriptor
constexpr std::uint32_t unp1_out_format = 120; // THCON_SEC1_REG2_Out_data_format

} // namespace

// Whether DST holds 32-bit datums (tt-llk's is_fp32_dest_acc_en). Every TRISC
// keeps it, because every TRISC checks DST indices against it. When every
// compute_kernel_hw_startup in an image asks for the same mode,
// arc++ --arc-link starts the flag in that mode and LTO folds its reads to
// constants. Unmangled, so that the link mode can find it.
extern "C" bool arc_compute_dest_32bit = false;

namespace {
bool &dest_32bit = arc_compute_dest_32bit;

// Each half of DST holds this many tiles; a larger index would reach the half
// the other TRISC is using. In 32-bit mode each of a tile's 64 row addresses
// is a Dst32b row, two 16-bit rows of storage, so a half holds 4 tiles instead
// of 8 (get_dest_max_tiles). Row addresses do not change: Dst32b row 512 is
// the first row of the upper half (tt-isa-documentation Dst.md, Adj32).
std::uint32_t dest_tiles() {
  return (tensix::dest_half_rows >> tensix::dest_tile_rows_log2) >> (dest_32bit ? 1 : 0);
}
constexpr std::uint32_t sfpu_rows_per_face = 8;
constexpr std::uint32_t sfpu_rows_per_tile = faces_per_tile * sfpu_rows_per_face;

// The format SFPLOAD and SFPSTORE use for DST's datums
// (GetSfpLoadStoreInstrMod for Float16_b). In 32-bit mode a store keeps all
// of the LReg's float32 value; in 16-bit mode it truncates it to bfloat16.
std::uint32_t sfpu_format() {
  return dest_32bit ? tensix::sfpu_format_fp32 : tensix::sfpu_format_fp16b;
}

// SFPU operands. An instruction writes only LREG0 to LREG7, and reads those
// and the constant registers LREG8 to LREG11. Checking keeps a bad number,
// such as a moved-from vfloat's, from being encoded into another field.
constexpr std::uint32_t sfpu_readable_registers = 12;

// The unpacker and packer take an L1 address in 16-byte words, less one.
std::uint32_t tile_address(const cb_descriptor &cb, std::uint32_t page) {
  return (page_address(cb, page) >> 4) - 1;
}

// The address of the received tile `tile` past the front of `cb`, from the
// unpack TRISC. require_init has already checked the format and page size.
// Always inline: as a call, it cost matmul_tiles about 30 ns per tile.
[[gnu::always_inline]] std::uint32_t front_tile_address(const cb_descriptor *cb,
                                                        std::uint32_t tile) {
  const auto &valid = checked(cb);
  const auto front = cb_front[valid.stream];
  require_contiguous(valid, front, tile + 1);
  return tile_address(valid, front + tile);
}

std::uint16_t &pushed_count(std::uint32_t stream) {
  if ((cb_pushed_loaded >> stream & 1) == 0) {
    cb_pushed[stream] = static_cast<std::uint16_t>(
        mmio::read(blackhole::stream_register(stream, blackhole::stream_pages_pushed)));
    cb_pushed_loaded |= std::uint64_t{1} << stream;
  }
  return cb_pushed[stream];
}

// The operations the last init prepared the unpacker and math engine for.
// Add and subtract program the same state.
enum init_kind : std::uint32_t {
  init_none,
  init_copy,
  init_add_subtract,
  init_multiply,
  init_matmul,
};

// The last init: its init_kind in bits 0-7, and the streams of the circular
// buffers it unpacks into SrcA and SrcB in bits 8-15 and 16-23. Launch gives
// each circular buffer its own stream, so an operand with the init's stream
// is the buffer that the init's operand_format accepted. One word, so that a
// tile operation checks its init and its operands with one load: globals live
// in L1, and a separate load of the streams cost matmul_tiles 5 ns per tile.
std::uint32_t current_init = init_none;
constexpr std::uint32_t no_stream = arc::detail::max_circular_buffers;

constexpr std::uint32_t init_state(init_kind kind, std::uint32_t srca_stream,
                                   std::uint32_t srcb_stream) {
  return kind | srca_stream << 8 | srcb_stream << 16;
}

init_kind binary_init_kind(std::uint32_t operation) {
  return operation == arc::detail::binary_multiply ? init_multiply : init_add_subtract;
}

// Checks a tile operation's init and its operands unpacked into SrcA and
// SrcB, where a null `srcb` is none. Unpack and math check both, so they stop
// at the same operation: if unpack alone stopped, math's queued FPU
// instructions would wait for sources forever and hang the core's Tensix
// until a reset. Pack checks only the init: when the others stop at an
// operand, it spins on the TRISC in tile_regs_wait before it queues anything,
// so the reset after the failed launch clears it. Operands from the init's
// own circular buffers cost one comparison, and the call is inlined, because
// the tile operations run for every tile. An operand from another circular
// buffer must have the init's format and pages of one tile of it.
[[gnu::always_inline]] void require_init(init_kind kind, const cb_descriptor *srca,
                                         const cb_descriptor *srcb) {
  const auto state = current_init;
  if (pack) {
    require((state & 0xff) == kind, blackhole::error_missing_init);
    return;
  }
  const auto b = srcb != nullptr ? srcb->stream : no_stream;
  if (state != init_state(kind, srca->stream, b)) [[unlikely]] {
    require((state & 0xff) == kind, blackhole::error_missing_init);
    if (srca->stream != (state >> 8 & 0xff)) {
      require(tiles_of(*srca, srca_format), blackhole::error_missing_init);
    }
    if (b != (state >> 16 & 0xff)) {
      require(tiles_of(*srcb, srcb_format), blackhole::error_missing_init);
    }
  }
}

// The SFPU operation whose constants are in LREG12 and LREG13. Tracked apart
// from current_init: the FPU inits never write those registers and vfloats
// cannot reach them, so copy_init and exp_tile_init stay in effect together.
enum sfpu_init_kind : std::uint32_t {
  sfpu_init_none,
  sfpu_init_exp,
};
sfpu_init_kind current_sfpu_init = sfpu_init_none;

// Points unpacker 0 at `srca_address` and, if `to_srcb`, unpacker 1 at
// `srcb_address`. Unpack uses one configuration context, so it waits for the
// previous unpack to release it.
[[gnu::always_inline]] void set_unpack_addresses(std::uint32_t srca_address, bool to_srcb,
                                                 std::uint32_t srcb_address) {
  while (semaphore(tensix::semaphore_unpack_sync) != 0) {
  }
  write_config(76, srca_address); // THCON_SEC0_REG3_Base_address
  if (to_srcb) {
    write_config(124, srcb_address); // THCON_SEC1_REG3_Base_address
  }
  mmio::write(tensix::semaphore_register(tensix::semaphore_unpack_sync), 0); // post
  issue(tensix::stallwait(tensix::stall_unpack, tensix::wait_trisc_cfg));
}

// Unpacks the tile at `srca_address` into SrcA and, if `to_srcb`, the tile at
// `srcb_address` into SrcB (_llk_unpack_A_ and _llk_unpack_AB_). Otherwise
// each face zeroes SrcB and marks it valid, so math's SETRWC can release both
// banks.
void unpack_tiles(std::uint32_t srca_address, bool to_srcb, std::uint32_t srcb_address) {
  issue(tensix::setadczw(3, 0b1111));
  set_unpack_addresses(srca_address, to_srcb, srcb_address);
  for (std::uint32_t face = 0; face < faces_per_tile; ++face) {
    issue(tensix::unpacr(tensix::src_a, tensix::unpack_advance_z));
    issue(to_srcb ? tensix::unpacr(tensix::src_b, tensix::unpack_advance_z)
                  : tensix::unpacr_nop_srcb_zero_valid());
  }
  issue(tensix::semget(tensix::semaphore_unpack_sync));
}

// Unpacks the in0 tile at `in0_address` into SrcB and the in1 tile at
// `in1_address` into SrcA, one whole tile per UNPACR (_llk_unpack_AB_matmul_
// with its MOP expanded). Matmul reads in0 from SrcB and in1 from SrcA.
void unpack_matmul_tiles(std::uint32_t in0_address, std::uint32_t in1_address) {
  set_unpack_addresses(in1_address, true, in0_address);
  issue(tensix::unpacr(tensix::src_b, tensix::unpack_hold_z));
  issue(tensix::unpacr(tensix::src_a, tensix::unpack_hold_z));
  issue(tensix::semget(tensix::semaphore_unpack_sync));
}

// Sets the formats unpacker 0 writes into SrcA and unpacker 1 into SrcB, for
// L1 tiles in the same formats (_llk_unpack_reconfig_data_format_srca_impl_
// and _srcb_impl_, which tt-metal's reconfig_data_format calls when a format
// changes). Each changes the tile descriptor's input format, the output
// format, and the register-side strides, once the unpacker has finished with
// the previous tiles. Math needs no change: on Blackhole the FPU takes each
// source bank's format from the unpacker (_llk_math_reconfig_data_format_
// only re-derives the integer-math and zero-flag bits, which neither format
// changes).
void reconfigure_unpacker(std::uint32_t wait, std::uint32_t tile_desc, std::uint32_t out_format,
                          std::uint32_t z_stride, std::uint32_t format) {
  issue(tensix::stallwait(tensix::stall_cfg, wait));
  issue(tensix::rmwcib(0, 0x0f, format, tile_desc));
  issue(tensix::rmwcib(0, 0x0f, format, out_format));
  issue(tensix::rmwcib(0, 0xff, source_z_stride(format) & 0xff, z_stride));
  issue(tensix::rmwcib(1, 0xff, source_z_stride(format) >> 8, z_stride));
}

void unpack_reconfigure(std::uint32_t srca, std::uint32_t srcb) {
  if (srca != srca_format) {
    reconfigure_unpacker(tensix::wait_unpack0, unp0_tile_desc, unp0_out_format, unp0_z_stride,
                         srca);
    issue(tensix::rmwcib(2, 0xff, source_y_stride(srca), unp0_y_stride));
  }
  if (srcb != srcb_format) {
    reconfigure_unpacker(tensix::wait_unpack1, unp1_tile_desc, unp1_out_format, unp1_z_stride,
                         srcb);
  }
}

// Records an init after checking its operands, and on unpack reprograms the
// unpackers for their formats. A null `srcb` keeps SrcB's format.
void set_init(init_kind kind, const cb_descriptor *srca, const cb_descriptor *srcb) {
  const auto a = operand_format(srca);
  const auto b = srcb != nullptr ? operand_format(srcb) : srcb_format;
  if (unpack) {
    unpack_reconfigure(a, b);
  }
  srca_format = a;
  srcb_format = b;
  current_init = init_state(kind, srca->stream, srcb != nullptr ? srcb->stream : no_stream);
}

// Points math's DST writes at tile `dst` of the current half
// (set_dst_write_addr).
void set_dest_tile(std::uint32_t dst) {
  const auto row = dest_half * tensix::dest_half_rows + (dst << tensix::dest_tile_rows_log2);
  issue(tensix::setc16(1, row)); // DEST_TARGET_REG_CFG_MATH_Offset
}

// Sets math address modifier `index`: how an FPU instruction that names it
// moves the SrcA and SrcB row counters (`sources`, SrcB in the high byte) and
// the DST row counter and fidelity phase (`dest`), as tt-llk's addr_mod_t
// encodes them.
void set_addr_mod(std::uint32_t index, std::uint32_t sources, std::uint32_t dest) {
  issue(tensix::setc16(12 + index, sources)); // ADDR_MOD_AB_SEC<index>
  issue(tensix::setc16(28 + index, dest));    // ADDR_MOD_DST_SEC<index>
  issue(tensix::setc16(47 + index, 0));       // ADDR_MOD_BIAS_SEC<index>
}

// The end of each math init: allow releasing SrcA (CLR_DVALID_SrcA_Disable =
// 0), return every counter to 0, and set Zero_Flag_disabled_src. As tt-llk
// copies, copy keeps SrcA datums whose low 8 bits are 0; the other inits flush
// denormal sources, which copy_init stopped.
void finish_math_init(bool keep_denormals) {
  issue(tensix::setc16(7, 0));
  issue(tensix::setrwc(0, 0, 0, tensix::rwc_set_abd_f));
  issue(tensix::stallwait(tensix::stall_cfg, tensix::wait_math | tensix::wait_sfpu));
  issue(tensix::rmwcib(0, 0x01, keep_denormals ? 0x01 : 0, 2));
}

// The fidelity phases mul_tiles runs (MathFidelity::HiFi4).
constexpr std::uint32_t multiply_phases = 4;

// The fidelity phases matmul_tiles runs, as matmul_init set them. It starts at
// HiFi4's 4, so in an image whose every matmul_init asks for HiFi4, LTO sees
// that it never changes and matmul_tiles keeps a constant phase count.
std::uint32_t matmul_phases = 4;

void set_packer_strides() {
  issue(tensix::setdmareg(0x0000, 56)); // GPR 28: X stride 0, Y stride 32
  issue(tensix::setdmareg(0x0020, 57));
  issue(tensix::setdmareg(0x0200, 58)); // GPR 29: Z stride 512, W stride 2048
  issue(tensix::setdmareg(0x0800, 59));
  issue(tensix::stallwait(tensix::stall_cfg, tensix::wait_thcon));
  issue(tensix::wrcfg(28, 12)); // PCK0_ADDR_CTRL_XY_REG_0
  issue(tensix::wrcfg(29, 13)); // PCK0_ADDR_CTRL_ZW_REG_0
  issue(tensix::nop());
  issue(tensix::nop());
}

void boot_unpack() {
  mmio::write(tensix::debug_feature_disable, 0);
  issue(tensix::zerosrc(1, 3));
  // A launch that stopped mid-unpack can leave the semaphore raised.
  issue(tensix::seminit(2, 0, tensix::semaphore_unpack_sync));
  tensix_sync();
}

// Resets the Tensix state the kernel depends on, whatever ran on the core
// before.
void boot_math() {
  mmio::write(tensix::dest_clock_gating, 0);
  issue(tensix::sfpencc(3, 10)); // enable every SFPU lane
  issue(tensix::nop());
  // Clear the SFPU lane configuration (row masks, DST column exchange, and
  // the like), as every tt-llk SFPU init does (_init_sfpu_config_reg). No ARC
  // operation changes it, so boot is the only place that needs to.
  issue(tensix::sfpconfig(0, 15, 1));
  issue(tensix::sfploadi(0, tensix::sfploadi_bfloat16, 0xbf80)); // LREG11 = -1.0
  issue(tensix::sfpconfig(0, tensix::sfpu_lreg_minus_one, 0));
  // Every math operation leaves the DST counter at 0, and the SFPU row
  // addresses rely on it. A launch that failed mid-operation may not have.
  issue(tensix::setrwc(0, 0, 0, tensix::rwc_set_abd_f));
  set_addr_mod(1, 0, 0); // no increment, then clear DST
  issue(tensix::zeroacc(3, 0, 1, 0));
  issue(tensix::seminit(2, 0, tensix::semaphore_math_pack));
  tensix_sync();
}

// Unpack and pack wait for math's setup, which clears DST and the semaphore
// they wait on. Math marks its launch running once its setup is done.
void wait_for_math() {
  const auto status = blackhole::trisc1.window + blackhole::launch_status_offset;
  for (;;) {
    mmio::fence();
    if (mmio::read(status) != blackhole::launch_pending) {
      return;
    }
  }
}
} // namespace

extern "C" void arc_device_boot() {
  const auto &kernel = launched_kernel();
  // tt-llk writes the low halves of some GPRs and reads all 32 bits.
  for (std::uint32_t index = 0; index < tensix::gpr_count; ++index) {
    write_gpr(index, 0);
  }
  mmio::read(tensix::gpr_file + 4 * (tensix::gpr_count - 1));
  if (unpack) {
    boot_unpack();
  }
  if (math) {
    boot_math();
  }
  mmio::set_status(blackhole::launch_running);
  if (!math) {
    wait_for_math();
  }
  kernel.entry(arc_launch.captures);
  // Report completion only after the last instruction, such as a pack or a
  // counter update, has finished.
  tensix_sync();
  mmio::set_status(blackhole::launch_complete);
}

// compute_kernel_hw_startup (tt-llk _llk_unpack_hw_configure_,
// _llk_math_pack_sync_init_, _llk_math_hw_configure_, _llk_pack_hw_configure_,
// _llk_pack_init_, and _llk_pack_dest_init_). `accumulation` is
// is_fp32_dest_acc_en. It changes only the math and pack configuration: the
// unpackers still write Float16_b or Bfp8_b sources, and the packer still
// reads Float16_b, as tt-metal's pack source format for a Float16_b output
// with fp32_dest_acc_en.
extern "C" void arc_compute_hw_startup(const cb_descriptor *srca, const cb_descriptor *srcb,
                                       const cb_descriptor *out, std::uint32_t accumulation) {
  const auto a = operand_format(srca);
  const auto b = operand_format(srcb);
  require(tiles_of(checked(out), float16_b), blackhole::error_invalid_argument);
  constexpr auto float32 = static_cast<std::uint32_t>(arc::dst_accumulation::float32);
  require(accumulation <= float32, blackhole::error_invalid_argument);
  dest_32bit = accumulation == float32;
  srca_format = a;
  srcb_format = b;
  if (unpack) {
    while (semaphore(tensix::semaphore_unpack_sync) != 0) {
    }
    issue(tensix::setadcxy(3, 0b1011));
    issue(tensix::setadczw(3, 0b1111));
    write_config(unp0_z_stride, source_z_stride(a)); // one face
    write_config(unp1_z_stride, source_z_stride(b));
    issue(tensix::rmwcib(2, 0xff, source_y_stride(a), unp0_y_stride)); // one row
    issue(tensix::rmwcib(3, 0xff, 0x00, unp0_y_stride));
    issue(tensix::rmwcib(0, 0x07, 0, 1)); // signed sources, no stochastic rounding
    issue(tensix::rmwcib(1, 0x80, 0, 1));
    issue(tensix::rmwcib(2, 0x01, 0, 1));
    issue(tensix::rmwcib(2, 0x40, 0, 71)); // no 4-bit exponents
    issue(tensix::rmwcib(2, 0x40, 0, 119));
    // Tile descriptors: input format, uncompressed, 4 faces, and for
    // unpacker 1 a 256-datum face.
    write_config_pair(unp0_tile_desc, 0x00000010 | a, 0x00040001);
    write_config_pair(unp1_tile_desc, 0x01000010 | b, 0x00040001);
    // Output formats, the same as the input (throttle mode 2).
    write_config_pair(unp0_out_format, 0x00000020 | a, 0x000f000f);
    write_config_pair(unp1_out_format, 0x00000020 | b, 0x000f000f);
    write_config(84, 0x00400040); // source register addresses
    write_config(86, 0x01000100); // 256 datums per face
    // Face dimensions, 16x16 down to 1x16.
    for (std::uint32_t row = 0; row < 5; ++row) {
      write_gpr(40 + row, 0x01000100 >> row);
    }
    mmio::read(tensix::gpr_file + 4 * 44);
    issue(tensix::setc16(5, 4)); // SRCA_SET_Base
    write_config(50, 0x00000100);
    issue(tensix::setc16(41, 0)); // unpack configuration context 0
  }
  if (math) {
    tensix_sync();
    dest_half = 0;
    issue(tensix::setc16(1, 0)); // DEST_TARGET_REG_CFG_MATH_Offset
    issue(tensix::stallwait(tensix::stall_cfg, tensix::wait_math | tensix::wait_sfpu));
    issue(tensix::rmwcib(0, 0x08, 0, 220)); // ZEROACC picks a half by index
    issue(tensix::rmwcib(3, 0x80, 0, 1));   // no INT8 math
    // ALU_ACC_CTRL_Fp32_enabled: the FPU writes and accumulates float32 in
    // Dst32b rows. ALU_ACC_CTRL_SFPU_Fp32_enabled: the same for the SFPU's
    // default format, which ARC does not use but sets as tt-llk does.
    issue(tensix::rmwcib(3, 0x20, dest_32bit ? 0x20 : 0, 1));
    issue(tensix::rmwcib(3, 0x40, dest_32bit ? 0x40 : 0, 1));
    issue(tensix::rmwcib(0, 0xff, 0, 0)); // source formats from the unpacker
    issue(tensix::rmwcib(1, 0x03, 0, 0));
    issue(tensix::stallwait(tensix::stall_cfg, tensix::wait_math | tensix::wait_sfpu));
    issue(tensix::rmwcib(0, 0x01, 0, 2));
    // The SFPU loads and stores through ADDR_MOD_7 and must not advance.
    set_addr_mod(7, 0, 0);
  }
  if (pack) {
    set_packer_strides();
    issue(tensix::rmwcib(2, 0x80, 0, 71));   // no 4-bit exponents
    issue(tensix::rmwcib(3, 0x1e, 0x0a, 1)); // DST holds Float16_b
    issue(tensix::rmwcib(1, 0x7c, 0, 0));
    issue(tensix::rmwcib(0, 0xfc, 0, 2)); // no ReLU
    issue(tensix::rmwcib(1, 0xff, 0, 2));
    issue(tensix::rmwcib(2, 0x3f, 0, 2));
    issue(tensix::rmwcib(2, 0x10, 0, 71)); // no exponent threshold
    issue(tensix::rmwcib(3, 0xff, 0, 71));
    write_config(68, 0x00040000);
    write_config(70, 0x00000551); // Float16_b in and out, uncompressed
    issue(tensix::stallwait(tensix::stall_cfg, tensix::wait_pack));
    issue(tensix::rmwcib(2, 0x08, 0, 71)); // no L1 accumulation
    // PCK_DEST_RD_CTRL: read DST as Dst32b datums in 32-bit mode
    // (Read_32b_data). The packer then rounds each float32 to its Float16_b
    // input format, to nearest with ties away from zero (tt-isa-documentation
    // Packers/FormatConversion.md, RoundExp8).
    write_config(18, dest_32bit ? 1 : 0);
    write_gpr(52, 0x00040000);
    mmio::read(tensix::gpr_file + 4 * 52);
    write_config(28, 0x00000100);
    write_config(24, 0x0000ffff);
    write_config(20, 0);
    write_gpr(16, 128);
    write_gpr(17, 0);
    write_gpr(18, 0);
    write_gpr(19, 0);
    mmio::read(tensix::gpr_file + 4 * 19);
    issue(tensix::setc16(37, 0x0104)); // pack ADDR_MOD_0: next 4 rows
    issue(tensix::setc16(38, 0x2820)); // pack ADDR_MOD_1: clear
    issue(tensix::setc16(39, 0x1120)); // pack ADDR_MOD_2: next face
    set_packer_strides();
    issue(tensix::setadcxx(4, 15, 0));
    tensix_sync();
    dest_half = 0;
    issue(tensix::stallwait(tensix::stall_tdma | tensix::stall_thcon, tensix::wait_pack));
    issue(tensix::setdmareg(0, 8));                       // GPR 4: DST half 0
    issue(tensix::setdmareg(tensix::dest_half_rows, 16)); // GPR 8: DST half 1
    issue(tensix::stallwait(tensix::stall_cfg, tensix::wait_thcon));
    issue(tensix::wrcfg(4, 180)); // DEST_TARGET_REG_CFG_PACK_SEC0_Offset
    issue(tensix::dmanop());
    issue(tensix::dmanop());
    issue(tensix::setadcxy(4, 0b1011));
    issue(tensix::setadczw(4, 0b1111));
  }
}

// copy_init (_llk_unpack_A_init_ and _llk_math_eltwise_unary_datacopy_init_).
extern "C" void arc_compute_copy_init(const cb_descriptor *cb) {
  // Copy unpacks no tile into SrcB, so its format stays.
  set_init(init_copy, cb, nullptr);
  if (unpack) {
    issue(tensix::rmwcib(1, 0x01, 0, 72)); // no transpose
    issue(tensix::setadcxx(1, 255, 0));    // 256 datums per face
  }
  if (math) {
    set_addr_mod(2, 8, 8); // next 8 SrcA and DST rows
    finish_math_init(true);
  }
}

// copy_tile (_llk_unpack_A_ and _llk_math_eltwise_unary_datacopy_). With
// 32-bit DST, MOVA2D would move only 16 bits of each datum, so tt-llk's
// eltwise_unary_configure_mop adds SrcA to the zeroed SrcB with ELWADD
// instead, which writes float32.
extern "C" void arc_compute_copy_tile(const cb_descriptor *cb, std::uint32_t tile,
                                      std::uint32_t dst) {
  require(dst < dest_tiles(), blackhole::error_dst_out_of_range);
  require_init(init_copy, cb, nullptr);
  if (unpack) {
    unpack_tiles(front_tile_address(cb, tile), false, 0);
  }
  if (math) {
    set_dest_tile(dst);
    const auto move = dest_32bit ? tensix::elwadd(0, 2) : tensix::mova2d(2, 2);
    for (std::uint32_t face = 0; face < faces_per_tile; ++face) {
      issue(move);
      issue(move);
      issue(tensix::setrwc(tensix::rwc_clear_ab, 0, 0, tensix::rwc_set_ab));
    }
    issue(tensix::setrwc(0, 0, 0, tensix::rwc_set_d));
  }
}

// add_init, sub_init, and mul_init (_llk_unpack_AB_init_ and
// _llk_math_eltwise_binary_init_, without broadcast). Add and subtract run at
// LoFi, as tt-llk forces for them; multiply runs the four HiFi4 phases.
extern "C" void arc_compute_binary_init(std::uint32_t operation, const cb_descriptor *in0,
                                        const cb_descriptor *in1) {
  require(operation <= arc::detail::binary_multiply, blackhole::error_invalid_argument);
  set_init(binary_init_kind(operation), in0, in1);
  if (unpack) {
    issue(tensix::rmwcib(1, 0x01, 0, 72)); // no transpose
    issue(tensix::setadcxx(3, 255, 0));    // 256 datums per face, both unpackers
  }
  if (math) {
    const bool high_fidelity = operation == arc::detail::binary_multiply;
    set_addr_mod(0, 0x0808, 0x0008); // next 8 SrcA, SrcB, and DST rows
    set_addr_mod(1, 0, 0);           // no change
    // Back to the face's first rows for the next fidelity phase.
    set_addr_mod(2, 0x8080, high_fidelity ? 0x2400 : 0x0400);
    // On to the next face, from the first fidelity phase.
    set_addr_mod(3, 0x8080, 0x9008);
    finish_math_init(false);
  }
}

// add_tiles, sub_tiles, and mul_tiles (_llk_unpack_AB_ and
// _llk_math_eltwise_binary_). Each FPU instruction combines 8 rows of SrcA
// and SrcB into DST.
extern "C" void arc_compute_binary_tiles(std::uint32_t operation, const cb_descriptor *in0,
                                         const cb_descriptor *in1, std::uint32_t tile0,
                                         std::uint32_t tile1, std::uint32_t dst) {
  require(operation <= arc::detail::binary_multiply, blackhole::error_invalid_argument);
  require(dst < dest_tiles(), blackhole::error_dst_out_of_range);
  require_init(binary_init_kind(operation), in0, in1);
  if (unpack) {
    unpack_tiles(front_tile_address(in0, tile0), true, front_tile_address(in1, tile1));
  }
  if (math) {
    set_dest_tile(dst);
    for (std::uint32_t face = 0; face < faces_per_tile; ++face) {
      if (operation == arc::detail::binary_multiply) {
        // Each phase multiplies the face's 16 rows, then rewinds to them. The
        // last phase releases the sources and moves on to the next face.
        for (std::uint32_t phase = 0; phase < multiply_phases; ++phase) {
          issue(tensix::elwmul(0, 0));
          issue(phase + 1 < multiply_phases ? tensix::elwmul(0, 2)
                                            : tensix::elwmul(tensix::rwc_clear_ab, 3));
        }
      } else {
        const auto instruction =
            operation == arc::detail::binary_add ? tensix::elwadd(0, 0) : tensix::elwsub(0, 0);
        issue(instruction);
        issue(instruction);
        issue(tensix::setrwc(tensix::rwc_clear_ab, tensix::rwc_cr_ab, 0, tensix::rwc_set_ab));
      }
    }
    issue(tensix::setrwc(0, 0, 0, tensix::rwc_set_d));
  }
}

// matmul_init (_llk_unpack_AB_matmul_init_ and _llk_math_matmul_init_ for
// HiFi4 and 32x32 tiles, without transpose). The unpackers move a whole tile
// per UNPACR. The address modifiers step MVMUL through the face pairs that
// matmul_tiles lists.
// `fidelity` is a math_fidelity. tt-llk's matmul runs math_fidelity & 7
// phases, at least one (get_math_num_fidelity_phases, _llk_math_matmul_).
extern "C" void arc_compute_matmul_init(const cb_descriptor *in0, const cb_descriptor *in1,
                                        std::uint32_t fidelity) {
  require(fidelity == 0 || (fidelity >= 2 && fidelity <= multiply_phases),
          blackhole::error_invalid_argument);
  set_init(init_matmul, in1, in0);
  matmul_phases = fidelity == 0 ? 1 : fidelity;
  if (unpack) {
    issue(tensix::rmwcib(1, 0x01, 0, 72)); // no transpose
    issue(tensix::setadczw(3, 0b1111));
    issue(tensix::setadcxx(1, 1023, 0)); // 1024 datums: four faces
    issue(tensix::setadcxx(2, 1023, 0));
  }
  if (math) {
    // A source field with 0x40 (0x400 for DST) sets the counter to its carry
    // register plus the increment and saves the result there. 0x80 (0x800)
    // clears both. 0x2000 in DST moves to the next fidelity phase.
    set_addr_mod(0, 0x0800, 0x0008); // next 8 rows of SrcB and DST
    set_addr_mod(5, 0xc0c0, 0x2c00); // end of a phase: rows 0, next phase
    set_addr_mod(1, 0x4010, 0x0008); // next SrcA face, SrcB back to its face
    set_addr_mod(2, 0x6040, 0x0008); // SrcA back to its face, SrcB 2 faces on
    set_addr_mod(4, 0x7060, 0x0400); // SrcA 2 faces on, SrcB face 1, DST face 0
    // The SETRWCs at the end of matmul_tiles release both sources; the MVMULs
    // release neither.
    finish_math_init(false);
  }
}

// matmul_tiles (_llk_unpack_AB_matmul_ and _llk_math_matmul_ with the replay
// buffer and MOP expanded). Each MVMUL multiplies 8 rows of an in0 face (in
// SrcB) by a 16x16 in1 face (in SrcA). In SrcB x SrcA face order, the 16
// MVMULs of a phase compute
//   DST face 0 = B0 A0 + B1 A2, face 1 = B0 A1 + B1 A3,
//   DST face 2 = B2 A0 + B3 A2, face 3 = B2 A1 + B3 A3,
// and each fidelity phase adds the next part of the products' significands.
extern "C" void arc_compute_matmul_tiles(const cb_descriptor *in0, const cb_descriptor *in1,
                                         std::uint32_t tile0, std::uint32_t tile1,
                                         std::uint32_t dst) {
  require(dst < dest_tiles(), blackhole::error_dst_out_of_range);
  require_init(init_matmul, in1, in0);
  if (unpack) {
    unpack_matmul_tiles(front_tile_address(in0, tile0), front_tile_address(in1, tile1));
  }
  if (math) {
    // The address modifier of each MVMUL in a phase (llk_math_matmul.h).
    constexpr std::uint8_t addr_mods[] = {0, 1, 0, 2, 0, 1, 0, 4, 0, 1, 0, 2, 0, 1, 0, 5};
    // Workaround for ttsim v1.11.5: keep the math TRISC at most one tile ahead
    // of its Tensix thread. A tile's 66 instructions wait behind its first MVMUL
    // until unpack delivers the sources, and several tiles overflow ttsim's
    // instruction FIFO, which fails instead of stalling the TRISC as hardware
    // does.
    tensix_sync();
    set_dest_tile(dst);
    // The last MVMUL of each phase moves to the next phase, and the SETRWCs
    // below return to the first, however many phases ran.
    for (std::uint32_t phase = 0; phase < matmul_phases; ++phase) {
      for (const auto addr_mod : addr_mods) {
        issue(tensix::mvmul(0, addr_mod));
      }
    }
    issue(tensix::setrwc(tensix::rwc_clear_a, 0, 0, tensix::rwc_set_abd_f));
    issue(tensix::setrwc(tensix::rwc_clear_b, 0, 0, tensix::rwc_set_abd_f));
  }
}

// tile_regs_* (_llk_math_wait_for_dest_available_, _llk_math_dest_section_done_,
// _llk_packer_wait_for_math_done_, and _llk_pack_dest_section_done_). The
// MATH_PACK semaphore counts the DST halves that math has filled and pack has
// not drained.
extern "C" void arc_compute_tile_regs_acquire() {
  if (math) {
    // Workaround for ttsim v1.11.5: keep the math TRISC at most one DST
    // section ahead of its Tensix thread. On hardware a store to a full
    // instruction FIFO stalls the TRISC, but ttsim fails instead, and math
    // that waits on slow data movement lets the TRISC fill the FIFO.
    tensix_sync();
    issue(tensix::semwait(tensix::stall_math | tensix::stall_sfpu | tensix::stall_sync,
                          tensix::semaphore_math_pack, tensix::stall_on_max));
  }
}

extern "C" void arc_compute_tile_regs_commit() {
  if (math) {
    issue(tensix::stallwait(tensix::stall_sync, tensix::wait_math | tensix::wait_sfpu));
    issue(tensix::sempost(tensix::semaphore_math_pack));
    dest_half ^= 1;
    issue(tensix::stallwait(tensix::stall_cfg, tensix::wait_math | tensix::wait_sfpu));
    issue(tensix::setc16(1, dest_half * tensix::dest_half_rows));
  }
}

extern "C" void arc_compute_tile_regs_wait() {
  if (pack) {
    // Workaround for ttsim v1.11.5: queue no pack until math has filled this
    // half. ttsim fails when packs waiting on slow matmuls fill the
    // instruction FIFO, where hardware would stall the TRISC. tensix_sync
    // first lets this thread's last SEMGET take effect, so the count is
    // current.
    tensix_sync();
    while (semaphore(tensix::semaphore_math_pack) == 0) {
    }
    issue(tensix::semwait(tensix::stall_tdma | tensix::stall_sync, tensix::semaphore_math_pack,
                          tensix::stall_on_zero));
  }
}

extern "C" void arc_compute_tile_regs_release() {
  if (pack) {
    issue(tensix::stallwait(tensix::stall_math, tensix::wait_pack));
    issue(tensix::zeroacc(2, dest_32bit ? 1 : 0, 1, dest_half)); // clear the drained half
    issue(tensix::semget(tensix::semaphore_math_pack));
    dest_half ^= 1;
    issue(tensix::wrcfg(dest_half ? 8 : 4, 180));
    issue(tensix::dmanop());
    issue(tensix::dmanop());
  }
}

// pack_tile (_llk_pack_). Each PACR packs 4 rows of a face.
extern "C" void arc_compute_pack_tile(std::uint32_t dst, const cb_descriptor *cb) {
  require(dst < dest_tiles(), blackhole::error_dst_out_of_range);
  // The packer writes Float16_b only. Every TRISC checks this, so math stops
  // at the same pack_tile as pack rather than wait forever on a packer that
  // stopped.
  require(cb->format == float16_b, blackhole::error_invalid_argument);
  if (pack) {
    const auto &valid = checked(cb);
    require(valid.storage.page_bytes == tile_bytes(float16_b), blackhole::error_invalid_argument);
    const auto back = cb_back[valid.stream];
    auto &packed = cb_packed[valid.stream];
    require_contiguous(valid, back, packed + 1);
    const auto address = tile_address(valid, back + packed);
    ++packed;
    issue(tensix::setadc(4, 0, 3, dst)); // DST tile
    issue(tensix::setdmareg(address & 0xffff, 24));
    issue(tensix::setdmareg(((1u << 31) | address) >> 16, 25));
    issue(tensix::stallwait(tensix::stall_cfg, tensix::wait_thcon));
    issue(tensix::wrcfg(12, 69)); // THCON_SEC0_REG1_L1_Dest_addr
    issue(tensix::setdmareg(address >> 16, 25));
    issue(tensix::dmanop());
    for (std::uint32_t face = 0; face < faces_per_tile; ++face) {
      issue(tensix::pacr(0, 0));
      issue(tensix::pacr(0, 0));
      issue(tensix::pacr(0, 0));
      issue(face + 1 < faces_per_tile ? tensix::pacr(2, 0) : tensix::pacr(1, 1));
    }
    issue(tensix::setadczw(4, 0b0101));
  }
}

// Circular buffers on the TRISCs. Unpack consumes and pack produces, and math
// touches neither. Each counter update goes through Tensix, after a STALLWAIT,
// so the other side sees the update only once the unpacker has read the pages
// or the packer has written them.
namespace {
// Stores `count` to the stream's `counter` register once the unpacker or
// packer (`wait`) is done with the pages.
[[gnu::always_inline]] void post_count(const cb_descriptor &cb, std::uint32_t &position,
                                       std::uint32_t pages, std::uint32_t count, std::uint32_t gpr,
                                       std::uint32_t wait, std::uint32_t counter) {
  issue(tensix::setdmareg(count, 2 * gpr));
  issue(tensix::stallwait(tensix::stall_thcon, wait));
  issue(tensix::storereg(gpr, blackhole::stream_register(cb.stream, counter)));
  position = (position + pages) % cb.page_count;
}
} // namespace

extern "C" void arc_device_cb_wait_front(const cb_descriptor *cb, std::uint32_t pages) {
  if (unpack) {
    const auto &valid = tile_sized_cb(cb);
    require_contiguous(valid, cb_front[valid.stream], pages);
    const auto pushed = blackhole::stream_register(valid.stream, blackhole::stream_pages_pushed);
    while (static_cast<std::uint16_t>(mmio::read(pushed) - cb_popped[valid.stream]) < pages) {
    }
  }
}

extern "C" void arc_device_cb_pop_front(const cb_descriptor *cb, std::uint32_t pages) {
  if (unpack) {
    const auto &valid = tile_sized_cb(cb);
    auto &front = cb_front[valid.stream];
    require_contiguous(valid, front, pages);
    auto &popped = cb_popped[valid.stream];
    popped = static_cast<std::uint16_t>(popped + pages);
    post_count(valid, front, pages, popped, 4, tensix::wait_unpack, blackhole::stream_pages_popped);
  }
}

extern "C" void arc_device_cb_reserve_back(const cb_descriptor *cb, std::uint32_t pages) {
  if (pack) {
    const auto &valid = tile_sized_cb(cb);
    require_contiguous(valid, cb_back[valid.stream], pages);
    const auto popped = blackhole::stream_register(valid.stream, blackhole::stream_pages_popped);
    const auto pushed = pushed_count(valid.stream);
    while (valid.page_count - static_cast<std::uint16_t>(pushed - mmio::read(popped)) < pages) {
    }
  }
}

extern "C" void arc_device_cb_push_back(const cb_descriptor *cb, std::uint32_t pages) {
  if (pack) {
    const auto &valid = tile_sized_cb(cb);
    auto &back = cb_back[valid.stream];
    require_contiguous(valid, back, pages);
    auto &pushed = pushed_count(valid.stream);
    pushed = static_cast<std::uint16_t>(pushed + pages);
    post_count(valid, back, pages, pushed, 24, tensix::wait_pack, blackhole::stream_pages_pushed);
    cb_packed[valid.stream] = 0;
  }
}

// Only unpack and pack have a position in a circular buffer.
extern "C" std::uint32_t arc_device_cb_read_address(const cb_descriptor *cb) {
  require(unpack, blackhole::error_invalid_argument);
  const auto &valid = tile_sized_cb(cb);
  return page_address(valid, cb_front[valid.stream]);
}

extern "C" std::uint32_t arc_device_cb_write_address(const cb_descriptor *cb) {
  require(pack, blackhole::error_invalid_argument);
  const auto &valid = tile_sized_cb(cb);
  return page_address(valid, cb_back[valid.stream]);
}

// SFPU operations, on math only (sfpi.h, and _llk_math_eltwise_sfpu_start_,
// _done_, and inc_dst_addr for the faces).
extern "C" std::uint32_t arc_sfpu_acquire() noexcept {
  if (!math) {
    return 0;
  }
  for (std::uint32_t lreg = 0; lreg < sfpu_register_count; ++lreg) {
    if ((sfpu_registers & (1u << lreg)) == 0) {
      sfpu_registers |= 1u << lreg;
      return lreg;
    }
  }
  mmio::fail(blackhole::error_sfpu_registers);
}

extern "C" void arc_sfpu_release(std::uint32_t lreg) noexcept {
  if (math && lreg < sfpu_register_count) {
    sfpu_registers &= ~(1u << lreg);
  }
}

extern "C" void arc_sfpu_load(std::uint32_t lreg, std::uint32_t row) noexcept {
  if (math) {
    require(lreg < sfpu_register_count, blackhole::error_invalid_argument);
    require(row < dest_tiles() * sfpu_rows_per_tile, blackhole::error_dst_out_of_range);
    issue(tensix::sfpload(lreg, sfpu_format(), tensix::sfpu_addr_mode,
                          row * tensix::sfpu_row_stride));
  }
}

extern "C" void arc_sfpu_store(std::uint32_t lreg, std::uint32_t row) noexcept {
  if (math) {
    require(lreg < sfpu_readable_registers, blackhole::error_invalid_argument);
    require(row < dest_tiles() * sfpu_rows_per_tile, blackhole::error_dst_out_of_range);
    issue(tensix::sfpstore(lreg, sfpu_format(), tensix::sfpu_addr_mode,
                           row * tensix::sfpu_row_stride));
  }
}

// Loads the float with bit pattern `bits` into every lane of `lreg`. A value
// whose low half is zero is a bfloat16 and takes one SFPLOADI. Any other takes
// two: the low half first, which writes the whole register, then the high half.
// That order keeps the half write from following a MAD into the same register.
extern "C" void arc_sfpu_load_constant(std::uint32_t lreg, std::uint32_t bits) noexcept {
  if (math) {
    require(lreg < sfpu_register_count, blackhole::error_invalid_argument);
    if ((bits & 0xffff) == 0) {
      issue(tensix::sfploadi(lreg, tensix::sfploadi_bfloat16, bits >> 16));
    } else {
      issue(tensix::sfploadi(lreg, tensix::sfploadi_ushort, bits & 0xffff));
      issue(tensix::sfploadi(lreg, tensix::sfploadi_upper, bits >> 16));
    }
  }
}

// Returns a register holding the float with bit pattern `bits`: a constant
// register for 0.0, 1.0, and -1.0, otherwise a register acquired for it.
// arc_sfpu_release ignores the constant registers.
extern "C" std::uint32_t arc_sfpu_scalar(std::uint32_t bits) noexcept {
  switch (bits) {
  case 0x00000000:
    return tensix::sfpu_lreg_zero;
  case 0x3f800000:
    return tensix::sfpu_lreg_one;
  case 0xbf800000:
    return tensix::sfpu_lreg_minus_one;
  default: {
    const auto lreg = arc_sfpu_acquire();
    arc_sfpu_load_constant(lreg, bits);
    return lreg;
  }
  }
}

extern "C" void arc_sfpu_move(std::uint32_t source, std::uint32_t dest) noexcept {
  if (math) {
    require(source < sfpu_readable_registers && dest < sfpu_register_count,
            blackhole::error_invalid_argument);
    issue(tensix::sfpmov(source, dest, 0));
  }
}

// dest = min(a, b), or max(a, b) if take_max. SFPSWAP writes both operands,
// so dest gets a copy of a first, and b must be a constant register (SFPSWAP
// drops those writes) or one the caller discards. The stall logic misses
// SFPSWAP's first-cycle reads, but neither operand comes straight from a MAD.
extern "C" void arc_sfpu_min_max(std::uint32_t a, std::uint32_t b, std::uint32_t dest,
                                 bool take_max) noexcept {
  if (math) {
    require(a < sfpu_readable_registers && b < sfpu_readable_registers &&
                dest < sfpu_register_count,
            blackhole::error_invalid_argument);
    if (a != dest) {
      issue(tensix::sfpmov(a, dest, 0));
    }
    issue(tensix::sfpswap(b, dest, take_max ? tensix::sfpswap_max_to_d : tensix::sfpswap_min_to_d));
  }
}

// The SFPNOP covers the consumers the MAD stall logic misses
// (tt-isa-documentation SFPMAD.md), so callers need not track them.
extern "C" void arc_sfpu_mad(std::uint32_t a, std::uint32_t b, std::uint32_t c,
                             std::uint32_t dest) noexcept {
  if (math) {
    require(a < sfpu_readable_registers && b < sfpu_readable_registers &&
                c < sfpu_readable_registers && dest < sfpu_register_count,
            blackhole::error_invalid_argument);
    issue(tensix::sfpmad(a, b, c, dest));
    issue(tensix::sfpnop());
  }
}

extern "C" void arc_sfpu_begin() noexcept {
  if (math) {
    sfpu_in_faces = true;
    issue(tensix::setc16(1, dest_half * tensix::dest_half_rows));
    issue(tensix::stallwait(tensix::stall_sfpu, tensix::wait_math)); // after the copies
  }
}

extern "C" void arc_sfpu_next_face() noexcept {
  if (math) {
    issue(tensix::setrwc(0, tensix::rwc_cr_d, 8, tensix::rwc_set_d));
    issue(tensix::setrwc(0, tensix::rwc_cr_d, 8, tensix::rwc_set_d));
  }
}

extern "C" void arc_sfpu_end() noexcept {
  if (math) {
    issue(tensix::setrwc(0, 0, 0, tensix::rwc_set_d));
    sfpu_in_faces = false;
  }
}

namespace {
// exp_tile_init and exp_tile follow tt-metal's exp_tile_init() and
// exp_tile(dst) with their default template arguments and bfloat16 DST:
// exp_init<false, 0x3F800000, true, false> and _sfpu_exp_21f_bf16_tti_<false,
// false, true, 8> (ckernel_sfpu_exp.h), so the results match bit for bit.
// With 32-bit DST, ARC runs _sfpu_exp_21f_bf16_tti_<false, true, true, 8>,
// which leaves the rounding to the packer. tt-metal's exp_tile runs
// _sfpu_exp_fp32_accurate_ there instead, so the results need not match
// tt-metal's, and are about as close to e^x as with 16-bit DST.
// These differences from tt-llk change no result:
// - tt-llk replays the row body from the replay buffer with ADDR_MOD_6
//   stepping the DST row. ARC issues every word, with ADDR_MOD_7 and the row
//   in the immediates, which keeps the replay buffer and ADDR_MOD_6 out of
//   ARC's state.
// - tt-llk reloads LREG5 to LREG7 for each face. ARC loads them once per
//   tile, since nothing in between writes them.
// - tt-llk loads and stores with the default format, which resolves to the
//   same one (ALU_ACC_CTRL_SFPU_Fp32_enabled). ARC names the format.
// - tt-llk's exp_init also clears LaneConfig, sets ADDR_MOD_7, and resets the
//   RWCs. ARC does those at boot, in compute_kernel_hw_startup, and after
//   every math operation.
constexpr std::uint32_t exp_lreg_inv_ln2 = 12; // 1/ln 2
constexpr std::uint32_t exp_lreg_c2 = 13;      // c2, the F^2 coefficient

// The words between each row's load into LREG0 and store from LREG0. The
// comments give what each computes, for v = x / ln 2 + 127 = i + 127 + f
// (i an integer, 0 <= f < 1) and z = v as a fixed-point number with 23
// fraction bits, whose bits 23 to 30 hold i + 127 and the low 23 bits hold
// F = f * 2^23. 2^f ~= c0 + c1 * F + c2 * F^2.
constexpr std::uint32_t exp_row[] = {
    tensix::sfpmad(0, exp_lreg_inv_ln2, 5, 3),              // L3 = v = x * (1/ln 2) + 127
    tensix::sfploadi(1, tensix::sfploadi_bfloat16, 0x437f), // L1 = 255; also SFPSWAP's gap
    tensix::sfpswap(1, 3, tensix::sfpswap_min_to_d),        // L3 = min(v, 255)
    tensix::sfpexexp(3, 1, 0),                              // L1 = v's unbiased exponent
    tensix::sfpexman(3, 0, 0),                              // L0 = v's significand, hidden bit set
    tensix::sfpshft(1, 0),                                  // L0 = z = L0 shifted by the exponent
    tensix::sfpexman(0, 1, 1),                              // L1 = z's fraction bits
    tensix::sfpcast(1, 1, 0),                               // L1 = F as a float
    tensix::sfpmad(1, exp_lreg_c2, 6, 2),                   // L2 = F * c2 + c1
    tensix::sfpgt(tensix::sfpu_lreg_zero, 3, 8),            // L3 = v > 0 ? all ones : 0
    tensix::sfpmad(2, 1, 7, 1),                             // L1 = 2^f = L2 * F + c0
    tensix::sfpand(0, 3, 0, 1),                             // L0 = z, or 0 where v <= 0
    tensix::sfpsetexp(1, 0, 2),                             // L0 = 2^i * 2^f
    tensix::sfp_stoch_rnd(0, 0, 0, 0, 1),                   // L0 rounded to bfloat16, ties away
};

// In 32-bit mode, exp_rows stores float32 and leaves out the rounding word.
// The mode is a template argument so that the loops unroll into stores of
// immediates. A loop that reads exp_row from L1 each row made exp_tile about
// 3.5 times as slow (bench/costs).
template <bool fp32> void exp_rows(std::uint32_t dst) {
  constexpr auto format = fp32 ? tensix::sfpu_format_fp32 : tensix::sfpu_format_fp16b;
  constexpr std::uint32_t words = sizeof(exp_row) / sizeof(exp_row[0]) - (fp32 ? 1 : 0);
  for (std::uint32_t face = 0; face < faces_per_tile; ++face) {
    for (std::uint32_t row = 0; row < sfpu_rows_per_face; ++row) {
      const auto address = (dst * sfpu_rows_per_tile + row) * tensix::sfpu_row_stride;
      issue(tensix::sfpload(0, format, tensix::sfpu_addr_mode, address));
#pragma clang loop unroll(full)
      for (std::uint32_t word = 0; word < words; ++word) {
        issue(exp_row[word]);
      }
      issue(tensix::sfpstore(0, format, tensix::sfpu_addr_mode, address));
    }
    arc_sfpu_next_face();
  }
}
} // namespace

// SFPU tile operations (exp_tile) use fixed SFPU registers and walk DST's
// faces themselves, so they fail rather than clobber a live arc::sfpu value or
// an enclosing for_each_face.
extern "C" void arc_compute_exp_init() noexcept {
  current_sfpu_init = sfpu_init_exp;
  if (math) {
    require(sfpu_registers == 0 && !sfpu_in_faces, blackhole::error_sfpu_busy);
    // SFPCONFIG copies LREG0 into a programmable register.
    arc_sfpu_load_constant(0, 0x3fb8aa3b); // 1/ln 2
    issue(tensix::sfpconfig(0, exp_lreg_inv_ln2, 0));
    arc_sfpu_load_constant(0, 0x27aca418); // c2 = 4.79175e-15
    issue(tensix::sfpconfig(0, exp_lreg_c2, 0));
  }
}

extern "C" void arc_compute_exp_tile(std::uint32_t dst) noexcept {
  require(dst < dest_tiles(), blackhole::error_dst_out_of_range);
  require(current_sfpu_init == sfpu_init_exp, blackhole::error_missing_init);
  if (math) {
    require(sfpu_registers == 0 && !sfpu_in_faces, blackhole::error_sfpu_busy);
    // Workaround for ttsim v1.11.5: a tile is at most 527 words. Waiting for
    // the ops before it, such as a copy that waits on the unpacker, keeps them
    // from filling the instruction FIFO behind a stalled instruction (see
    // arc_compute_tile_regs_acquire).
    tensix_sync();
    arc_sfpu_begin();
    arc_sfpu_load_constant(5, 0x42fe0000); // 127.0, one bfloat16 SFPLOADI
    arc_sfpu_load_constant(6, 0x33a85ada); // c1 = 7.83964e-08
    // c0 = 1.001953125, an FP16 immediate. tt-llk's SFPI version of the
    // routine uses 1.0017248, which FP16 cannot hold.
    issue(tensix::sfploadi(7, tensix::sfploadi_fp16, 0x3c02));
    if (dest_32bit) {
      exp_rows<true>(dst);
    } else {
      exp_rows<false>(dst);
    }
    arc_sfpu_end();
  }
}
