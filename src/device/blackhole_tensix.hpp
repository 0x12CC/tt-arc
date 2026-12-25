#pragma once

// Tensix instruction encodings and TRISC-side registers for the compute
// support library. A TRISC issues a Tensix instruction by storing its 32-bit
// encoding to its own instruction FIFO, as tt-llk's TT_* macros do, so device
// code needs no SFPI assembler support.
//
// Encodings and field layouts follow tt-llk's ckernel_ops.h for Blackhole.
// Register addresses follow tt-metal's blackhole/tensix.h and cfg_defines.h.
// Each encoder is named after its tt-llk instruction; the static_asserts pin
// encodings to values computed from tt-llk.

#include <cstdint>

namespace arc::detail::tensix {

constexpr std::uint32_t op(std::uint32_t opcode, std::uint32_t fields) {
  return (opcode << 24) | fields;
}

// Instructions that share a field layout. Each encoder below that is an
// instance names its opcode.
template <std::uint32_t opcode>
constexpr std::uint32_t fpu_op(std::uint32_t clear_ab_valid, std::uint32_t addr_mode) {
  return op(opcode, clear_ab_valid << 22 | addr_mode << 14);
}
template <std::uint32_t opcode>
constexpr std::uint32_t adc_op(std::uint32_t counter_mask, std::uint32_t bit_mask) {
  return op(opcode, counter_mask << 21 | bit_mask);
}
template <std::uint32_t opcode>
constexpr std::uint32_t sfpu_memory_op(std::uint32_t lreg, std::uint32_t format,
                                       std::uint32_t addr_mode, std::uint32_t row_address) {
  return op(opcode, lreg << 20 | format << 16 | addr_mode << 13 | (row_address & 0x1fff));
}
// An SFPU instruction that reads `c` and writes `d`; see the Blackhole ISA
// pages for the mod1 bits.
template <std::uint32_t opcode>
constexpr std::uint32_t sfpu_cd(std::uint32_t c, std::uint32_t d, std::uint32_t mod1) {
  return op(opcode, c << 8 | d << 4 | mod1);
}
constexpr std::uint32_t semaphore_select(std::uint32_t index) { return (1u << index) << 2; }
template <std::uint32_t opcode> constexpr std::uint32_t semaphore_op(std::uint32_t index) {
  return op(opcode, semaphore_select(index));
}

constexpr std::uint32_t nop() { return op(0x02, 0); }
constexpr std::uint32_t dmanop() { return op(0x60, 0); }
constexpr std::uint32_t sfpnop() { return op(0x8f, 0); }

// ZEROACC: `use_dst32b` picks the Dst32b view of the rows, as tt-llk passes
// is_fp32_dest_acc_en.
constexpr std::uint32_t zeroacc(std::uint32_t clear_mode, std::uint32_t use_dst32b,
                                std::uint32_t addr_mode, std::uint32_t where) {
  return op(0x10, clear_mode << 19 | use_dst32b << 18 | addr_mode << 14 | where);
}
constexpr std::uint32_t zerosrc(std::uint32_t bank_mask, std::uint32_t src_mask) {
  return op(0x11, bank_mask << 2 | src_mask);
}
constexpr std::uint32_t mova2d(std::uint32_t addr_mode, std::uint32_t instr_mod) {
  return op(0x12, addr_mode << 14 | instr_mod << 12);
}
// MVMUL: DST += SrcB x SrcA, 8 rows of SrcB by 16 rows of SrcA, at the rows
// and fidelity phase the RWC counters select.
inline constexpr auto mvmul = fpu_op<0x26>;
// FPU elementwise ops on SrcA and SrcB into DST, without broadcast. ELWADD and
// ELWSUB overwrite DST. ELWMUL adds its product to DST.
inline constexpr auto elwmul = fpu_op<0x27>;
inline constexpr auto elwadd = fpu_op<0x28>;
inline constexpr auto elwsub = fpu_op<0x30>;
constexpr std::uint32_t setrwc(std::uint32_t clear_ab_valid, std::uint32_t rwc_cr,
                               std::uint32_t rwc_d, std::uint32_t bit_mask) {
  return op(0x37, clear_ab_valid << 22 | rwc_cr << 18 | rwc_d << 14 | bit_mask);
}
constexpr std::uint32_t pacr(std::uint32_t addr_mode, std::uint32_t last) {
  return op(0x41, addr_mode << 15 | last);
}
// UNPACR into `source` (src_a or src_b): override the thread id and set the
// source's data-valid flag. It unpacks the datums in the unpacker's X range,
// which SETADCXX sets: one face (256) for copy and the eltwise ops, a whole
// tile (1024) for matmul. unpack_advance_z then advances channel 0's Z to the
// next face; unpack_hold_z leaves it.
inline constexpr std::uint32_t unpack_hold_z = 0;
inline constexpr std::uint32_t unpack_advance_z = 1;
constexpr std::uint32_t unpacr(std::uint32_t source, std::uint32_t addr_mode) {
  return op(0x42, source << 23 | addr_mode << 15 | 1u << 7 | 1u << 6 | 1u);
}
// UNPACR_NOP on SrcB: zero a SrcB bank and set its data-valid flag, so math's
// SETRWC can release both banks.
constexpr std::uint32_t unpacr_nop_srcb_zero_valid() { return op(0x43, 1u << 23 | 1u << 8 | 1u); }
// Sets the 16-bit half `half_index` (2 * gpr for the low half) of a GPR.
constexpr std::uint32_t setdmareg(std::uint32_t value16, std::uint32_t half_index) {
  return op(0x45, (value16 & 0xffff) << 8 | half_index);
}
constexpr std::uint32_t setadc(std::uint32_t counter_mask, std::uint32_t channel,
                               std::uint32_t dimension, std::uint32_t value) {
  return op(0x50, counter_mask << 21 | channel << 20 | dimension << 18 | (value & 0x3ffff));
}
inline constexpr auto setadcxy = adc_op<0x51>;
inline constexpr auto setadczw = adc_op<0x54>;
constexpr std::uint32_t setadcxx(std::uint32_t counter_mask, std::uint32_t x_end,
                                 std::uint32_t x_start) {
  return op(0x5e, counter_mask << 21 | x_end << 10 | x_start);
}
// Stores a GPR to the register at `address`, which must be in 0xFFB00000 to
// 0xFFBFFFFF.
constexpr std::uint32_t storereg(std::uint32_t gpr, std::uint32_t address) {
  return op(0x67, gpr << 18 | ((address >> 2) & 0x3ffff));
}
inline constexpr auto sfpload = sfpu_memory_op<0x70>;
inline constexpr auto sfpstore = sfpu_memory_op<0x72>;
constexpr std::uint32_t sfploadi(std::uint32_t lreg, std::uint32_t mode, std::uint32_t value16) {
  return op(0x71, lreg << 20 | mode << 16 | value16);
}
// SFPMOV and SFPSWAP: source (or second operand) `c`, destination `d`.
inline constexpr auto sfpmov = sfpu_cd<0x7c>;
inline constexpr auto sfpswap = sfpu_cd<0x92>;
// dest = a * b + c
constexpr std::uint32_t sfpmad(std::uint32_t a, std::uint32_t b, std::uint32_t c,
                               std::uint32_t dest) {
  return op(0x84, a << 16 | b << 12 | c << 8 | dest << 4);
}
constexpr std::uint32_t sfpencc(std::uint32_t imm12, std::uint32_t mod1) {
  return op(0x8a, imm12 << 12 | mod1);
}
constexpr std::uint32_t sfpconfig(std::uint32_t imm16, std::uint32_t dest, std::uint32_t mod1) {
  return op(0x91, imm16 << 8 | dest << 4 | mod1);
}
// SFPU instructions that exp_tile uses.
inline constexpr auto sfpexexp = sfpu_cd<0x77>;
inline constexpr auto sfpexman = sfpu_cd<0x78>;
// d <<= c, or d >>= -c (logical) when c is negative.
constexpr std::uint32_t sfpshft(std::uint32_t c, std::uint32_t d) { return sfpu_cd<0x7a>(c, d, 0); }
// d = b & c, with mod1 = 1 (SFPAND_MOD1_USE_VB).
constexpr std::uint32_t sfpand(std::uint32_t b, std::uint32_t c, std::uint32_t d,
                               std::uint32_t mod1) {
  return op(0x7e, b << 12 | c << 8 | d << 4 | mod1);
}
inline constexpr auto sfpsetexp = sfpu_cd<0x82>;
constexpr std::uint32_t sfp_stoch_rnd(std::uint32_t rounding, std::uint32_t b, std::uint32_t c,
                                      std::uint32_t d, std::uint32_t mod1) {
  return op(0x8e, rounding << 21 | b << 12 | c << 8 | d << 4 | mod1);
}
inline constexpr auto sfpcast = sfpu_cd<0x90>;
// d > c, lanewise, on sign-magnitude integers or floats.
inline constexpr auto sfpgt = sfpu_cd<0x97>;
constexpr std::uint32_t stallwait(std::uint32_t stall, std::uint32_t wait) {
  return op(0xa2, stall << 15 | wait);
}
constexpr std::uint32_t seminit(std::uint32_t max, std::uint32_t initial, std::uint32_t index) {
  return op(0xa3, max << 20 | initial << 16 | semaphore_select(index));
}
inline constexpr auto sempost = semaphore_op<0xa4>;
inline constexpr auto semget = semaphore_op<0xa5>;
constexpr std::uint32_t semwait(std::uint32_t stall, std::uint32_t index, std::uint32_t condition) {
  return op(0xa6, stall << 15 | semaphore_select(index) | condition);
}
constexpr std::uint32_t wrcfg(std::uint32_t gpr, std::uint32_t config_index) {
  return op(0xb0, gpr << 16 | config_index);
}
// Sets a 16-bit thread configuration register.
constexpr std::uint32_t setc16(std::uint32_t index, std::uint32_t value16) {
  return op(0xb2, index << 16 | (value16 & 0xffff));
}
// Read-modify-writes byte `byte` of configuration register `index`: the bits
// in `mask` take their values from `data`. Several TRISCs write different bits
// of some configuration words, and this keeps them from overwriting each other.
constexpr std::uint32_t rmwcib(std::uint32_t byte, std::uint32_t mask, std::uint32_t data,
                               std::uint32_t index) {
  return op(0xb3 + byte, mask << 16 | data << 8 | index);
}

// Source registers, numbered as tt-llk's Srcs.
inline constexpr std::uint32_t src_a = 0;
inline constexpr std::uint32_t src_b = 1;

// STALLWAIT: what to block.
inline constexpr std::uint32_t stall_tdma = 0x1;
inline constexpr std::uint32_t stall_sync = 0x2;
inline constexpr std::uint32_t stall_unpack = 0x8;
inline constexpr std::uint32_t stall_thcon = 0x20;
inline constexpr std::uint32_t stall_math = 0x40;
inline constexpr std::uint32_t stall_cfg = 0x80;
inline constexpr std::uint32_t stall_sfpu = 0x100;
// STALLWAIT: what to wait for.
inline constexpr std::uint32_t wait_thcon = 0x1;
inline constexpr std::uint32_t wait_unpack0 = 0x2;
inline constexpr std::uint32_t wait_unpack1 = 0x4;
inline constexpr std::uint32_t wait_unpack = wait_unpack0 | wait_unpack1;
inline constexpr std::uint32_t wait_pack = 0x8;
inline constexpr std::uint32_t wait_math = 0x10;
inline constexpr std::uint32_t wait_trisc_cfg = 0x400;
inline constexpr std::uint32_t wait_sfpu = 0x800;
// SETRWC: counters to clear-to-carry and to set (p_setrwc).
inline constexpr std::uint32_t rwc_cr_ab = 3;
inline constexpr std::uint32_t rwc_cr_d = 4;
inline constexpr std::uint32_t rwc_set_d = 4;
inline constexpr std::uint32_t rwc_set_ab = 3;
inline constexpr std::uint32_t rwc_set_abd_f = 0xf;
inline constexpr std::uint32_t rwc_clear_a = 1;
inline constexpr std::uint32_t rwc_clear_b = 2;
inline constexpr std::uint32_t rwc_clear_ab = 3;
// SEMWAIT conditions.
inline constexpr std::uint32_t stall_on_zero = 1;
inline constexpr std::uint32_t stall_on_max = 2;

// Tensix semaphores (ckernel::semaphore).
inline constexpr std::uint32_t semaphore_math_pack = 1;
inline constexpr std::uint32_t semaphore_unpack_sync = 5;

// SFPU constant registers (p_sfpu::LCONST_*). Writes to them are dropped.
// LREG11 is writable only through SFPCONFIG, and boot sets it to -1.0.
inline constexpr std::uint32_t sfpu_lreg_zero = 9;
inline constexpr std::uint32_t sfpu_lreg_one = 10;
inline constexpr std::uint32_t sfpu_lreg_minus_one = 11;

// SFPLOADI modes (SFPLOADI_MOD0_*): a bfloat16 into the whole register, a
// zero-extended low half, or the high half with the low half kept.
inline constexpr std::uint32_t sfploadi_bfloat16 = 0;
// An FP16 (SFPLOADI_MOD0_FLOATA), rebiased to a float with no denormal,
// infinity, or NaN handling.
inline constexpr std::uint32_t sfploadi_fp16 = 1;
inline constexpr std::uint32_t sfploadi_ushort = 2;
inline constexpr std::uint32_t sfploadi_upper = 8;
// SFPSWAP modes: d gets the lanewise min and c the max, or the reverse.
inline constexpr std::uint32_t sfpswap_min_to_d = 1;
inline constexpr std::uint32_t sfpswap_max_to_d = 9;

// SFPU load and store formats (InstrModLoadStore): bfloat16 in 16-bit DST, or
// float32 in 32-bit DST.
inline constexpr std::uint32_t sfpu_format_fp16b = 2;
inline constexpr std::uint32_t sfpu_format_fp32 = 3;
// The address mode the SFPU uses, which ARC sets to no increment.
inline constexpr std::uint32_t sfpu_addr_mode = 7;
// DST row immediate per dst_reg row (SFP_DESTREG_STRIDE).
inline constexpr std::uint32_t sfpu_row_stride = 2;

// Rows in each half of DST. The math TRISC fills one half while the pack
// TRISC drains the other.
inline constexpr std::uint32_t dest_half_rows = 512;
inline constexpr std::uint32_t dest_tile_rows_log2 = 6;

// TRISC-local addresses. Each TRISC sees its own thread's copy.
inline constexpr std::uint32_t instruction_fifo = 0xffe40000; // INSTRN_BUF_BASE
inline constexpr std::uint32_t gpr_file = 0xffe00000;         // REGFILE_BASE
inline constexpr std::uint32_t gpr_count = 64;
inline constexpr std::uint32_t tensix_sync_register = 0xffe80004; // PC_BUF_BASE + 4
inline constexpr std::uint32_t semaphore_registers = 0xffe80020;  // PC_BUF_BASE + 0x20
inline constexpr std::uint32_t config_registers = 0xffef0000;     // TENSIX_CFG_BASE, state 0
inline constexpr std::uint32_t dest_clock_gating = 0xffb12240;    // RISCV_DEBUG_REG_DEST_CG_CTRL
inline constexpr std::uint32_t debug_feature_disable =
    0xffb12068; // RISCV_DEBUG_REG_DBG_FEATURE_DISABLE

constexpr std::uint32_t config_register(std::uint32_t index) {
  return config_registers + 4 * index;
}
constexpr std::uint32_t semaphore_register(std::uint32_t index) {
  return semaphore_registers + 4 * index;
}

// Encodings computed from tt-llk's macros for the same arguments, one per
// opcode.
static_assert(zeroacc(2, 1, 1, 1) == 0x10144001);
static_assert(zerosrc(1, 3) == 0x11000007);
static_assert(mova2d(2, 2) == 0x1200A000);
static_assert(mvmul(0, 5) == 0x26014000);
static_assert(elwmul(rwc_clear_ab, 3) == 0x27C0C000);
static_assert(elwadd(0, 2) == 0x28008000);
static_assert(elwsub(0, 0) == 0x30000000);
static_assert(setrwc(rwc_clear_ab, rwc_cr_ab, 0, rwc_set_ab) == 0x37CC0003);
static_assert(pacr(1, 1) == 0x41008001);
static_assert(unpacr(src_b, unpack_advance_z) == 0x428080C1);
static_assert(unpacr_nop_srcb_zero_valid() == 0x43800101);
static_assert(setdmareg(0x0200, 58) == 0x4502003A);
static_assert(setadc(4, 0, 3, 0) == 0x508C0000);
static_assert(setadcxy(3, 0b1011) == 0x5160000B);
static_assert(setadczw(4, 0b0101) == 0x54800005);
static_assert(setadcxx(4, 15, 0) == 0x5E803C00);
static_assert(storereg(24, 0xffb50028) == 0x6761400A);
static_assert(sfpload(1, 2, 7, 0x40) == 0x7012E040);
static_assert(sfploadi(7, sfploadi_fp16, 0x3C02) == 0x71713C02);
static_assert(sfpstore(0, 3, 7, 0x42) == 0x7203E042);
static_assert(sfpexexp(3, 1, 0) == 0x77000310);
static_assert(sfpexman(0, 1, 1) == 0x78000011);
static_assert(sfpshft(1, 0) == 0x7A000100);
static_assert(sfpmov(1, 2, 1) == 0x7C000121);
static_assert(sfpand(0, 3, 0, 1) == 0x7E000301);
static_assert(sfpsetexp(1, 0, 2) == 0x82000102);
static_assert(sfpmad(0, 12, 5, 3) == 0x8400C530);
static_assert(sfpencc(3, 10) == 0x8A00300A);
static_assert(sfp_stoch_rnd(0, 0, 0, 0, 1) == 0x8E000001);
static_assert(sfpcast(1, 1, 0) == 0x90000110);
static_assert(sfpconfig(0, 15, 1) == 0x910000F1);
static_assert(sfpswap(9, 1, sfpswap_max_to_d) == 0x92000919);
static_assert(sfpgt(9, 3, 8) == 0x97000938);
static_assert(stallwait(stall_cfg, wait_math | wait_sfpu) == 0xA2400810);
static_assert(seminit(2, 0, semaphore_math_pack) == 0xA3200008);
static_assert(sempost(semaphore_math_pack) == 0xA4000008);
static_assert(semget(semaphore_unpack_sync) == 0xA5000080);
static_assert(semwait(stall_math | stall_sfpu | stall_sync, semaphore_math_pack, stall_on_max) ==
              0xA6A1000A);
static_assert(wrcfg(12, 69) == 0xB00C0045);
static_assert(setc16(41, 0x0101) == 0xB2290101);
static_assert(rmwcib(3, 0x1E, 0x0A, 1) == 0xB61E0A01);

} // namespace arc::detail::tensix
