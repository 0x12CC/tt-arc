#pragma once

#include <cstdint>

#include "abi.hpp"
#include "circular_buffer.hpp"
#include "core.hpp"

// Compute-kernel operations, named after tt-metal's compute API. They take the
// circular_buffer a kernel captures where tt-metal takes a CB index.
// Compute kernels also use cb_wait_front, cb_reserve_back, cb_push_back, and
// cb_pop_front from circular_buffer.hpp.
//
// A compute kernel runs on all three TRISCs: TRISC0 unpacks tiles from L1 into
// source registers, TRISC1 does math into DST, and TRISC2 packs DST into L1.
// Each TRISC runs the whole kernel, and each operation does only that TRISC's
// part, as tt-metal's UNPACK, MATH, and PACK macros do. For example, only
// TRISC0 waits in cb_wait_front, and only TRISC2 waits in cb_reserve_back.
//
// Compute kernels work on 32x32 tiles, one per circular buffer page. Each
// operation reads a tile's format from its circular buffer (see
// circular_buffer_config::format), not from the element type: it unpacks
// float16_b (bfloat16) or bfp8_b tiles, and packs float16_b tiles.

namespace arc {

struct compute_config {
  core_set cores;
};

// The TRISC this device pass compiles for, or trisc::none on the host and in
// the data-movement pass. arc++ compiles a compute kernel once per TRISC, with
// ARC_COMPILING_TRISC_UNPACK, _MATH, or _PACK defined, as tt-metal defines
// TRISC_UNPACK, TRISC_MATH, and TRISC_PACK.
//
// To run code on one TRISC, write `if (current_trisc == trisc::math)`. The
// optimizer drops the branch on the other TRISCs, and every pass captures the
// same variables. arc++ rejects a kernel whose captures differ between TRISCs,
// which #ifdef or if constexpr can cause.
enum struct trisc {
  none,
  unpack,
  math,
  pack,
};
#if defined(ARC_COMPILING_TRISC_UNPACK)
inline constexpr trisc current_trisc = trisc::unpack;
#elif defined(ARC_COMPILING_TRISC_MATH)
inline constexpr trisc current_trisc = trisc::math;
#elif defined(ARC_COMPILING_TRISC_PACK)
inline constexpr trisc current_trisc = trisc::pack;
#else
inline constexpr trisc current_trisc = trisc::none;
#endif

namespace detail {
extern "C" void arc_compute_hw_startup(const circular_buffer_descriptor *srca,
                                       const circular_buffer_descriptor *srcb,
                                       const circular_buffer_descriptor *out,
                                       std::uint32_t accumulation);
extern "C" void arc_compute_copy_init(const circular_buffer_descriptor *cb);
extern "C" void arc_compute_binary_init(std::uint32_t operation,
                                        const circular_buffer_descriptor *in0,
                                        const circular_buffer_descriptor *in1);
extern "C" void arc_compute_binary_tiles(std::uint32_t operation,
                                         const circular_buffer_descriptor *in0,
                                         const circular_buffer_descriptor *in1, std::uint32_t tile0,
                                         std::uint32_t tile1, std::uint32_t dst);
extern "C" void arc_compute_matmul_init(const circular_buffer_descriptor *in0,
                                        const circular_buffer_descriptor *in1,
                                        std::uint32_t fidelity);
extern "C" void arc_compute_matmul_tiles(const circular_buffer_descriptor *in0,
                                         const circular_buffer_descriptor *in1, std::uint32_t tile0,
                                         std::uint32_t tile1, std::uint32_t dst);
extern "C" void arc_compute_tile_regs_acquire();
extern "C" void arc_compute_tile_regs_commit();
extern "C" void arc_compute_tile_regs_wait();
extern "C" void arc_compute_tile_regs_release();
extern "C" void arc_compute_copy_tile(const circular_buffer_descriptor *cb, std::uint32_t tile,
                                      std::uint32_t dst);
extern "C" void arc_compute_pack_tile(std::uint32_t dst, const circular_buffer_descriptor *cb);
// noexcept, like the calls in sfpu.hpp: with a vfloat in scope, a call that
// may throw makes Clang emit a landing pad, which device code rejects.
extern "C" void arc_compute_exp_init() noexcept;
extern "C" void arc_compute_exp_tile(std::uint32_t dst) noexcept;
} // namespace detail

// Which source register each input of compute_kernel_hw_startup feeds, as
// tt-metal's SrcOrder. Matmul reads `in0` from SrcB and `in1` from SrcA, so a
// kernel that uses matmul_tiles passes src_order::reverse. Every other
// operation uses src_order::regular. Each init sets the unpacker's formats
// for its own operands, so the order only saves the first init from
// reconfiguring them.
enum struct src_order {
  regular,
  reverse,
};

// The DST tiles each tile_regs_acquire section can use. dst_accumulation is
// in abi.hpp.
constexpr std::uint32_t dst_tile_count(dst_accumulation accumulation) {
  return accumulation == dst_accumulation::float32 ? 4 : 8;
}

// Configures the unpacker, math engine, and packer for tiles read from `in0`
// and `in1` and packed into `out`, with DST holding `accumulation`. Call
// once, before any other compute operation. All three TRISCs must pass the
// same `accumulation`. For example, a matmul kernel that accumulates in
// float32 calls
//   compute_kernel_hw_startup<src_order::reverse, dst_accumulation::float32>(in0, in1, out);
template <src_order order = src_order::regular,
          dst_accumulation accumulation = dst_accumulation::bfloat16, typename In0T, typename In1T,
          typename OutT>
void compute_kernel_hw_startup(const circular_buffer<In0T> &in0, const circular_buffer<In1T> &in1,
                               const circular_buffer<OutT> &out) {
  constexpr auto mode = static_cast<std::uint32_t>(accumulation);
  if constexpr (order == src_order::reverse) {
    detail::arc_compute_hw_startup(&in1.descriptor, &in0.descriptor, &out.descriptor, mode);
  } else {
    detail::arc_compute_hw_startup(&in0.descriptor, &in1.descriptor, &out.descriptor, mode);
  }
}

// The same with src_order::regular, so an elementwise kernel can write
// compute_kernel_hw_startup<dst_accumulation::float32>(in0, in1, out).
template <dst_accumulation accumulation, typename In0T, typename In1T, typename OutT>
void compute_kernel_hw_startup(const circular_buffer<In0T> &in0, const circular_buffer<In1T> &in1,
                               const circular_buffer<OutT> &out) {
  compute_kernel_hw_startup<src_order::regular, accumulation>(in0, in1, out);
}

// Configures the compute engines for tiles read from `in` and packed into
// `out`.
template <dst_accumulation accumulation = dst_accumulation::bfloat16, typename InT, typename OutT>
void compute_kernel_hw_startup(const circular_buffer<InT> &in, const circular_buffer<OutT> &out) {
  compute_kernel_hw_startup<src_order::regular, accumulation>(in, in, out);
}

// Call an operation's init before its first use. copy_init, add_init,
// sub_init, mul_init, and matmul_init replace one another, so call the
// matching one again after using another. exp_tile_init stays in effect
// across them. An operation without its init fails the launch.
//
// An init also sets the unpacker's formats from its circular buffers, as
// tt-metal's reconfig_data_format does, so operations on bfloat16 and bfp8_b
// tiles mix freely. An operation fails the launch when an operand's format
// differs from that of the circular buffer its init named in the same place.

// Prepares the unpacker and math engine for copy_tile from `cb`.
template <typename DataT> void copy_init(const circular_buffer<DataT> &cb) {
  detail::arc_compute_copy_init(&cb.descriptor);
}

namespace detail {
template <binary_operation Operation> struct binary_init {
  template <typename In0T, typename In1T>
  void operator()(const circular_buffer<In0T> &in0, const circular_buffer<In1T> &in1) const {
    arc_compute_binary_init(Operation, &in0.descriptor, &in1.descriptor);
  }
};
template <binary_operation Operation> struct binary_tiles {
  template <typename In0T, typename In1T>
  void operator()(const circular_buffer<In0T> &in0, const circular_buffer<In1T> &in1,
                  std::uint32_t tile0, std::uint32_t tile1, std::uint32_t dst) const {
    arc_compute_binary_tiles(Operation, &in0.descriptor, &in1.descriptor, tile0, tile1, dst);
  }
};
} // namespace detail

// add_init(in0, in1), sub_init, and mul_init prepare the unpacker and math
// engine for add_tiles, sub_tiles, and mul_tiles on tiles from `in0` and
// `in1`.
inline constexpr detail::binary_init<detail::binary_add> add_init{};
inline constexpr detail::binary_init<detail::binary_subtract> sub_init{};
inline constexpr detail::binary_init<detail::binary_multiply> mul_init{};

// How many fidelity phases matmul_tiles runs, as tt-metal's MathFidelity,
// with the same values. Each phase multiplies another part of the operands'
// significands (see matmul_tiles): LoFi runs the first phase only, HiFi2 the
// first two, HiFi3 three, and HiFi4 all four. A phase is a quarter of
// matmul_tiles' time, and each one left out adds error.
enum struct math_fidelity : std::uint32_t { lofi = 0, hifi2 = 2, hifi3 = 3, hifi4 = 4 };

// Prepares the unpacker and math engine for matmul_tiles on tiles from `in0`
// and `in1`, with fidelity `fidelity` (as tt-metal's ComputeConfig
// math_fidelity), for example matmul_init<math_fidelity::hifi2>(in0, in1).
// Unlike tt-metal's matmul_init, it takes no transpose argument: in1 is never
// transposed.
template <math_fidelity fidelity = math_fidelity::hifi4, typename In0T, typename In1T>
void matmul_init(const circular_buffer<In0T> &in0, const circular_buffer<In1T> &in1) {
  detail::arc_compute_matmul_init(&in0.descriptor, &in1.descriptor,
                                  static_cast<std::uint32_t>(fidelity));
}

// The math TRISC acquires DST, fills it, and commits it. The pack TRISC waits
// for the commit, packs DST, and releases it. DST holds the tiles of one
// acquire at a time, while the packer drains the previous one.
inline void tile_regs_acquire() { detail::arc_compute_tile_regs_acquire(); }
inline void tile_regs_commit() { detail::arc_compute_tile_regs_commit(); }
inline void tile_regs_wait() { detail::arc_compute_tile_regs_wait(); }
inline void tile_regs_release() { detail::arc_compute_tile_regs_release(); }

// Unpacks the received tile `tile` past the front of `cb` into DST tile `dst`.
// With dst_accumulation::float32 the copy goes through the FPU's adder, which
// turns NaN into an infinity of the same sign.
template <typename DataT>
void copy_tile(const circular_buffer<DataT> &cb, std::uint32_t tile, std::uint32_t dst) {
  detail::arc_compute_copy_tile(&cb.descriptor, tile, dst);
}

// add_tiles(in0, in1, tile0, tile1, dst) writes A + B into DST tile `dst`,
// where A is the received tile `tile0` past the front of `in0` and B is tile
// `tile1` past the front of `in1`. sub_tiles writes A - B.
inline constexpr detail::binary_tiles<detail::binary_add> add_tiles{};
inline constexpr detail::binary_tiles<detail::binary_subtract> sub_tiles{};
// mul_tiles adds A * B to DST tile `dst`. As in tt-metal, the product
// accumulates: DST tiles are zero after tile_regs_acquire, so the first
// mul_tiles into a tile writes A * B. It runs all four fidelity phases
// (tt-metal's MathFidelity::HiFi4), and keeps the sum in DST's format (see
// dst_accumulation).
inline constexpr detail::binary_tiles<detail::binary_multiply> mul_tiles{};

// Adds A x B to DST tile `dst`, where A is the received 32x32 tile `tile0`
// past the front of `in0` and B is tile `tile1` past the front of `in1`.
// Calling it once per K tile accumulates a tile of a larger matrix product,
// because DST tiles are zero after tile_regs_acquire. It runs the fidelity
// phases that matmul_init chose, all four by default, and keeps the running sum
// in DST's format: bfloat16 by default, which loses precision over a long K,
// or float32 (see dst_accumulation).
template <typename In0T, typename In1T>
void matmul_tiles(const circular_buffer<In0T> &in0, const circular_buffer<In1T> &in1,
                  std::uint32_t tile0, std::uint32_t tile1, std::uint32_t dst) {
  detail::arc_compute_matmul_tiles(&in0.descriptor, &in1.descriptor, tile0, tile1, dst);
}

// Prepares the SFPU for exp_tile.
inline void exp_tile_init() noexcept { detail::arc_compute_exp_init(); }

// Replaces each element x of DST tile `dst` with e^x, rounded to bfloat16.
// This is tt-metal's exp_tile(dst) with its default (accurate) settings, and
// gives the same bits. Results are within 0.6% of e^x. Where e^x leaves the
// float normal range, x of -87.5 or less gives 0 and x of 89 or more gives
// infinity. NaN gives infinity. With dst_accumulation::float32 it stores the
// same routine's float32 result, which pack_tile rounds; tt-metal there runs
// a more accurate float32 routine instead, so the bits can differ from
// tt-metal's. exp_tile and exp_tile_init overwrite the SFPU
// registers that arc::sfpu::vfloat values live in, so they fail the launch
// while a vfloat is alive or inside arc::sfpu::for_each_face.
inline void exp_tile(std::uint32_t dst) noexcept { detail::arc_compute_exp_tile(dst); }

// Packs DST tile `dst` into the next unfilled page of the current reservation
// in `cb`, whose format must be float16_b. From a float32 DST it rounds each value to bfloat16, to
// nearest with ties away from zero; -0 and results below the smallest normal bfloat16 become +0,
// and NaN becomes infinity.
template <typename DataT> void pack_tile(std::uint32_t dst, const circular_buffer<DataT> &cb) {
  detail::arc_compute_pack_tile(dst, &cb.descriptor);
}

} // namespace arc
