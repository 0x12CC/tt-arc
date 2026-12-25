#pragma once

#include <bit>
#include <concepts>
#include <cstdint>
#include <type_traits>
#include <utility>

// SFPU vector operations on DST tiles, named after SFPI. ARC defines its own
// types because sfpi.h needs the SFPI GCC toolchain's builtins, which arc++'s
// Clang does not have.
//
// The SFPU has eight general registers, LREG0 to LREG7. A vfloat holds one
// from construction to destruction, so at most eight can be in use at once,
// counting the temporaries inside an expression. An operation on a temporary
// writes its result into the temporary's register. A float operand borrows a
// register only while its operation runs, and 0.0, 1.0, and -1.0 borrow none.
// Like the compute operations, SFPU operations run on the math TRISC only and
// do nothing on the others.

namespace arc::sfpu {

// A dst_reg row holds one SFPU vector of 32 elements, so a 16x16 face is 8
// rows.
inline constexpr std::uint32_t rows_per_face = 8;

namespace detail {
inline constexpr std::uint32_t faces_per_tile = 4;
inline constexpr std::uint32_t rows_per_tile = faces_per_tile * rows_per_face;

// SFPU constant registers (ckernel::p_sfpu).
inline constexpr std::uint32_t lreg_zero = 9;       // LCONST_0
inline constexpr std::uint32_t lreg_one = 10;       // LCONST_1
inline constexpr std::uint32_t lreg_minus_one = 11; // LCONST_neg1, set at boot

// Device code cannot throw. Saying so keeps Clang from adding exception
// cleanup for vfloat's destructor around these calls.
extern "C" std::uint32_t arc_sfpu_acquire() noexcept;
extern "C" void arc_sfpu_release(std::uint32_t lreg) noexcept;
extern "C" void arc_sfpu_load(std::uint32_t lreg, std::uint32_t row) noexcept;
extern "C" void arc_sfpu_store(std::uint32_t lreg, std::uint32_t row) noexcept;
extern "C" void arc_sfpu_load_constant(std::uint32_t lreg, std::uint32_t bits) noexcept;
extern "C" std::uint32_t arc_sfpu_scalar(std::uint32_t bits) noexcept;
extern "C" void arc_sfpu_move(std::uint32_t source, std::uint32_t dest) noexcept;
// dest = a * b + c
extern "C" void arc_sfpu_mad(std::uint32_t a, std::uint32_t b, std::uint32_t c,
                             std::uint32_t dest) noexcept;
// dest = min(a, b) or max(a, b). Overwrites b.
extern "C" void arc_sfpu_min_max(std::uint32_t a, std::uint32_t b, std::uint32_t dest,
                                 bool take_max) noexcept;
extern "C" void arc_sfpu_begin() noexcept;
extern "C" void arc_sfpu_next_face() noexcept;
extern "C" void arc_sfpu_end() noexcept;

// A float operand, held in a register for the length of one operation.
class scalar {
public:
  explicit scalar(float value) noexcept
      : m_lreg(arc_sfpu_scalar(std::bit_cast<std::uint32_t>(value))) {}
  scalar(const scalar &) = delete;
  scalar &operator=(const scalar &) = delete;
  ~scalar() noexcept { arc_sfpu_release(m_lreg); }

  std::uint32_t lreg() const noexcept { return m_lreg; }

private:
  std::uint32_t m_lreg;
};
} // namespace detail

class vfloat;

namespace detail {
template <typename T>
concept vfloat_ref = std::same_as<std::remove_cvref_t<T>, vfloat>;
} // namespace detail

// One SFPU vector of floats, held in an SFPU register.
class vfloat {
public:
  // Every lane holds `value`, at full float precision.
  vfloat(float value) noexcept : vfloat() {
    detail::arc_sfpu_load_constant(m_lreg, std::bit_cast<std::uint32_t>(value));
  }
  vfloat(const vfloat &other) noexcept : vfloat() { detail::arc_sfpu_move(other.m_lreg, m_lreg); }
  vfloat(vfloat &&other) noexcept : m_lreg(other.m_lreg) { other.m_lreg = none; }
  ~vfloat() noexcept {
    if (m_lreg != none) {
      detail::arc_sfpu_release(m_lreg);
    }
  }

  // Assignment writes into this value's own register, as SFPI's does. A value
  // that was moved from gets a new register.
  vfloat &operator=(const vfloat &other) noexcept {
    detail::arc_sfpu_move(other.m_lreg, own_register());
    return *this;
  }
  vfloat &operator=(float value) noexcept {
    detail::arc_sfpu_load_constant(own_register(), std::bit_cast<std::uint32_t>(value));
    return *this;
  }

  // Each operation writes its result into a temporary operand's register when
  // it has one, so a chain such as ((x * c2 + c1) * x + c0) needs three
  // registers: x, the running result, and the coefficient in use.
  template <detail::vfloat_ref A, detail::vfloat_ref B>
  friend vfloat operator+(A &&a, B &&b) noexcept {
    return mad(a.m_lreg, detail::lreg_one, b.m_lreg, std::forward<A>(a), std::forward<B>(b));
  }
  template <detail::vfloat_ref A> friend vfloat operator+(A &&a, float b) noexcept {
    detail::scalar s(b);
    return mad(a.m_lreg, detail::lreg_one, s.lreg(), std::forward<A>(a));
  }
  template <detail::vfloat_ref B> friend vfloat operator+(float a, B &&b) noexcept {
    return std::forward<B>(b) + a;
  }

  template <detail::vfloat_ref A, detail::vfloat_ref B>
  friend vfloat operator-(A &&a, B &&b) noexcept {
    return mad(b.m_lreg, detail::lreg_minus_one, a.m_lreg, std::forward<A>(a), std::forward<B>(b));
  }
  template <detail::vfloat_ref A> friend vfloat operator-(A &&a, float b) noexcept {
    detail::scalar s(b);
    return mad(s.lreg(), detail::lreg_minus_one, a.m_lreg, std::forward<A>(a));
  }
  template <detail::vfloat_ref B> friend vfloat operator-(float a, B &&b) noexcept {
    detail::scalar s(a);
    return mad(b.m_lreg, detail::lreg_minus_one, s.lreg(), std::forward<B>(b));
  }

  template <detail::vfloat_ref A, detail::vfloat_ref B>
  friend vfloat operator*(A &&a, B &&b) noexcept {
    return mad(a.m_lreg, b.m_lreg, detail::lreg_zero, std::forward<A>(a), std::forward<B>(b));
  }
  template <detail::vfloat_ref A> friend vfloat operator*(A &&a, float b) noexcept {
    detail::scalar s(b);
    return mad(a.m_lreg, s.lreg(), detail::lreg_zero, std::forward<A>(a));
  }
  template <detail::vfloat_ref B> friend vfloat operator*(float a, B &&b) noexcept {
    return std::forward<B>(b) * a;
  }

  template <detail::vfloat_ref A> friend vfloat min(A &&a, float b) noexcept;
  template <detail::vfloat_ref A> friend vfloat max(A &&a, float b) noexcept;

private:
  friend class dst_row;
  static constexpr std::uint32_t none = ~0u;

  vfloat() noexcept : m_lreg(detail::arc_sfpu_acquire()) {}

  std::uint32_t own_register() noexcept {
    if (m_lreg == none) {
      m_lreg = detail::arc_sfpu_acquire();
    }
    return m_lreg;
  }

  // The value that holds an operation's result: a temporary operand, whose
  // register the result takes over, or a new value.
  static vfloat result() noexcept { return vfloat(); }
  template <detail::vfloat_ref A, detail::vfloat_ref... Rest>
  static vfloat result(A &&a, Rest &&...rest) noexcept {
    if constexpr (std::is_lvalue_reference_v<A>) {
      return result(std::forward<Rest>(rest)...);
    } else {
      return std::move(a);
    }
  }

  // a * b + c, from registers, into the register result(operands...) picks.
  template <detail::vfloat_ref... Operands>
  static vfloat mad(std::uint32_t a, std::uint32_t b, std::uint32_t c,
                    Operands &&...operands) noexcept {
    vfloat dest = result(std::forward<Operands>(operands)...);
    detail::arc_sfpu_mad(a, b, c, dest.m_lreg);
    return dest;
  }

  template <detail::vfloat_ref A> static vfloat min_max(A &&a, float b, bool take_max) noexcept {
    detail::scalar s(b);
    const auto source = a.m_lreg;
    vfloat dest = result(std::forward<A>(a));
    detail::arc_sfpu_min_max(source, s.lreg(), dest.m_lreg, take_max);
    return dest;
  }

  std::uint32_t m_lreg;
};

// Lanewise min or max of a and b, as SFPI's. They use SFPSWAP's sign-magnitude
// order, so -0.0 < 0.0, +NaN is above +Inf, and -NaN is below -Inf.
template <detail::vfloat_ref A> vfloat min(A &&a, float b) noexcept {
  return vfloat::min_max(std::forward<A>(a), b, false);
}
template <detail::vfloat_ref A> vfloat max(A &&a, float b) noexcept {
  return vfloat::min_max(std::forward<A>(a), b, true);
}

// Limits each lane of v to [lo, hi] as min(max(v, lo), hi), as sfpi::clamp:
// +NaN gives hi, -NaN gives lo, and if lo > hi every lane gets hi.
template <detail::vfloat_ref V> vfloat clamp(V &&v, float lo, float hi) noexcept {
  return min(max(std::forward<V>(v), lo), hi);
}

// One row of DST. Reading it loads an SFPU register, and assigning to it stores
// one. A store truncates the value to bfloat16, unless compute_kernel_hw_startup
// chose dst_accumulation::float32, which keeps it whole.
class dst_row {
public:
  explicit constexpr dst_row(std::uint32_t row) noexcept : m_row(row) {}

  operator vfloat() const noexcept {
    vfloat value;
    detail::arc_sfpu_load(value.m_lreg, m_row);
    return value;
  }

  const dst_row &operator=(const vfloat &value) const noexcept {
    detail::arc_sfpu_store(value.m_lreg, m_row);
    return *this;
  }

private:
  std::uint32_t m_row;
};

class dst_rows {
public:
  constexpr dst_row operator[](std::uint32_t row) const noexcept { return dst_row(row); }
};

inline constexpr dst_rows dst_reg{};

// Calls face(row) once for each of the four faces of DST tile dst.
// dst_reg[row] to dst_reg[row + rows_per_face - 1] address the current face.
// tt-metal's SFPU_UNARY_CALL_NO_TEMPLATE_ARGS with VectorMode::RC does the
// same.
template <typename Face> void for_each_face(std::uint32_t dst, Face face) {
  detail::arc_sfpu_begin();
  for (std::uint32_t f = 0; f < detail::faces_per_tile; ++f) {
    face(dst * detail::rows_per_tile);
    detail::arc_sfpu_next_face();
  }
  detail::arc_sfpu_end();
}

// Calls face(in0, in1, out) once for each face of the DST tiles dst_in0,
// dst_in1, and dst_out. Each argument is the dst_reg row where that tile's
// current face starts, and the face spans rows_per_face rows from there.
// tt-metal's SFPU_BINARY_CALL_NO_TEMPLATE_ARGS with VectorMode::RC does the
// same.
template <typename Face>
void for_each_face(std::uint32_t dst_in0, std::uint32_t dst_in1, std::uint32_t dst_out, Face face) {
  detail::arc_sfpu_begin();
  for (std::uint32_t f = 0; f < detail::faces_per_tile; ++f) {
    face(dst_in0 * detail::rows_per_tile, dst_in1 * detail::rows_per_tile,
         dst_out * detail::rows_per_tile);
    detail::arc_sfpu_next_face();
  }
  detail::arc_sfpu_end();
}

} // namespace arc::sfpu
