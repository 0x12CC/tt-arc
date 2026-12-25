#pragma once

// SmolLM2-135M decode on the whole worker grid with the token loop on the
// device: one launch runs every prompt token and every generated token.
//
// Every core holds the residual x as a replicated row vector. Each core has
// one role per layer, and its reader streams that role's weights only, so it
// prefetches later layers' while other cores work. The layout constants
// below say which core has which role:
//
//   attention head h (9 cores)  norm, q, RoPE, attention over its kv head's
//                               K and V; owns attn tiles 2h, 2h + 1
//   down worker (n, s) (72)     K quarter s of down output tile n. Worker
//                               (n, 0) also owns O tile n and adds the other
//                               quarters' partials and the residual into x
//                               tile n. Workers (0-5, 1) first compute k or v
//                               of one kv head (kv cores).
//   gate/up j (48)              norm, silu(gate) * up for h tile j
//   hub (1)                     the hub of the all-gathers (grid.hpp) and of
//                               the argmax
//
// Per layer, six events, in the same order on every core:
//   0. kv cores -> k (after RoPE) or v to their kv head's three heads, and
//      the KV append in DRAM
//   1. heads -> attn (18 tiles, gathered)
//   2. O owners -> x += attn @ Wo (18 tiles, gathered)
//   3. gate/up -> h (48 tiles, each to its K quarter's down workers)
//   4. down workers (n, s > 0) -> partial to worker (n, 0)
//   5. down owners -> x += h @ Wd (18 tiles, gathered)
// Then, for a step that predicts a token, every core runs the final norm and
// its slice of the LM head, reduces its logits to (value, index), and sends
// that to the hub, which picks the token and multicasts it.
//
// The reuse rule of grid.hpp holds because each buffer's readers all send in
// a later event before the next write into it: x's readers are the heads
// and kv cores (events 0, 1), the O owners (2), the gate/up cores (3), and
// the down owners (5); attn's are the O owners (2); h's are the down workers
// (4, 5). The kv cores write the last position tile of their heads' kv
// buffers in event 0, which the heads' compute popped in the previous
// layer's event 1. The embedding goes to its own buffer, so the first
// layer's readers never race the last layer's gather.
//
// Norms run redundantly on each core that needs one, as a sum of squares
// and a scale r applied to the matvec's outputs (compute::norm_sum).
//
// Each head core reads its kv head's cache tiles, writes the new position's
// k and v from the kv cores into its own copy, and attends over that, so no
// head waits for the KV append in DRAM. From run_params::split_from position
// tiles on, helper gate and down cores take the earlier tiles
// (helpers_per_head).

#include "grid.hpp"

#include <arc/arc.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace smollm2::decode {

struct grid_reader;
struct grid_sync_kernel;
struct grid_compute;

using grid::cb_t;

inline constexpr std::uint32_t q_heads = 9;
inline constexpr std::uint32_t q_tiles = q_heads * head_tiles;
inline constexpr std::uint32_t k_tiles = kv_heads * head_tiles;
inline constexpr std::uint32_t down_split = 4;
inline constexpr std::uint32_t down_k = intermediate_tiles / down_split;
// The layout, in core index order: the hub, the heads, the down workers by
// K quarter, the gate/up cores. (Placing each K quarter's down workers in
// two rows of their own, so that h could reach each quarter by its own
// multicast to a disjoint rectangle, measured 2 us per layer slower.)
inline constexpr std::uint32_t hub_core = 0;
inline constexpr std::uint32_t head_first = 1;
inline constexpr std::uint32_t down_first = head_first + q_heads;
inline constexpr std::uint32_t gate_first = down_first + hidden_tiles * down_split;
inline constexpr std::uint32_t cores_needed = gate_first + intermediate_tiles;
static_assert(cores_needed == 130 && down_k % grid::compute_chunk == 0);
// sync::predict folds the cores' argmaxes in core order from the hub's own.
static_assert(hub_core == 0);

inline constexpr grid::owner_range head_owners{head_first, q_heads};

// From run_params::split_from position tiles on, each head shares its
// attention with helpers_per_head cores that are idle until x's O gather: five gate cores
// and four down workers of K quarters 2 and 3 (helper_core). A helper reads
// its own earlier position tiles of the cache, gets q from the head, and
// sends back e @ V and the row sum of e over its tiles (partial_tiles
// pages). The softmax subtracts no maximum, so the head adds these to its
// own and divides once. At 1024 positions, without helpers, the cache reads
// and the exp_tile per position tile took 100 of the head's 138 us per
// layer. Two O owners per head as well gained 1% at 1000 positions and
// nothing on average, so they stay out.
inline constexpr std::uint32_t gate_helpers = 5;
inline constexpr std::uint32_t down_helpers = 4;
inline constexpr std::uint32_t helpers_per_head = gate_helpers + down_helpers;
inline constexpr std::uint32_t partial_tiles = head_tiles + 1;
static_assert(q_heads * gate_helpers <= intermediate_tiles);
static_assert(q_heads * down_helpers == 2 * hidden_tiles);
// Helper j of head h: gate core gate_helpers * h + j, then down worker
// down_helpers * h + j - gate_helpers of quarters 2 and 3 in core order.
constexpr std::uint32_t helper_core(std::uint32_t h, std::uint32_t j) {
  return j < gate_helpers ? gate_first + gate_helpers * h + j
                          : down_first + 2 * hidden_tiles + down_helpers * h + j - gate_helpers;
}

// Whether the heads split their attention at `pos`: from split_from position
// tiles on, or never for 0.
constexpr bool split_at(std::uint32_t pos, std::uint32_t split_from) {
  return split_from != 0 && pos / 32 + 1 >= split_from;
}

// Position tiles [first, first + count).
struct tile_range {
  std::uint32_t first;
  std::uint32_t count;
};

// The position tiles that helper j attends over at `pos`, or for j equal to
// helpers_per_head those of the head itself, which keeps the last tile (the
// new position, under the causal mask). The shares are as even as the head's
// last tile allows; helpers with an empty share, always the last ones, take
// no part. Without a split the head takes every tile.
constexpr tile_range attention_share(std::uint32_t pos, bool split, std::uint32_t j) {
  const auto tiles = pos / 32 + 1;
  if (!split) {
    return j == helpers_per_head ? tile_range{0, tiles} : tile_range{0, 0};
  }
  const auto share = (tiles + helpers_per_head) / (helpers_per_head + 1);
  const auto clamp = [&](std::uint32_t t) { return t < tiles - 1 ? t : tiles - 1; };
  const auto first = clamp(j * share);
  return {first, (j == helpers_per_head ? tiles : clamp((j + 1) * share)) - first};
}

// The helpers that take part at `pos`: helpers 0 to this count - 1.
constexpr std::uint32_t active_helpers(std::uint32_t pos, bool split) {
  std::uint32_t n = 0;
  for (std::uint32_t j = 0; j < helpers_per_head; ++j) {
    n += attention_share(pos, split, j).count != 0 ? 1 : 0;
  }
  return n;
}
// The core that computes k (or v) of kv head g.
constexpr std::uint32_t kv_core_of(std::uint32_t g, bool v) {
  return down_first + hidden_tiles + 2 * g + (v ? 1 : 0);
}
inline constexpr grid::owner_range o_owners{down_first, hidden_tiles};

inline constexpr std::uint32_t sequence_words = max_positions;
inline constexpr std::uint32_t debug_pages = (layers + 1) * hidden_tiles;
// Timing page 0: the hub's wall clock at the start, then after each step.
// Page 1 + i: core i's wall clock at each trace point (trace_point) of the
// traced step, trace_points per layer, then the LM head's.
inline constexpr std::uint32_t timing_words = 1024;
enum trace_point : std::uint32_t {
  layer_start,
  norm_sum,   // head: compute has the norm's sum of squares
  kv_ready,   // head: KV tiles built (the kv cores' k and v arrived)
  score_sum,  // head: compute has the softmax sum
  attn_ready, // head: its attn tiles are packed
  attn_done,  // event 1
  o_ready,    // O owner: x tile packed
  o_done,     // event 2
  gate_sum,   // gate: the norm's sum of squares
  h_ready,    // gate: h tile packed
  h_done,     // event 3
  partials,   // down: partial sent, or the owner's partials arrived
  down_ready, // down owner: x tile packed
  down_done,  // event 5
  q_sent,     // head: q sent to the helpers, if any
  q_in,       // helper: q arrived
  partial_in, // helper: partials sent to the head
  trace_points,
};
enum lm_point : std::uint32_t { lm_start, lm_sum, lm_argmax, lm_done, lm_points };
inline constexpr std::uint32_t no_position = 0xffffffff;

struct role {
  enum kind_t : std::uint32_t { none, head, down, gate };
  kind_t kind;
  // Head h, down output tile n, or gate/up tile j.
  std::uint32_t unit;
  // Down: the K quarter.
  std::uint32_t part;

  constexpr bool o_owner() const { return kind == down && part == 0; }
  // Six down workers of K quarter 1 also compute k or v of one kv head,
  // for that kv head's three attention cores, before their down work.
  constexpr bool kv_core() const { return kind == down && part == 1 && unit < 2 * kv_heads; }
  constexpr std::uint32_t kv_head() const { return unit / 2; }
  constexpr bool is_v() const { return unit % 2 != 0; }
  // Reads the embedding: the first layer's norm or residual.
  constexpr bool embeds() const { return kind == head || o_owner() || kv_core(); }
  // A core that helps head helped_head() with attention, as helper
  // helper_index() (helper_core).
  constexpr bool helper() const {
    return (kind == gate && unit < q_heads * gate_helpers) || (kind == down && part >= 2);
  }
  constexpr std::uint32_t down_rank() const { return (part - 2) * hidden_tiles + unit; }
  constexpr std::uint32_t helped_head() const {
    return kind == gate ? unit / gate_helpers : down_rank() / down_helpers;
  }
  constexpr std::uint32_t helper_index() const {
    return kind == gate ? unit % gate_helpers : gate_helpers + down_rank() % down_helpers;
  }
};

// A core's part in attention at one position: a head's own position tiles
// and how many helpers take part, a helper's tiles, which may be none, or
// for a kv core its heads' tiles.
// The cores work it out once per step, outside the layers' critical path.
struct attention_plan {
  tile_range tiles;
  std::uint32_t helpers;
};

constexpr attention_plan plan_of(const role &r, std::uint32_t pos, std::uint32_t split_from) {
  const bool split = split_at(pos, split_from);
  if (r.kind == role::head) {
    return {attention_share(pos, split, helpers_per_head), active_helpers(pos, split)};
  }
  if (r.helper()) {
    return {attention_share(pos, split, r.helper_index()), 0};
  }
  // A kv core sends the heads their last tile (send_kv).
  if (r.kv_core()) {
    return {attention_share(pos, split, helpers_per_head), 0};
  }
  return {{0, 0}, 0};
}

constexpr role role_of(std::uint32_t core) {
  if (core >= head_first && core < down_first) {
    return {role::head, core - head_first, 0};
  }
  if (core >= down_first && core < gate_first) {
    return {role::down, (core - down_first) % hidden_tiles, (core - down_first) / hidden_tiles};
  }
  if (core >= gate_first && core < cores_needed) {
    return {role::gate, core - gate_first, 0};
  }
  return {role::none, 0, 0};
}

constexpr bool helpers_match_roles() {
  for (std::uint32_t h = 0; h < q_heads; ++h) {
    for (std::uint32_t j = 0; j < helpers_per_head; ++j) {
      const auto r = role_of(helper_core(h, j));
      if (!r.helper() || r.helped_head() != h || r.helper_index() != j) {
        return false;
      }
    }
  }
  return true;
}
static_assert(helpers_match_roles());

// The DRAM buffers of a run. The host loads the weights once and zeroes the
// caches before each run.
struct grid_model {
  arc::buffer<bf16> wqkv;
  arc::buffer<bf16> wo;
  arc::buffer<bf16> wgu;
  arc::buffer<bf16> wd;
  arc::buffer<bf16> lm_head;
  arc::buffer<bf16> embed;
  arc::buffer<bf16> rope;
  arc::buffer<bf16> ones;
  arc::buffer<bf16> k_cache;
  arc::buffer<bf16> v_cache;
  // The logits of the dump step, as vocab_tiles row-vector tiles.
  arc::buffer<bf16> logits;
  // The dump step's residual after each layer l at pages l * 18 onwards,
  // then the final normed vector.
  arc::buffer<bf16> debug;
  // Page 0: the token at each position the host knows. Page 1: the argmax
  // of each step that runs the LM head.
  arc::buffer<std::uint32_t> sequence;
  // Two pages of timing_words.
  arc::buffer<std::uint32_t> timing;
};

// One launch: steps at positions 0 to steps - 1. The step at pos takes
// token first_token at 0, else known[pos] if pos < known, else the previous
// step's argmax.
struct run_params {
  std::uint32_t first_token;
  std::uint32_t steps;
  std::uint32_t known;
  std::uint32_t lm_head_from;
  std::uint32_t layers;
  std::uint32_t dump_pos;
  std::uint32_t trace_pos;
  // Position tiles from which the heads split attention (split_at).
  std::uint32_t split_from;

  std::uint32_t score_pages() const { return (steps - 1) / 32 + 1; }
};

// The norm's and the softmax's scalars, in integer arithmetic for the sync
// RISC, which has no FPU. They are accurate to about 2^-24, so compute
// applies them without Newton steps (compute::scale_tiles). Each SFPU operation is a call on the
// math TRISC and those steps were most of a pass, while the sync RISC is idle during the matmuls
// that precede the pass.
namespace scalar_bits {

// Float32 bits of (m / 2^31) * 2^e, for m with bit 31 set, rounded to 24
// bits, half up.
constexpr std::uint32_t float_from(std::uint32_t m, std::int32_t e) {
  std::uint32_t mantissa = m >> 8;
  if ((m & 0x80) != 0) {
    ++mantissa;
  }
  if ((mantissa >> 24) != 0) {
    mantissa >>= 1;
    ++e;
  }
  return static_cast<std::uint32_t>(e + 127) << 23 | (mantissa & 0x7fffff);
}

// For v other than 0.
constexpr std::int32_t leading_zeros(std::uint64_t v) { return __builtin_clzll(v); }

// Float32 bits of 1 / v, for the bf16 bits of a positive normal v. Up to
// 2^-24 off, from the truncated division.
constexpr std::uint32_t reciprocal(bf16 v) {
  const std::int32_t exponent = (v >> 7) & 0xff;
  const std::uint32_t m = 0x80 | (v & 0x7f); // v = m * 2^(exponent - 134)
  // 1 / v = q * 2^(102 - exponent), q in (2^24, 2^25).
  const std::uint32_t q = 0xffffffff / m;
  const std::int32_t s = leading_zeros(q) - 32;
  return float_from(q << s, 133 - exponent - s);
}

// rsqrt(f) at the middle of each quarter of [1, 4), times 2^31: within 6% of
// rsqrt over the quarter.
inline constexpr std::uint32_t rsqrt_seed[] = {2024667000, 1831380208, 1684624773, 1568300315,
                                               1473161629, 1393471397, 1325455684, 1266516759,
                                               1214800200, 1168942037, 1127913670, 1090922784};

// eps * 2^48, rounded.
inline constexpr std::uint32_t eps_q48 =
    static_cast<std::uint32_t>(static_cast<double>(rms_norm_eps) * 281474976710656.0 + 0.5);
static_assert(hidden == 576);

// Float32 bits of rsqrt(sum / 576 + eps), for the bf16 bits of a
// non-negative sum.
// Float32 bits of rsqrt(a * 2^ea + eps), for a below 2^32.
constexpr std::uint32_t rsqrt_plus_eps(std::uint32_t a, std::int32_t ea) {
  constexpr std::int32_t eb = -48;
  std::uint64_t y = 0; // y * 2^ey = sum / 576 + eps
  std::int32_t ey = 0;
  if (ea >= eb) {
    const auto d = ea - eb;
    y = a + (d < 64 ? std::uint64_t{eps_q48} >> d : 0);
    ey = ea;
  } else {
    const auto d = eb - ea;
    y = (d < 64 ? std::uint64_t{a} >> d : 0) + eps_q48;
    ey = eb;
  }
  // y * 2^ey = f * 2^k, f in [1, 4), k even; f_q30 = f * 2^30.
  std::int32_t top = 63 - leading_zeros(y);
  std::int32_t k = top + ey;
  if ((k & 1) != 0) {
    --top;
    --k;
  }
  const auto f_q30 = static_cast<std::uint32_t>(top >= 30 ? y >> (top - 30) : y << (30 - top));
  // Newton steps x = x (3 - f x^2) / 2 on x = rsqrt(f) in (0.5, 1], times
  // 2^31: 6% -> 5e-3 -> 4e-5 -> 3e-9.
  std::uint32_t x = rsqrt_seed[(f_q30 >> 28) - 4];
  for (std::uint32_t step = 0; step < 3; ++step) {
    const auto x2 = static_cast<std::uint32_t>((std::uint64_t{x} * x) >> 31);
    const auto fx2 = static_cast<std::uint32_t>((std::uint64_t{f_q30} * x2) >> 30);
    const std::uint32_t t_q30 = (3u << 30) - (fx2 >> 1);
    x = static_cast<std::uint32_t>((std::uint64_t{x} * t_q30) >> 31);
  }
  const std::int32_t s = leading_zeros(x) - 32;
  return float_from(x << s, -s - k / 2);
}

// Float32 bits of rsqrt(sum / 576 + eps), for the bf16 bits of a
// non-negative sum.
constexpr std::uint32_t norm_rsqrt(bf16 sum) {
  const std::int32_t exponent = (sum >> 7) & 0xff;
  // sum / 576 = a * 2^(exponent - 164), as sum = m * 2^(exponent - 134) and
  // 576 = 9 * 64.
  const std::uint32_t a = exponent == 0 ? 0 : (std::uint32_t{0x80u | (sum & 0x7fu)} << 24) / 9;
  return rsqrt_plus_eps(a, exponent - 164);
}

// Sums of squares in fixed point with 28 fraction bits: exact for the
// squares of bf16 values from 2^-7 to 2^16 in magnitude (m^2 for an 8-bit
// significand m is 16 bits), rounded below that, and without overflow up to
// a sum of 2^36.
inline constexpr std::int32_t square_fraction_bits = 28;

// The sum of squares of `count` bf16 values.
constexpr std::uint64_t sum_of_squares(const volatile std::uint16_t *values, std::uint32_t count) {
  std::uint64_t sum = 0;
  for (std::uint32_t i = 0; i < count; ++i) {
    const std::uint32_t v = values[i];
    const std::int32_t exponent = (v >> 7) & 0xff;
    if (exponent == 0) {
      continue;
    }
    const std::uint32_t m = 0x80 | (v & 0x7f);
    // v^2 = m^2 * 2^(2 exponent - 268), so the shift into fixed point:
    const std::int32_t shift = 2 * exponent - 268 + square_fraction_bits;
    if (shift >= 0) {
      sum += std::uint64_t{m * m} << (shift < 44 ? shift : 44);
    } else if (shift > -16) {
      sum += (m * m + (1u << (-shift - 1))) >> -shift;
    }
  }
  return sum;
}

// Float32 bits of rsqrt(sum / 576 + eps), for a sum_of_squares total.
constexpr std::uint32_t norm_rsqrt_of(std::uint64_t sum) {
  if (sum == 0) {
    return rsqrt_plus_eps(0, -164);
  }
  // sum = t * 2^(32 - s - 24) with t's bit 31 set; / 576 = t / 9 / 64.
  const std::int32_t s = leading_zeros(sum);
  const auto t = static_cast<std::uint32_t>((sum << s) >> 32);
  return rsqrt_plus_eps(t / 9, 32 - s - square_fraction_bits - 6);
}

// The bf16 bits of hi and lo with hi + lo = the positive float32 `bits` to
// 2^-16: hi truncates, and lo rounds the rest.
struct split {
  bf16 hi;
  bf16 lo;
};
constexpr split split_bf16(std::uint32_t bits) {
  const auto hi = static_cast<bf16>(bits >> 16);
  const std::uint32_t rest = bits & 0xffff;
  if (rest == 0) {
    return {hi, 0};
  }
  const std::int32_t exponent = static_cast<std::int32_t>(bits >> 23 & 0xff);
  const std::int32_t s = leading_zeros(rest) - 32;
  // rest * 2^(exponent - 150), as rest / 2^31 * 2^(exponent - 119 - s)
  const std::uint32_t lo = float_from(rest << s, exponent - 119 - s);
  return {hi, static_cast<bf16>((lo + 0x8000) >> 16)};
}

} // namespace scalar_bits

// ---- data movement ----

namespace device {

template <typename T> volatile std::uint32_t *l1_words(T *pointer) {
  return reinterpret_cast<volatile std::uint32_t *>(pointer);
}
template <typename T> volatile std::uint16_t *l1_halves(T *pointer) {
  return reinterpret_cast<volatile std::uint16_t *>(pointer);
}
template <typename T> std::uint32_t address_of(T *pointer) {
  return static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(pointer));
}

// An accessor for the one page at L1 address `address` on this core.
inline arc::accessor<bf16> local_page(std::uint32_t address) {
  return {.descriptor = {.base_address = address, .page_bytes = tile_bytes}};
}

// Writes `row` (32 * tile_count bf16 values, two per word) into row 0 of
// `tile_count` tiles and zeroes rows 1-31.
inline void scatter_row(const volatile std::uint32_t *row, volatile std::uint32_t *tiles,
                        std::uint32_t tile_count) {
  for (std::uint32_t t = 0; t < tile_count; ++t) {
    volatile std::uint32_t *tile = tiles + t * (tile_elements / 2);
    for (std::uint32_t i = 0; i < tile_elements / 2; ++i) {
      tile[i] = 0;
    }
    for (std::uint32_t w = 0; w < 16; ++w) {
      tile[row0_word(w)] = row[t * 16 + w];
    }
  }
}

struct argmax_state {
  // Below every key logit_key returns.
  std::int32_t key = -0x7fffffff - 1;
  std::uint32_t index = 0;
};

// An order key for the logit hi + lo, from the bf16 bits of its high part
// and of the rest (compute::scale_split): the high part decides unless it
// ties, as |lo| is below half of hi's last place.
constexpr std::int32_t logit_key(std::uint32_t hi, std::uint32_t lo) {
  return bf16_order_key(hi) * 0x10000 + bf16_order_key(lo);
}

// Folds row 0 of one logits tile and of its rest tile, whose column c is
// token first + c, into `best`. Strictly greater wins, so a tie keeps the
// lowest token id, as torch.argmax does.
inline void argmax_row0(const volatile std::uint32_t *tile, const volatile std::uint32_t *rest,
                        std::uint32_t first, argmax_state &best) {
  for (std::uint32_t w = 0; w < 16; ++w) {
    const std::uint32_t word = tile[row0_word(w)];
    const std::uint32_t rest_word = rest[row0_word(w)];
    for (std::uint32_t half = 0; half < 2; ++half) {
      const std::uint32_t bits = half == 0 ? word & 0xffff : word >> 16;
      const std::uint32_t rest_bits = half == 0 ? rest_word & 0xffff : rest_word >> 16;
      const auto key = logit_key(bits, rest_bits);
      if (key > best.key) {
        best = {.key = key, .index = first + 2 * w + half};
      }
    }
  }
}

} // namespace device

namespace reader {

struct cbs {
  cb_t ones;
  cb_t rope;
  cb_t weights;
};

struct sources {
  arc::accessor<bf16> wqkv;
  arc::accessor<bf16> wo;
  arc::accessor<bf16> wgu;
  arc::accessor<bf16> wd;
  arc::accessor<bf16> lm_head;
  arc::accessor<bf16> rope;
  arc::accessor<bf16> ones;
};

// This core's weights for one layer, in the order compute takes them.
inline void layer(const cbs &c, const sources &s, const role &r, std::uint32_t l,
                  std::uint32_t &back) {
  using grid::device::stream_pages;
  if (r.kind == role::head) {
    stream_pages(s.wqkv, wqkv_page(l, r.unit * head_tiles, 0), head_tiles * hidden_tiles, c.weights,
                 back);
  } else if (r.kind == role::down) {
    if (r.kv_core()) {
      const auto first = q_tiles + (r.is_v() ? k_tiles : 0) + r.kv_head() * head_tiles;
      stream_pages(s.wqkv, wqkv_page(l, first, 0), head_tiles * hidden_tiles, c.weights, back);
    }
    if (r.part == 0) {
      stream_pages(s.wo, wo_page(l, r.unit, 0), hidden_tiles, c.weights, back);
    }
    stream_pages(s.wd, wd_page(l, r.unit, r.part * down_k), down_k, c.weights, back);
  } else if (r.kind == role::gate) {
    stream_pages(s.wgu, wgu_page(l, r.unit, 0, 0), 2 * hidden_tiles, c.weights, back);
  }
}

inline void run(const cbs &c, const sources &s, const run_params &p) {
  const auto me = arc::this_core();
  const auto r = role_of(me.index);
  const auto mine = grid::slice_of(vocab_tiles, me.count, me.index);
  arc::cb_reserve_back(c.ones, 1);
  arc::noc_async_read_page(0, s.ones, c.ones);
  arc::noc_async_read_barrier();
  arc::cb_push_back(c.ones, 1);
  std::uint32_t back = 0;
  for (std::uint32_t pos = 0; pos < p.steps; ++pos) {
    if (r.kind == role::head || (r.kv_core() && !r.is_v())) {
      arc::cb_reserve_back(c.rope, 3);
      for (std::uint32_t j = 0; j < 3; ++j) {
        arc::noc_async_read_page(rope_page(pos, j), s.rope, c.rope, j);
      }
      arc::noc_async_read_barrier();
      arc::cb_push_back(c.rope, 3);
    }
    for (std::uint32_t l = 0; l < p.layers; ++l) {
      layer(c, s, r, l, back);
    }
    if (pos >= p.lm_head_from && mine.count != 0) {
      grid::device::stream_pages(s.lm_head, lm_head_page(mine.first, 0), mine.count * hidden_tiles,
                                 c.weights, back);
    }
  }
}

} // namespace reader

namespace sync {

struct cbs {
  cb_t embed_row;
  cb_t embed;
  cb_t x;
  cb_t x_pack;
  cb_t attn;
  cb_t attn_pack;
  cb_t h;
  cb_t h_pack;
  cb_t sum_dm;
  cb_t scalar;
  cb_t mask;
  cb_t kv_out;
  cb_t kv_scratch;
  cb_t kv;
  cb_t q;
  cb_t q_out;
  cb_t attn_partials;
  cb_t attn_partial_out;
  cb_t partials;
  cb_t partial_out;
  cb_t logits;
  cb_t logits_rest;
  cb_t dump;
  arc::circular_buffer<std::uint32_t> sequence;
  arc::circular_buffer<std::uint32_t> timing;
};

struct targets {
  arc::accessor<bf16> embed;
  arc::accessor<bf16> k_cache;
  arc::accessor<bf16> v_cache;
  arc::accessor<bf16> logits;
  arc::accessor<bf16> debug;
  arc::accessor<std::uint32_t> sequence;
  arc::accessor<std::uint32_t> timing;
};

// Where a core notes the traced step's times, or nowhere.
struct clock {
  volatile std::uint32_t *trace = nullptr;
  std::uint32_t base = 0;

  void mark(std::uint32_t point) {
    if (trace != nullptr) {
      trace[base + point] = grid::wall_clock();
    }
  }
};

// Turns the sum at the front of sum_dm into a norm's or a softmax's scalar
// (scalar_bits) and hands it to compute as one page: tile rows 0-3 hold its
// bf16 high part and rows 4-7 the rest, in faces 0 and 1. Rows 4-7 sit two
// SFPU rows after rows 0-3 at the same lanes, so compute adds the parts in
// the pass that applies the scalar (compute::scale_tiles). Compute runs its
// matmuls meanwhile and needs the page only after them.
inline void write_scalar_page(const cbs &c, std::uint32_t bits) {
  const auto parts = scalar_bits::split_bf16(bits);
  const std::uint32_t hi = parts.hi;
  const std::uint32_t lo = parts.lo;
  arc::cb_reserve_back(c.scalar, 1);
  volatile std::uint32_t *page = device::l1_words(arc::get_write_ptr(c.scalar));
  for (std::uint32_t face = 0; face < 2; ++face) {
    // 16 values per tile row, two per word: 32 words per four rows.
    for (std::uint32_t w = 0; w < 32; ++w) {
      page[face * 128 + w] = hi | hi << 16;
      page[face * 128 + 32 + w] = lo | lo << 16;
    }
  }
  arc::cb_push_back(c.scalar, 1);
}

template <std::uint32_t (*scalar_of)(bf16)> void write_scalar(const cbs &c) {
  arc::cb_wait_front(c.sum_dm, 1);
  const bf16 sum = arc::get_read_ptr(c.sum_dm)[0];
  arc::cb_pop_front(c.sum_dm, 1);
  write_scalar_page(c, scalar_of(sum));
}

// Where in an x tile its owner puts the tile's sum of squares: tile row 1,
// columns 0-3 of face 0 (words 8 and 9), which the row-0 gather carries and
// no operation reads into row 0.
inline constexpr std::uint32_t square_sum_word = 8;

// An O or down owner's share of the next norm: the sum of squares of row 0
// of its x tile, which compute has packed, into the tile's row 1. Each core
// that norms x then adds 18 numbers (write_norm_of_x) instead of running 18
// multiplies, a pack, and a matmul on compute, which took about 4 us per
// norm on the head and gate/up path. The sums take this RISC about 0.5 us.
inline void stamp_square_sum(const cbs &c, std::uint32_t tile) {
  const auto address = c.x.descriptor.storage.base_address + tile * tile_bytes;
  const auto *row = reinterpret_cast<const volatile std::uint16_t *>(address);
  // Row 0 is the first 16 values of faces 0 and 1.
  const auto sum =
      scalar_bits::sum_of_squares(row, 16) + scalar_bits::sum_of_squares(row + 256, 16);
  auto *words = reinterpret_cast<volatile std::uint32_t *>(address);
  words[square_sum_word] = static_cast<std::uint32_t>(sum);
  words[square_sum_word + 1] = static_cast<std::uint32_t>(sum >> 32);
  // The gather's NoC write reads these words from L1.
#if defined(__riscv)
  asm volatile("fence iorw, iorw" ::: "memory");
#endif
}

// The norm's scale for x from its owners' sums (stamp_square_sum), to
// compute, once x's gather has landed.
inline void write_norm_of_x(const cbs &c) {
  const auto *words =
      reinterpret_cast<const volatile std::uint32_t *>(c.x.descriptor.storage.base_address);
  std::uint64_t sum = 0;
  for (std::uint32_t t = 0; t < hidden_tiles; ++t) {
    const auto *tile = words + t * (tile_bytes / 4);
    sum += tile[square_sum_word] | std::uint64_t{tile[square_sum_word + 1]} << 32;
  }
  write_scalar_page(c, scalar_bits::norm_rsqrt_of(sum));
}

// The token's embed.bin row, scattered into row 0 of 18 tiles.
inline void embed(const cbs &c, const targets &t, std::uint32_t token) {
  arc::cb_reserve_back(c.embed_row, 1);
  arc::noc_async_read_page(token, t.embed, c.embed_row);
  arc::noc_async_read_barrier();
  arc::cb_push_back(c.embed_row, 1);
  arc::cb_wait_front(c.embed_row, 1);
  arc::cb_reserve_back(c.embed, hidden_tiles);
  device::scatter_row(device::l1_words(arc::get_read_ptr(c.embed_row)),
                      device::l1_words(arc::get_write_ptr(c.embed)), hidden_tiles);
  arc::cb_push_back(c.embed, hidden_tiles);
  arc::cb_pop_front(c.embed_row, 1);
}

// Writes column s of K^T tiles `kt` (two, dt = 0 and 1) from the k row
// vector tiles `k`, or row s of V tiles from v: DESIGN.md "KV cache". Both
// read the row a word (two values) at a time, and write_v_row also writes
// words, as each face row is 16 contiguous values.
inline void write_k_column(volatile std::uint16_t *kt, const volatile std::uint16_t *k,
                           std::uint32_t s) {
  const auto *from = reinterpret_cast<const volatile std::uint32_t *>(k);
  for (std::uint32_t dt = 0; dt < head_tiles; ++dt) {
    for (std::uint32_t w = 0; w < 16; ++w) {
      const std::uint32_t pair = from[dt * tile_elements / 2 + row0_word(w)];
      kt[dt * tile_elements + tile_index(2 * w, s)] = static_cast<std::uint16_t>(pair);
      kt[dt * tile_elements + tile_index(2 * w + 1, s)] = static_cast<std::uint16_t>(pair >> 16);
    }
  }
}
inline void write_v_row(volatile std::uint16_t *vt, const volatile std::uint16_t *v,
                        std::uint32_t s) {
  const auto *from = reinterpret_cast<const volatile std::uint32_t *>(v);
  auto *to = reinterpret_cast<volatile std::uint32_t *>(vt);
  for (std::uint32_t dt = 0; dt < head_tiles; ++dt) {
    for (std::uint32_t half = 0; half < 2; ++half) {
      const auto row = dt * tile_elements / 2 + tile_index(s, 16 * half) / 2;
      const auto row0 = dt * tile_elements / 2 + row0_word(8 * half);
      for (std::uint32_t w = 0; w < 8; ++w) {
        to[row + w] = from[row0 + w];
      }
    }
  }
}

// A kv core's part of event 0 for the token at `pos`, in two calls. First,
// at the layer's start, fetch_kv_tiles reads the two cache tiles that hold
// `pos`. Then send_kv writes the token's k (after RoPE) or v into them, sends
// them to the last position tile of its kv head's three attention cores' kv
// buffers (read_kv), adds 1 to its flag on each, and writes them back to the
// cache. `tiles` is the heads' count of position tiles and `count` this
// launch's number of layers so far, this one included. The heads used to
// receive the row and write it in themselves: 2.0 us of their sync RISC's
// time per layer, against one column or row here, on the k and v cores at
// once. The append need not land before the attention cores read the
// cache, as the heads take this tile from here; this core's next
// noc_semaphore_set_remote, in event 4, waits for it, long before the next
// step reads it.
inline void fetch_kv_tiles(const cbs &c, const targets &t, const role &r, std::uint32_t l,
                           std::uint32_t pos) {
  const auto st = pos / 32;
  // send_kv's noc_async_writes_flushed lets this reuse the pages.
  arc::cb_reserve_back(c.kv_scratch, head_tiles);
  for (std::uint32_t dt = 0; dt < head_tiles; ++dt) {
    if (r.is_v()) {
      arc::noc_async_read_page(v_cache_page(l, r.kv_head(), st, dt), t.v_cache, c.kv_scratch, dt);
    } else {
      arc::noc_async_read_page(k_cache_page(l, r.kv_head(), dt, st), t.k_cache, c.kv_scratch, dt);
    }
  }
}

inline void send_kv(const grid::grid_sync &g, const cbs &c, const targets &t, const role &r,
                    std::uint32_t l, std::uint32_t pos, std::uint32_t tiles, std::uint32_t count) {
  const auto kv = r.kv_head();
  arc::cb_wait_front(c.kv_out, head_tiles);
  arc::noc_async_read_barrier();
  bf16 *scratch = arc::get_write_ptr(c.kv_scratch);
  const volatile std::uint16_t *row = device::l1_halves(arc::get_read_ptr(c.kv_out));
  if (r.is_v()) {
    write_v_row(device::l1_halves(scratch), row, pos % 32);
  } else {
    write_k_column(device::l1_halves(scratch), row, pos % 32);
  }
#if defined(__riscv)
  asm volatile("fence iorw, iorw" ::: "memory");
#endif
  const auto from = device::address_of(scratch);
  const auto to = c.kv.descriptor.storage.base_address +
                  ((r.is_v() ? 2 * tiles : 0) + 2 * (tiles - 1)) * tile_bytes;
  for (std::uint32_t i = 0; i < 3; ++i) {
    const auto head = grid::device::core_of(g, head_first + 3 * kv + i);
    arc::noc_async_write(reinterpret_cast<const volatile void *>(from), head.x, head.y, to,
                         head_tiles * tile_bytes);
  }
  arc::noc_async_write_barrier();
  const auto own = grid::device::flag(g, arc::this_core().index);
  for (std::uint32_t i = 0; i < 3; ++i) {
    const auto head = grid::device::core_of(g, head_first + 3 * kv + i);
    arc::noc_semaphore_inc(own, head.x, head.y, 1);
  }

  const auto st = pos / 32;
  const auto &cache = r.is_v() ? t.v_cache : t.k_cache;
  for (std::uint32_t dt = 0; dt < head_tiles; ++dt) {
    const auto page = r.is_v() ? v_cache_page(l, kv, st, dt) : k_cache_page(l, kv, dt, st);
    arc::noc_async_write_page(page, cache, device::local_page(from + dt * tile_bytes));
  }
  arc::noc_async_writes_flushed();
  arc::cb_push_back(c.kv_scratch, head_tiles);
  arc::cb_wait_front(c.kv_scratch, head_tiles);
  arc::cb_pop_front(c.kv_scratch, head_tiles);
  arc::cb_pop_front(c.kv_out, head_tiles);
}

// The KV tiles of kv head `kv_head` that a head or a helper attends over:
// for the T position tiles of `share`, K^T (first + i, dt) at page 2 i + dt,
// then V (first + i, dt) at 2 T + 2 i + dt. read_kv starts the cache reads,
// except for a head's last tile, which holds this token: the kv cores send
// that one (send_kv), and build_kv waits for both.
inline void read_kv(const cbs &c, const targets &t, std::uint32_t l, std::uint32_t kv_head,
                    tile_range share, bool head) {
  const auto tiles = share.count;
  arc::cb_reserve_back(c.kv, static_cast<std::uint32_t>(c.kv.page_count()));
  for (std::uint32_t i = 0; i < tiles - (head ? 1 : 0); ++i) {
    const auto st = share.first + i;
    for (std::uint32_t dt = 0; dt < head_tiles; ++dt) {
      arc::noc_async_read_page(k_cache_page(l, kv_head, dt, st), t.k_cache, c.kv, 2 * i + dt);
      arc::noc_async_read_page(v_cache_page(l, kv_head, st, dt), t.v_cache, c.kv,
                               2 * tiles + 2 * i + dt);
    }
  }
}

// Finishes a head's read_kv: waits for its reads and the kv cores' tiles,
// and hands the pages to compute. The whole buffer is pushed, as compute
// waits for all of it.
inline void build_kv(const grid::grid_sync &g, const cbs &c, std::uint32_t h, std::uint32_t count) {
  arc::noc_async_read_barrier();
  grid::device::wait_flag(g, kv_core_of(h / 3, false), count);
  grid::device::wait_flag(g, kv_core_of(h / 3, true), count);
  arc::cb_push_back(c.kv, static_cast<std::uint32_t>(c.kv.page_count()));
}

// Sends head h's q (after RoPE), which compute packs into q_out, into the q
// buffer of its first `helpers` helpers, and adds 1 to this head's flag on
// each: one wait for all the writes, then increments, which do not wait.
// Whole tiles and a signal_core per helper, which waits for its own
// acknowledgement, took 6.7 us for eight helpers at 1024 positions; this
// takes 3.3. (A multicast of q from every head to the helpers' rows instead
// slowed the attn gather from 3.5 to 12.5 us.)
inline void send_q(const grid::grid_sync &g, const cbs &c, std::uint32_t h, std::uint32_t helpers,
                   clock &time) {
  arc::cb_wait_front(c.q_out, head_tiles);
  const auto from = arc::get_read_ptr(c.q_out);
  // Each use of q fills the whole buffer, so its pages start at its base.
  const auto to = c.q.descriptor.storage.base_address;
  // Only tile row 0 of q matters (grid.hpp all_gather), so one write
  // per helper ends after the last tile's row 0: fewer, longer writes took
  // less time than one per tile.
  for (std::uint32_t j = 0; j < helpers; ++j) {
    const auto helper = grid::device::core_of(g, helper_core(h, j));
    arc::noc_async_write(from, helper.x, helper.y, to,
                         (head_tiles - 1) * tile_bytes + grid::row0_bytes);
  }
  arc::noc_async_write_barrier();
  const auto own = grid::device::flag(g, head_first + h);
  for (std::uint32_t j = 0; j < helpers; ++j) {
    const auto helper = grid::device::core_of(g, helper_core(h, j));
    arc::noc_semaphore_inc(own, helper.x, helper.y, 1);
  }
  arc::cb_pop_front(c.q_out, head_tiles);
}

// Event 3. Down worker (n, s) reads only h tiles [s * down_k, (s + 1) *
// down_k), so gate core j writes tile row 0 of its tile straight to the 18
// down workers of quarter j / down_k, and each down worker waits for its
// quarter's down_k gate cores. This took the step from 1.477 to 1.424 ms
// at position 68 against a hub all-gather of all 48 tiles to every core.
// Each gate core counts its sends on each receiver in its own flag slot
// there, as send_q does: `count` is this launch's number of layers so far,
// this one included. Most of the gate core's 4.9 us here is the 36 NoC
// commands, about 0.13 us each.
inline void scatter_h(const grid::grid_sync &g, const cbs &c, const role &r, std::uint32_t count) {
  const auto pages = static_cast<std::uint32_t>(c.h.page_count());
  arc::cb_reserve_back(c.h, pages);
  if (r.kind == role::gate) {
    arc::cb_wait_front(c.h_pack, pages);
    const auto address = c.h.descriptor.storage.base_address + r.unit * tile_bytes;
    const auto first = down_first + r.unit / down_k * hidden_tiles;
    for (std::uint32_t n = 0; n < hidden_tiles; ++n) {
      const auto to = grid::device::core_of(g, first + n);
      arc::noc_async_write(reinterpret_cast<const volatile void *>(address), to.x, to.y, address,
                           grid::row0_bytes);
    }
    arc::noc_async_write_barrier();
    const auto own = grid::device::flag(g, gate_first + r.unit);
    for (std::uint32_t n = 0; n < hidden_tiles; ++n) {
      const auto to = grid::device::core_of(g, first + n);
      arc::noc_semaphore_inc(own, to.x, to.y, 1);
    }
    arc::cb_pop_front(c.h_pack, pages);
  } else if (r.kind == role::down) {
    for (std::uint32_t j = 0; j < down_k; ++j) {
      arc::noc_semaphore_wait_min(grid::device::flag(g, gate_first + r.part * down_k + j), count);
    }
  }
  arc::cb_push_back(c.h, pages);
}

// A helper's part of its head's attention in layer l: takes q from the head,
// the `q_count`th this launch (send_q), and sends compute's partials, tile
// row 0 of each, to the head's attn_partials at its own index. Its share of
// the cache comes from read_kv here if `read`, else from the call for layer
// l - 1, which with `next` starts layer l + 1's reads once it has sent its
// partials: a helper's tiles hold earlier positions only, which no layer of
// this step writes, and reading them during the rest of the layer keeps the
// reads of 72 helpers at once, about 12 us at 1024 positions, off the path
// to the head.
inline void help_head(const grid::grid_sync &g, const cbs &c, const targets &t, const role &r,
                      std::uint32_t l, tile_range share, bool read, bool next, std::uint32_t phase,
                      std::uint32_t q_count, clock &time) {
  const auto h = r.helped_head();
  if (read) {
    read_kv(c, t, l, h / 3, share, false);
  }
  arc::cb_reserve_back(c.q, head_tiles);
  grid::device::wait_flag(g, head_first + h, q_count);
  time.mark(q_in);
  arc::cb_push_back(c.q, head_tiles);
  arc::noc_async_read_barrier();
  arc::cb_push_back(c.kv, static_cast<std::uint32_t>(c.kv.page_count()));

  arc::cb_wait_front(c.attn_partial_out, partial_tiles);
  const auto head = grid::device::core_of(g, head_first + h);
  const auto from = arc::get_read_ptr(c.attn_partial_out);
  const auto to = c.attn_partials.descriptor.storage.base_address +
                  r.helper_index() * partial_tiles * tile_bytes;
  // Only tile row 0 matters (grid.hpp all_gather), but one write that
  // ends after the last tile's row 0 is quicker than a write per tile, as
  // in send_q.
  arc::noc_async_write(from, head.x, head.y, to,
                       (partial_tiles - 1) * tile_bytes + grid::row0_bytes);
  // Waits for the write's acknowledgement, so the pages can be popped too.
  grid::device::signal_core(g, head_first + h, phase);
  time.mark(partial_in);
  arc::cb_pop_front(c.attn_partial_out, partial_tiles);
  if (next) {
    read_kv(c, t, l + 1, h / 3, share, false);
  }
}

// Writes the 18 pages at L1 address `from` to pages first onwards of `to`.
inline void dump_vector(std::uint32_t from, const arc::accessor<bf16> &to, std::uint32_t first) {
  for (std::uint32_t t = 0; t < hidden_tiles; ++t) {
    arc::noc_async_write_page(first + t, to, device::local_page(from + t * tile_bytes));
  }
  arc::noc_async_write_barrier();
}

inline void layer(const grid::grid_sync &g, const cbs &c, const targets &t, const role &r,
                  std::uint32_t pos, std::uint32_t l, std::uint32_t layers, const attention_plan &a,
                  bool dump, std::uint32_t &phase, std::uint32_t &q_count, clock &time) {
  using grid::device::gather_output;
  time.base = l * trace_points;
  time.mark(layer_start);
  ++phase;
  if (r.kind == role::head) {
    // The cache reads take long at high positions, so they go out before
    // the wait for compute's norm sum.
    read_kv(c, t, l, r.unit / 3, a.tiles, true);
  }
  if (r.kv_core()) {
    fetch_kv_tiles(c, t, r, l, pos);
  }
  if (r.kind == role::head || r.kv_core()) {
    // The embedding has no owner sums, so compute norms it.
    if (l == 0) {
      write_scalar<scalar_bits::norm_rsqrt>(c);
    } else {
      write_norm_of_x(c);
    }
    time.mark(norm_sum);
  }
  if (r.kv_core()) {
    send_kv(g, c, t, r, l, pos, a.tiles.count, pos * layers + l + 1);
  }
  if (r.kind == role::head) {
    if (a.helpers != 0) {
      send_q(g, c, r.unit, a.helpers, time);
    }
    time.mark(q_sent);
    build_kv(g, c, r.unit, pos * layers + l + 1);
    time.mark(kv_ready);
    if (a.helpers != 0) {
      const auto pages = static_cast<std::uint32_t>(c.attn_partials.page_count());
      arc::cb_reserve_back(c.attn_partials, pages);
      for (std::uint32_t j = 0; j < a.helpers; ++j) {
        grid::device::wait_flag(g, helper_core(r.unit, j), phase);
      }
      arc::cb_push_back(c.attn_partials, pages);
    }
    write_scalar<scalar_bits::reciprocal>(c);
    time.mark(score_sum);
    arc::cb_wait_front(c.attn_pack, q_tiles);
    time.mark(attn_ready);
  }
  if (r.helper() && a.tiles.count != 0) {
    help_head(g, c, t, r, l, a.tiles, l == 0, l + 1 < layers, phase, ++q_count, time);
  }
  gather_output(g, c.attn, c.attn_pack, q_tiles, ++phase, head_owners);
  time.mark(attn_done);
  if (r.o_owner()) {
    arc::cb_wait_front(c.x_pack, hidden_tiles);
    stamp_square_sum(c, r.unit);
    time.mark(o_ready);
  }
  gather_output(g, c.x, c.x_pack, hidden_tiles, ++phase, o_owners);
  time.mark(o_done);
  if (r.kind == role::gate) {
    write_norm_of_x(c);
    time.mark(gate_sum);
    arc::cb_wait_front(c.h_pack, intermediate_tiles);
    time.mark(h_ready);
  }
  scatter_h(g, c, r, pos * layers + l + 1);
  time.mark(h_done);
  ++phase;
  if (r.kind == role::down) {
    const auto owner = down_first + r.unit;
    if (r.part != 0) {
      grid::device::send_page(
          g, c.partial_out, c.partials.descriptor.storage.base_address + (r.part - 1) * tile_bytes,
          owner, phase);
    } else {
      // Hand compute the partials once they have landed.
      arc::cb_reserve_back(c.partials, down_split - 1);
      grid::device::wait_signals(g, owner + hidden_tiles, hidden_tiles, down_split - 1, phase);
      arc::cb_push_back(c.partials, down_split - 1);
    }
    time.mark(partials);
  }
  if (r.o_owner()) {
    arc::cb_wait_front(c.x_pack, hidden_tiles);
    stamp_square_sum(c, r.unit);
    time.mark(down_ready);
  }
  gather_output(g, c.x, c.x_pack, hidden_tiles, ++phase, o_owners);
  time.mark(down_done);
  if (dump && arc::this_core().index == g.hub) {
    dump_vector(c.x.descriptor.storage.base_address, t.debug, l * hidden_tiles);
  }
}

// The step's token: every core folds its logits slice to (value, index), the
// hub folds those in core order and multicasts the winner. Every core waits
// for the hub, even when the host already knows the next token, because the
// next step's gathers overwrite x, which this step's final norm reads.
inline std::uint32_t predict(const grid::grid_sync &g, const cbs &c, const targets &t,
                             const arc::semaphore &token, std::uint32_t pos, bool dump,
                             std::uint32_t phase, std::uint32_t predictions,
                             volatile std::uint32_t *argmaxes, clock &time) {
  const auto me = arc::this_core();
  write_scalar<scalar_bits::norm_rsqrt>(c);
  time.mark(lm_sum);
  if (dump && me.index == g.hub) {
    for (std::uint32_t i = 0; i < hidden_tiles; ++i) {
      arc::cb_wait_front(c.dump, 1);
      arc::noc_async_write_page(layers * hidden_tiles + i, t.debug, c.dump);
      arc::noc_async_writes_flushed();
      arc::cb_pop_front(c.dump, 1);
    }
  }
  const auto mine = grid::slice_of(vocab_tiles, me.count, me.index);
  device::argmax_state best;
  for (std::uint32_t i = 0; i < mine.count; ++i) {
    arc::cb_wait_front(c.logits, 1);
    arc::cb_wait_front(c.logits_rest, 1);
    device::argmax_row0(device::l1_words(arc::get_read_ptr(c.logits)),
                        device::l1_words(arc::get_read_ptr(c.logits_rest)), (mine.first + i) * 32,
                        best);
    arc::cb_pop_front(c.logits_rest, 1);
    if (dump) {
      arc::noc_async_write_page(mine.first + i, t.logits, c.logits);
      arc::noc_async_writes_flushed();
    }
    arc::cb_pop_front(c.logits, 1);
  }
  if (dump) {
    arc::noc_async_write_barrier();
  }
  time.mark(lm_argmax);
  // The token rides in the semaphore's low 16 bits, under a count of
  // predictions, so a waiter can tell this step's value from the last.
  const auto stamp = (predictions + 1) << 16;
  const auto own = grid::device::flag_address(g, me.index);
  if (me.index != g.hub) {
    volatile std::uint32_t *words = reinterpret_cast<volatile std::uint32_t *>(own);
    words[1] = static_cast<std::uint32_t>(best.key);
    words[2] = best.index;
#if defined(__riscv)
    asm volatile("fence iorw, iorw" ::: "memory");
#endif
    // The whole flag page, words 1 and 2 under the old flag value, then the
    // flag, which signal_core sends once the page is acknowledged.
    arc::noc_async_write(words, g.hub_x, g.hub_y, own, grid::flag_bytes);
    grid::device::signal_core(g, g.hub, phase);
    arc::noc_semaphore_wait_min(token, stamp);
    return grid::device::read_l1(token.descriptor.address) & 0xffff;
  }
  for (std::uint32_t i = 0; i < g.cores; ++i) {
    if (i == g.hub) {
      continue;
    }
    const auto at = grid::device::flag_address(g, i);
    grid::device::wait_flag(g, i, phase);
    const auto key = static_cast<std::int32_t>(grid::device::read_l1(at + 4));
    // Cores hold increasing token ranges and the hub, core 0, the first,
    // so strictly greater keeps the lowest token of a tie.
    if (key > best.key) {
      best = {.key = key, .index = grid::device::read_l1(at + 8)};
    }
  }
  arc::noc_semaphore_set(token, stamp | best.index);
  arc::noc_semaphore_set_multicast(token, g.grid);
  argmaxes[pos] = best.index;
  arc::noc_async_write_page(1, t.sequence, c.sequence, 1);
  arc::noc_async_write_barrier();
  return best.index;
}

inline void run(const grid::grid_sync &g, const cbs &c, const targets &t,
                const arc::semaphore &token, const run_params &p) {
  const auto me = arc::this_core();
  const auto r = role_of(me.index);
  const bool hub = me.index == g.hub;
  std::uint32_t epoch = 0;
  grid::device::setup(g, epoch);

  arc::cb_reserve_back(c.sequence, 2);
  arc::noc_async_read_page(0, t.sequence, c.sequence, 0);
  arc::noc_async_read_page(1, t.sequence, c.sequence, 1);
  arc::noc_async_read_barrier();
  arc::cb_push_back(c.sequence, 2);
  arc::cb_wait_front(c.sequence, 2);
  volatile std::uint32_t *known = arc::get_read_ptr(c.sequence);
  volatile std::uint32_t *argmaxes = known + sequence_words;

  // Page 0 of timing holds the hub's step times, page 1 this core's trace.
  arc::cb_reserve_back(c.timing, 2);
  volatile std::uint32_t *steps = arc::get_write_ptr(c.timing);
  for (std::uint32_t i = 0; i < 2 * timing_words; ++i) {
    steps[i] = 0;
  }
  steps[0] = grid::wall_clock();
  clock time;

  std::uint32_t phase = 0;
  // A helper's count of the q pages it has had (help_head).
  std::uint32_t q_count = 0;
  std::uint32_t predictions = 0;
  std::uint32_t next = p.first_token;
  for (std::uint32_t pos = 0; pos < p.steps; ++pos) {
    const bool dump = pos == p.dump_pos;
    if (pos == p.trace_pos) {
      time.trace = steps + timing_words;
    }
    if (r.embeds()) {
      embed(c, t, next);
    }
    if (r.kind == role::head) {
      write_causal_mask(c.mask, pos);
    }
    const auto plan = plan_of(r, pos, p.split_from);
    for (std::uint32_t l = 0; l < p.layers; ++l) {
      layer(g, c, t, r, pos, l, p.layers, plan, dump, phase, q_count, time);
    }
    ++phase;
    std::uint32_t predicted = 0;
    time.base = p.layers * trace_points;
    time.mark(lm_start);
    if (pos >= p.lm_head_from) {
      predicted = predict(g, c, t, token, pos, dump, phase, predictions, argmaxes, time);
      ++predictions;
    }
    time.mark(lm_done);
    time.trace = nullptr;
    next = pos + 1 < p.known ? known[pos + 1] : predicted;
    if (pos + 1 < timing_words) {
      steps[pos + 1] = grid::wall_clock();
    }
  }
  arc::cb_push_back(c.timing, 2);
  arc::cb_wait_front(c.timing, 2);
  if (hub) {
    arc::noc_async_write_page(0, t.timing, c.timing, 0);
  }
  arc::noc_async_write_page(1 + me.index, t.timing, c.timing, 1);
  arc::noc_async_write_barrier();
  arc::cb_pop_front(c.timing, 2);
  arc::cb_pop_front(c.sequence, 2);
}

} // namespace sync

namespace compute {

struct cbs {
  cb_t ones;
  cb_t embed;
  cb_t x;
  cb_t x_pack;
  cb_t attn;
  cb_t attn_pack;
  cb_t h;
  cb_t h_pack;
  cb_t sq;
  cb_t sum_dm;
  cb_t scalar;
  cb_t weights;
  cb_t raw;
  cb_t q;
  cb_t kv_out;
  cb_t kv;
  cb_t e;
  cb_t mask;
  cb_t rope;
  cb_t partials;
  cb_t partial_out;
  cb_t logits;
  cb_t logits_rest;
  cb_t dump;
  cb_t q_out;
  cb_t attn_partials;
  cb_t attn_partial_out;
};

inline constexpr auto accumulation = arc::dst_accumulation::float32;

using grid::compute::skip_pages;

// The scalar in the page from sync::write_scalar, whose high part starts at
// dst_reg row `row` and whose rest lies two rows later at the same lanes.
inline arc::sfpu::vfloat scalar_at(std::uint32_t row) noexcept {
  using arc::sfpu::dst_reg;
  using arc::sfpu::vfloat;
  return vfloat(dst_reg[row]) + vfloat(dst_reg[row + 2]);
}

// DST tiles [0, count) *= the scalar page in DST tile s, for count up to 3.
// One SFPU pass, as each pass costs about a microsecond. Unrounded: rounding
// a matmul's output costs more accuracy than rounding its input, whose
// errors average out over K (residual PCC 0.99933 against 0.99988 at layer
// 23).
template <std::uint32_t count> void scale_tiles(std::uint32_t s) {
  using arc::sfpu::dst_reg;
  using arc::sfpu::vfloat;
  static_assert(count >= 1 && count <= 3);
  smollm2::detail::for_each_row(
      0, 1, s, tile_rows::first,
      [](std::uint32_t a_row, std::uint32_t b_row, std::uint32_t s_row) noexcept {
        const vfloat x = scalar_at(s_row);
        dst_reg[a_row] = vfloat(dst_reg[a_row]) * x;
        if (count >= 2) {
          dst_reg[b_row] = vfloat(dst_reg[b_row]) * x;
        }
        if (count == 3) {
          // Tile 2 follows tile 1 as tile 1 follows tile 0.
          const auto c_row = 2 * b_row - a_row;
          dst_reg[c_row] = vfloat(dst_reg[c_row]) * x;
        }
      });
}

// Logit tiles [0, count) *= the scalar page in DST tile 3, each split into
// its value rounded to bf16, kept in place, and the rest, into tile 2 + d.
// The argmax compares both, since bf16 logits tie: at position 5 of
// golden.json the two top tokens round to the same bf16, 11.0625, and which
// one wins then turns on the last bit of an earlier norm.
template <std::uint32_t count> void scale_split() {
  using arc::sfpu::dst_reg;
  using arc::sfpu::vfloat;
  static_assert(count == 1 || count == 2);
  smollm2::detail::for_each_row(
      0, 1, 3, tile_rows::first,
      [](std::uint32_t a_row, std::uint32_t b_row, std::uint32_t s_row) noexcept {
        constexpr std::uint32_t tile_rows = 4 * arc::sfpu::rows_per_face;
        const vfloat x = scalar_at(s_row);
        const vfloat a = vfloat(dst_reg[a_row]) * x;
        const vfloat a_hi = smollm2::detail::round_to_bf16(a);
        dst_reg[a_row] = a_hi;
        dst_reg[a_row + 2 * tile_rows] = a - a_hi;
        if (count == 2) {
          const vfloat b = vfloat(dst_reg[b_row]) * x;
          const vfloat b_hi = smollm2::detail::round_to_bf16(b);
          dst_reg[b_row] = b_hi;
          // Tile 3's rows here are read above, and its rows two on are read
          // by the next row's call before this writes them.
          dst_reg[s_row] = b - b_hi;
        }
      });
}

// Copies the sync RISC's scalar page into DST tile s. The caller pops it
// after the pass that reads it.
inline void load_scalar(const cbs &c, std::uint32_t s) {
  arc::cb_wait_front(c.scalar, 1);
  arc::copy_init(c.scalar);
  arc::copy_tile(c.scalar, 0, s);
}

// Sends the sum of squares of the 18 tiles of x the caller holds to the sync
// RISC, for the norm's scale r = rsqrt(mean(x^2) + eps). The matvecs that
// follow a norm multiply their outputs by r instead of their inputs, as
// (x * r) @ W = (x @ W) * r, which saves 18 multiplies and packs per norm.
// They need r only after their matmuls, which hide the sync RISC's work.
// mul_tiles accumulates, so the squares sum into one DST tile, and one
// matmul with the ones tile sums its row. (Packing that tile as two bf16
// tiles, its rounding and the rest, gained no accuracy on golden_step.)
inline void norm_sum(const cbs &c, const cb_t &x) {
  arc::tile_regs_acquire();
  arc::mul_init(x, x);
  for (std::uint32_t k = 0; k < hidden_tiles; ++k) {
    arc::mul_tiles(x, x, k, k, 0);
  }
  arc::tile_regs_commit();
  arc::tile_regs_wait();
  pack_to(0, c.sq);
  arc::tile_regs_release();

  arc::cb_wait_front(c.sq, 1);
  arc::tile_regs_acquire();
  arc::matmul_init(c.sq, c.ones);
  row_sum(c.sq, 0, 1, c.ones, 0);
  arc::tile_regs_commit();
  arc::tile_regs_wait();
  pack_to(0, c.sum_dm);
  arc::tile_regs_release();
  arc::cb_pop_front(c.sq, 1);
}

// Newton steps for sigmoid's 1 / y, y in [1, 2]. The first guess
// 24/17 - 8/17 y is within 1/17 of 1 / y over that range, so two steps reach
// 1.2e-5, where a constant guess of 2/3 needs four.
inline constexpr std::uint32_t sigmoid_steps = 2;

// DST tile `gate` = silu(gate * r) * (up * r), where r is the norm's scale
// from the scalar page in DST tile `s`: the scale and the SiLU in two SFPU
// passes around exp_tile instead of four. The first pass leaves -|gate * r|
// in `s` for exp_tile. Measured on hardware, a separate scale and SiLU took
// 2.4 and 4.6 us per gate/up tile, most of it per pass.
inline void silu_mul_scaled(std::uint32_t gate, std::uint32_t up, std::uint32_t s) {
  using arc::sfpu::dst_reg;
  using arc::sfpu::vfloat;
  smollm2::detail::for_each_row(
      gate, up, s, tile_rows::first,
      [](std::uint32_t g_row, std::uint32_t u_row, std::uint32_t s_row) noexcept {
        const vfloat scale = scalar_at(s_row);
        const vfloat g = vfloat(dst_reg[g_row]) * scale;
        dst_reg[g_row] = g;
        dst_reg[u_row] = vfloat(dst_reg[u_row]) * scale;
        dst_reg[s_row] = arc::sfpu::min(g, 0.0f) - arc::sfpu::max(g, 0.0f);
      });
  arc::exp_tile(s);
  smollm2::detail::for_each_row(
      gate, s, up, tile_rows::first,
      [](std::uint32_t g_row, std::uint32_t c_row, std::uint32_t u_row) noexcept {
        // sigmoid(|g|) = 1 / (1 + c), c = exp(-|g|),
        // and silu(g) = 0.5 g + |g| (sigmoid(|g|) - 0.5) for either sign.
        const vfloat y = vfloat(dst_reg[c_row]) + 1.0f;
        vfloat sigmoid = 1.4117647f - 0.47058824f * y;
#pragma clang loop unroll(disable)
        for (std::uint32_t step = 0; step < sigmoid_steps; ++step) {
          sigmoid = sigmoid * (2.0f - y * sigmoid);
        }
        const vfloat g = dst_reg[g_row];
        const vfloat a = arc::sfpu::max(g, 0.0f) - arc::sfpu::min(g, 0.0f);
        const vfloat silu = g * 0.5f + a * (sigmoid - 0.5f);
        dst_reg[g_row] = silu * vfloat(dst_reg[u_row]);
      });
}

// Packs DST tile 0 into page `page` of a gathered buffer's pack view, and
// pushes every page of the view around it.
template <typename Body> void pack_slot(const cb_t &pack, std::uint32_t page, Body body) {
  const auto pages = static_cast<std::uint32_t>(pack.page_count());
  skip_pages(pack, page);
  arc::cb_reserve_back(pack, 1);
  arc::tile_regs_acquire();
  body();
  arc::tile_regs_commit();
  arc::tile_regs_wait();
  arc::pack_tile(0, pack);
  arc::tile_regs_release();
  arc::cb_push_back(pack, 1);
  skip_pages(pack, pages - page - 1);
}

// RoPE on one head (two tiles) of `in` into `out`, and into `copy` too if
// given.
inline void rope(const cbs &c, const cb_t &in, const cb_t &out, const cb_t *copy = nullptr) {
  arc::cb_wait_front(in, head_tiles);
  arc::mul_init(in, c.rope);
  arc::tile_regs_acquire();
  rope_head(in, 0, c.rope, 0, 0);
  arc::tile_regs_commit();
  arc::tile_regs_wait();
  if (copy != nullptr) {
    pack_to(0, *copy);
    pack_to(1, *copy);
  }
  pack_to(0, out);
  pack_to(1, out);
  arc::tile_regs_release();
  arc::cb_pop_front(in, head_tiles);
}

// Two tiles of norm(x) @ W (one head of q, k, or v) into `out`. Pops the
// scalar page.
inline void head_matvec(const cbs &c, const cb_t &x, const cb_t &out) {
  arc::tile_regs_acquire();
  arc::matmul_init(x, c.weights);
  grid::compute::matmul_row(x, c.weights, hidden_tiles, 0);
  grid::compute::matmul_row(x, c.weights, hidden_tiles, 1);
  load_scalar(c, 3);
  scale_tiles<2>(3);
  arc::tile_regs_commit();
  arc::tile_regs_wait();
  pack_to(0, out);
  pack_to(1, out);
  arc::tile_regs_release();
  arc::cb_pop_front(c.scalar, 1);
}

// A kv core's k (after RoPE) or v, to its sync RISC.
inline void kv_rows(const cbs &c, const cb_t &x, const role &r) {
  head_matvec(c, x, r.is_v() ? c.kv_out : c.raw);
  if (!r.is_v()) {
    rope(c, c.raw, c.kv_out);
  }
}

// e = exp(q K^T) over the `tiles` position tiles in kv, into e, times the
// causal mask on the last tile if `masked`. A copy per caller measured
// 9 us a step faster than one shared copy with a run-time flag.
template <bool masked> void scores(const cbs &c, std::uint32_t tiles) {
  const auto kv_pages = static_cast<std::uint32_t>(c.kv.page_count());
  arc::cb_wait_front(c.q, head_tiles);
  arc::cb_wait_front(c.kv, kv_pages);
  arc::matmul_init(c.q, c.kv);
  for (std::uint32_t st = 0; st < tiles; ++st) {
    arc::tile_regs_acquire();
    matmul_row(c.q, 0, c.kv, 2 * st, 1, head_tiles, 0);
    arc::exp_tile(0);
    if (masked && st + 1 == tiles) {
      arc::copy_init(c.mask);
      arc::copy_tile(c.mask, 0, 1);
      multiply(0, 1);
    }
    arc::tile_regs_commit();
    arc::tile_regs_wait();
    pack_to(0, c.e);
    arc::tile_regs_release();
  }
  arc::cb_wait_front(c.e, tiles);
}

// Adds e @ V over the `tiles` position tiles in kv to DST tiles 0 and 1.
inline void e_at_v(const cbs &c, std::uint32_t tiles) {
  arc::matmul_init(c.e, c.kv);
  for (std::uint32_t st = 0; st < tiles; ++st) {
    arc::matmul_tiles(c.e, c.kv, st, 2 * tiles + 2 * st, 0);
    arc::matmul_tiles(c.e, c.kv, st, 2 * tiles + 2 * st + 1, 1);
  }
}

// Pops what scores took.
inline void pop_scores(const cbs &c, std::uint32_t tiles, std::uint32_t score_pages) {
  arc::cb_pop_front(c.e, tiles);
  // A wait cannot wrap past the end of the buffer, so run the score buffer
  // round to its start.
  if (const auto pad = score_pages - tiles; pad != 0) {
    arc::cb_reserve_back(c.e, pad);
    arc::cb_push_back(c.e, pad);
    arc::cb_wait_front(c.e, pad);
    arc::cb_pop_front(c.e, pad);
  }
  arc::cb_pop_front(c.kv, static_cast<std::uint32_t>(c.kv.page_count()));
  arc::cb_pop_front(c.q, head_tiles);
}

// Adds tile `tile` of each of the first `helpers` helpers' partials to DST
// tile `dst`. Calls mul_init.
inline void add_helper_partials(const cbs &c, std::uint32_t helpers, std::uint32_t tile,
                                std::uint32_t dst) {
  arc::mul_init(c.attn_partials, c.ones);
  for (std::uint32_t j = 0; j < helpers; ++j) {
    arc::mul_tiles(c.attn_partials, c.ones, j * partial_tiles + tile, 0, dst);
  }
}

// Head h's attention, from x and the norm's sum: q and RoPE, then with its
// share of the K and V tiles from the sync RISC, (exp(q K^T) * mask) V / sum
// into attn tiles 2h, 2h + 1, where e @ V and the sum include the first
// `helpers` helpers' partials. The e @ V matmuls run while the sync RISC
// computes 1 / sum.
inline void head(const cbs &c, const cb_t &x, std::uint32_t h, std::uint32_t tiles,
                 std::uint32_t helpers, std::uint32_t score_pages) {
  head_matvec(c, x, c.raw);
  rope(c, c.raw, c.q, helpers != 0 ? &c.q_out : nullptr);
  scores<true>(c, tiles);
  const auto partial_pages = static_cast<std::uint32_t>(c.attn_partials.page_count());
  if (helpers != 0) {
    arc::cb_wait_front(c.attn_partials, partial_pages);
  }

  arc::tile_regs_acquire();
  arc::matmul_init(c.e, c.ones);
  row_sum(c.e, 0, tiles, c.ones, 0);
  if (helpers != 0) {
    add_helper_partials(c, helpers, head_tiles, 0);
  }
  arc::tile_regs_commit();
  arc::tile_regs_wait();
  pack_to(0, c.sum_dm);
  arc::tile_regs_release();

  const auto pages = static_cast<std::uint32_t>(c.attn_pack.page_count());
  skip_pages(c.attn_pack, h * head_tiles);
  arc::cb_reserve_back(c.attn_pack, head_tiles);
  arc::tile_regs_acquire();
  e_at_v(c, tiles);
  if (helpers != 0) {
    add_helper_partials(c, helpers, 0, 0);
    add_helper_partials(c, helpers, 1, 1);
  }
  load_scalar(c, 2);
  scale_tiles<2>(2);
  arc::tile_regs_commit();
  arc::tile_regs_wait();
  arc::pack_tile(0, c.attn_pack);
  arc::pack_tile(1, c.attn_pack);
  arc::tile_regs_release();
  arc::cb_push_back(c.attn_pack, head_tiles);
  skip_pages(c.attn_pack, pages - h * head_tiles - head_tiles);

  arc::cb_pop_front(c.scalar, 1);
  if (helpers != 0) {
    arc::cb_pop_front(c.attn_partials, partial_pages);
  }
  pop_scores(c, tiles, score_pages);
}

// A helper's share of its head's attention: e @ V and the row sum of e over
// its `tiles` position tiles, unnormalised, into attn_partial_out.
inline void help_head(const cbs &c, std::uint32_t tiles, std::uint32_t score_pages) {
  scores<false>(c, tiles);
  arc::tile_regs_acquire();
  e_at_v(c, tiles);
  arc::matmul_init(c.e, c.ones);
  row_sum(c.e, 0, tiles, c.ones, 2);
  arc::tile_regs_commit();
  arc::tile_regs_wait();
  for (std::uint32_t d = 0; d < partial_tiles; ++d) {
    pack_to(d, c.attn_partial_out);
  }
  arc::tile_regs_release();
  pop_scores(c, tiles, score_pages);
}

// One layer on this core. Every core takes every gathered buffer
// (cb_wait_front, then cb_pop_front once done with it), so each core's sync
// RISC can reserve the buffer for the next gather.
inline void layer(const cbs &c, const role &r, std::uint32_t l, const attention_plan &a,
                  std::uint32_t score_pages) {
  const cb_t &x0 = l == 0 ? c.embed : c.x;
  if (l != 0 || r.embeds()) {
    arc::cb_wait_front(x0, hidden_tiles);
  }
  if ((r.kind == role::head || r.kv_core()) && l == 0) {
    norm_sum(c, x0);
  }
  if (r.kv_core()) {
    kv_rows(c, x0, r);
  }
  if (r.kind == role::head) {
    head(c, x0, r.unit, a.tiles.count, a.helpers, score_pages);
  }
  // O owners keep x for the residual; the embedding reaches only cores
  // that read it.
  if (!r.o_owner() && (l != 0 || r.embeds())) {
    arc::cb_pop_front(x0, hidden_tiles);
  }
  if (r.helper() && a.tiles.count != 0) {
    help_head(c, a.tiles.count, score_pages);
  }

  // Event 2: x[n] += attn @ Wo[:, n].
  arc::cb_wait_front(c.attn, q_tiles);
  if (r.o_owner()) {
    pack_slot(c.x_pack, r.unit, [&] {
      arc::matmul_init(c.attn, c.weights);
      grid::compute::matmul_row(c.attn, c.weights, q_tiles, 0);
      add_residual(x0, r.unit, c.ones, 0);
    });
    arc::cb_pop_front(x0, hidden_tiles);
  }
  arc::cb_pop_front(c.attn, q_tiles);

  // Event 3: h[j] = silu(norm(x) @ Wgate[:, j]) * (norm(x) @ Wup[:, j]).
  // The SFPU passes dominate here, not the 36 matmul_tiles: moving the up
  // half to an idle down worker saved 0.6 of 14.7 us per layer.
  arc::cb_wait_front(c.x, hidden_tiles);
  if (r.kind == role::gate) {
    pack_slot(c.h_pack, r.unit, [&] {
      arc::matmul_init(c.x, c.weights);
      grid::compute::matmul_row(c.x, c.weights, hidden_tiles, 0);
      grid::compute::matmul_row(c.x, c.weights, hidden_tiles, 1);
      load_scalar(c, 3);
      silu_mul_scaled(0, 1, 3);
    });
    arc::cb_pop_front(c.scalar, 1);
  }
  if (!r.o_owner()) {
    arc::cb_pop_front(c.x, hidden_tiles);
  }

  // Events 4 and 5: x[n] += h @ Wd[:, n], K split over four cores.
  arc::cb_wait_front(c.h, intermediate_tiles);
  if (r.kind == role::down && r.part != 0) {
    arc::tile_regs_acquire();
    arc::matmul_init(c.h, c.weights);
    grid::compute::matmul_row(c.h, c.weights, down_k, 0, r.part * down_k);
    arc::tile_regs_commit();
    arc::tile_regs_wait();
    pack_to(0, c.partial_out);
    arc::tile_regs_release();
  } else if (r.o_owner()) {
    pack_slot(c.x_pack, r.unit, [&] {
      arc::matmul_init(c.h, c.weights);
      grid::compute::matmul_row(c.h, c.weights, down_k, 0);
      arc::cb_wait_front(c.partials, down_split - 1);
      grid::compute::add_partials(c.partials, c.ones, down_split - 1, 0);
      arc::cb_pop_front(c.partials, down_split - 1);
      add_residual(c.x, r.unit, c.ones, 0);
    });
    arc::cb_pop_front(c.x, hidden_tiles);
  }
  arc::cb_pop_front(c.h, intermediate_tiles);
}

// The final norm and this core's slice of the LM head, to the sync RISC.
// Pops x.
inline void lm_head(const cbs &c, bool dump_norm) {
  const auto me = arc::this_core();
  const auto mine = grid::slice_of(vocab_tiles, me.count, me.index);
  norm_sum(c, c.x);
  if (dump_norm) {
    for (std::uint32_t t = 0; t < hidden_tiles; ++t) {
      arc::tile_regs_acquire();
      arc::copy_init(c.x);
      arc::copy_tile(c.x, t, 0);
      load_scalar(c, 3);
      scale_tiles<1>(3);
      arc::tile_regs_commit();
      arc::tile_regs_wait();
      pack_to(0, c.dump);
      arc::tile_regs_release();
    }
  }
  for (std::uint32_t t = 0; t < mine.count; t += 2) {
    const auto n = mine.count - t < 2 ? mine.count - t : 2;
    arc::tile_regs_acquire();
    arc::matmul_init(c.x, c.weights);
    for (std::uint32_t d = 0; d < n; ++d) {
      grid::compute::matmul_row(c.x, c.weights, hidden_tiles, d);
    }
    load_scalar(c, 3);
    if (n == 2) {
      scale_split<2>();
    } else {
      scale_split<1>();
    }
    arc::tile_regs_commit();
    arc::tile_regs_wait();
    for (std::uint32_t d = 0; d < n; ++d) {
      pack_to(d, c.logits);
    }
    for (std::uint32_t d = 0; d < n; ++d) {
      pack_to(2 + d, c.logits_rest);
    }
    arc::tile_regs_release();
  }
  arc::cb_pop_front(c.scalar, 1);
  arc::cb_pop_front(c.x, hidden_tiles);
}

inline void run(const cbs &c, const run_params &p) {
  const auto me = arc::this_core();
  const auto r = role_of(me.index);
  // Every DST index here is 0 to 3, inside float32's 4 tiles per half.
  arc::compute_kernel_hw_startup<arc::src_order::reverse, accumulation>(c.x, c.weights, c.x_pack);
  arc::exp_tile_init();
  arc::cb_wait_front(c.ones, 1);
  for (std::uint32_t pos = 0; pos < p.steps; ++pos) {
    const bool holds_rope = r.kind == role::head || (r.kv_core() && !r.is_v());
    if (holds_rope) {
      arc::cb_wait_front(c.rope, 3);
    }
    if (r.kind == role::head) {
      arc::cb_wait_front(c.mask, 1);
    }
    const auto plan = plan_of(r, pos, p.split_from);
    for (std::uint32_t l = 0; l < p.layers; ++l) {
      layer(c, r, l, plan, p.score_pages());
    }
    arc::cb_wait_front(c.x, hidden_tiles);
    if (pos >= p.lm_head_from) {
      lm_head(c, pos == p.dump_pos && me.index == hub_core);
    } else {
      arc::cb_pop_front(c.x, hidden_tiles);
    }
    if (holds_rope) {
      arc::cb_pop_front(c.rope, 3);
    }
    if (r.kind == role::head) {
      arc::cb_pop_front(c.mask, 1);
    }
  }
}

} // namespace compute

// Queues one run on the whole grid (at least cores_needed cores). Throws
// std::invalid_argument for more steps than max_positions, which the KV
// cache, the sequence pages, and the hub's step times hold. Every core's
// circular buffers grow by 5 pages per 32 positions (kv and e); at 1024
// positions they need about 1.2 MB of the 1.25 MB of user L1, and ARC's
// submit throws std::length_error if they ever do not fit.
inline arc::event submit_run(arc::queue &q, grid_model &model, const arc::core_range &range,
                             const run_params &p) {
  if (p.steps == 0 || p.steps > max_positions) {
    throw std::invalid_argument("A run takes 1 to " + std::to_string(max_positions) +
                                " steps, not " + std::to_string(p.steps));
  }
  return q.submit([&](arc::handler &h) {
    const arc::core_set cores(range);
    const auto g = grid::make_grid_sync(h, range, hub_core);
    const auto cb = [&](std::uint32_t pages, std::uint32_t page_elements = tile_elements) {
      return cb_t(h, {.page_element_count = page_elements, .page_count = pages, .cores = cores});
    };
    const auto words = [&](std::uint32_t pages, std::uint32_t page_words) {
      return arc::circular_buffer<std::uint32_t>(
          h, {.page_element_count = page_words, .page_count = pages, .cores = cores});
    };
    const auto x = cb(hidden_tiles);
    const auto attn = cb(q_tiles);
    const auto hbuf = cb(intermediate_tiles);
    const compute::cbs c{
        .ones = cb(1),
        .embed = cb(hidden_tiles),
        .x = x,
        .x_pack = cb_t(h, arc::share_pages, x),
        .attn = attn,
        .attn_pack = cb_t(h, arc::share_pages, attn),
        .h = hbuf,
        .h_pack = cb_t(h, arc::share_pages, hbuf),
        .sq = cb(1),
        .sum_dm = cb(1),
        .scalar = cb(1),
        .weights = cb(grid::deep_weight_pages),
        .raw = cb(head_tiles),
        .q = cb(head_tiles),
        .kv_out = cb(head_tiles),
        // K^T and V of every position tile of the run's last position.
        .kv = cb(4 * p.score_pages()),
        .e = cb(p.score_pages()),
        // Two steps, so the next step's can come early.
        .mask = cb(2),
        .rope = cb(6),
        .partials = cb(down_split - 1),
        .partial_out = cb(1),
        .logits = cb(4),
        .logits_rest = cb(4),
        .dump = cb(4),
        .q_out = cb(head_tiles),
        .attn_partials = cb(helpers_per_head * partial_tiles),
        .attn_partial_out = cb(partial_tiles),
    };
    const reader::cbs reader_cbs{.ones = c.ones, .rope = c.rope, .weights = c.weights};
    const sync::cbs sync_cbs{.embed_row = cb(1, hidden),
                             .embed = c.embed,
                             .x = c.x,
                             .x_pack = c.x_pack,
                             .attn = c.attn,
                             .attn_pack = c.attn_pack,
                             .h = c.h,
                             .h_pack = c.h_pack,
                             .sum_dm = c.sum_dm,
                             .scalar = c.scalar,
                             .mask = c.mask,
                             .kv_out = c.kv_out,
                             .kv_scratch = cb(head_tiles),
                             .kv = c.kv,
                             .q = c.q,
                             .q_out = c.q_out,
                             .attn_partials = c.attn_partials,
                             .attn_partial_out = c.attn_partial_out,
                             .partials = c.partials,
                             .partial_out = c.partial_out,
                             .logits = c.logits,
                             .logits_rest = c.logits_rest,
                             .dump = c.dump,
                             .sequence = words(2, sequence_words),
                             .timing = words(2, timing_words)};
    const arc::semaphore token(h, {.initial_value = 0, .cores = cores});
    const reader::sources sources{.wqkv = h.get_access(model.wqkv),
                                  .wo = h.get_access(model.wo),
                                  .wgu = h.get_access(model.wgu),
                                  .wd = h.get_access(model.wd),
                                  .lm_head = h.get_access(model.lm_head),
                                  .rope = h.get_access(model.rope),
                                  .ones = h.get_access(model.ones)};
    const sync::targets targets{.embed = h.get_access(model.embed),
                                .k_cache = h.get_access(model.k_cache),
                                .v_cache = h.get_access(model.v_cache),
                                .logits = h.get_access(model.logits),
                                .debug = h.get_access(model.debug),
                                .sequence = h.get_access(model.sequence),
                                .timing = h.get_access(model.timing)};
    const run_params params = p;

    h.create_kernel<grid_reader>(
        arc::data_movement_config{.cores = cores,
                                  .processor = arc::data_movement_processor::riscv_1,
                                  .noc = arc::noc::noc_1},
        [=] { reader::run(reader_cbs, sources, params); });
    h.create_kernel<grid_sync_kernel>(
        arc::data_movement_config{.cores = cores,
                                  .processor = arc::data_movement_processor::riscv_0,
                                  .noc = arc::noc::noc_0},
        [=] { sync::run(g, sync_cbs, targets, token, params); });
    h.create_kernel<grid_compute>(arc::compute_config{.cores = cores},
                                  [=] { compute::run(c, params); });
  });
}

} // namespace smollm2::decode
