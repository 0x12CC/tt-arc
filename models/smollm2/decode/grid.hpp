#pragma once

// Grid primitives for the decode megakernel: every core of the grid holds the
// same activation row vector, each matvec phase splits its output tiles over
// the cores, and an all-gather puts every output tile back on every core
// before the next phase.
//
// Roles per core:
//   reader  (NCRISC, NoC1)  streams this core's weight pages from DRAM, as
//                           far ahead as the weights buffer allows
//   sync    (BRISC, NoC0)   sends this core's output slice, waits for the
//                           rest, barriers
//   compute (TRISCs)        matmul_tiles into this core's output slice
//
// An activation buffer `y` lives on every core at the same L1 address and has
// two views over the same pages (arc::share_pages):
//   y.in    sync produces, compute consumes. Holds a whole gathered vector.
//   y.pack  compute produces its slice in place, sync consumes.
// Every use of a view pushes and pops all of its pages, so each view's
// pointers are back at page 0 when the next use starts. A phase that needs
// fewer tiles than the buffer holds pushes the rest as padding.
//
// All-gather (all_gather below). Owner i of a phase's owner_range owns output
// tiles slice_of(n, owners, i), and its compute packs them straight into their
// final pages of y. Each owner writes its slice to the hub core with a unicast
// write, then sets its flag word there with noc_semaphore_set_remote. The hub
// multicasts each run of slices that has arrived to the whole grid, waits for
// those writes to be acknowledged, then multicasts its broadcast flag; every
// other core waits for that flag. Flags hold phase numbers, which only grow
// during a launch, so no flag is ever reset.
//
// The NoC does not order two writes to different addresses, even from one
// core to one core (noc.hpp), so a flag may follow data only once the data's
// writes are acknowledged. noc_semaphore_set_remote and
// noc_semaphore_set_multicast both wait for that themselves.
//
// Each owner sends only tile row 0 of its pages, which is all a row vector
// holds: faces 0 and 1 hold it, in the first 32 bytes of each, so 576 of a
// page's 2048 bytes reach the hub. An owner of several pages sends them in
// one write that ends after the last one's row 0, as fewer writes take less
// time than fewer bytes. The hub forwards whole pages, whose rows 1-31 are
// stale, and no operation mixes rows.
//
// Why a hub: concurrent multicasts to overlapping rectangles serialize at
// about a microsecond each, so 18 owners multicasting to the grid took 48 us
// where the hub takes about 3 us. Multicasting to the hub alone was no better
// (22 us).
//
// Reuse rule. Two buffers alternate (phase p reads one and writes the other),
// so phase p + 1 overwrites the input of phase p on every core as soon as
// every owner of phase p + 1 has sent, which each does only after phase p's
// gather. Owners of phase p finished reading their input before sending, but
// a core that owns nothing in phase p gets no say. So between two gathers
// into the same buffer, only the owners of the phase in between may read that
// buffer's data. A schedule that reads a gathered vector on every core (a
// redundant norm, say) must finish the read before its own next send, or add
// a barrier.

#include "../model.hpp"

#include <arc/arc.hpp>

#include <cstdint>

namespace smollm2::grid {

using cb_t = arc::circular_buffer<bf16>;

// The data-movement RISCs' 64-bit wall clock, low half
// (RISCV_DEBUG_REG_WALL_CLOCK_L, tt-isa-documentation TensixTile
// DebugTimestamper.md). It counts AICLK cycles, 1.35 GHz on Blackhole.
// Reading the low half alone is safe for one reader per tile and spans
// about 3 s at 1.35 GHz.
inline constexpr std::uint32_t wall_clock_low = 0xFFB121F0;
inline std::uint32_t wall_clock() {
  return *reinterpret_cast<volatile std::uint32_t *>(wall_clock_low);
}

// One core's share of `tiles` output tiles: cores [0, tiles % cores) take one
// more than the rest. With fewer tiles than cores, cores [0, tiles) take one
// each and the rest none.
struct slice {
  std::uint32_t first;
  std::uint32_t count;
};

constexpr slice slice_of(std::uint32_t tiles, std::uint32_t cores, std::uint32_t index) {
  const auto base = tiles / cores;
  const auto extra = tiles % cores;
  return {.first = index * base + (index < extra ? index : extra),
          .count = base + (index < extra ? 1u : 0u)};
}

// Cores that own at least one of `tiles` tiles: core indices [0, owners).
constexpr std::uint32_t owners_of(std::uint32_t tiles, std::uint32_t cores) {
  return tiles < cores ? tiles : cores;
}

// The cores that own a phase's output tiles: core indices [first, first +
// count). Owner i of the range takes slice_of(tiles, count, i).
struct owner_range {
  std::uint32_t first;
  std::uint32_t count;
};

// A flag word every 64 bytes, the NoC's L1 alignment.
inline constexpr std::uint32_t flag_bytes = 64;
inline constexpr std::uint32_t flag_words = flag_bytes / sizeof(std::uint32_t);

// Bytes of a bf16 tile through row 0: face 0, then face 1's first 32 bytes,
// rounded up to the 64 bytes a NoC transfer moves at a time.
inline constexpr std::uint32_t row0_bytes = 512 + 64;

// What the sync RISC of every core captures. Build it on the host with
// make_grid_sync, and call device::setup on every core before using it.
struct grid_sync {
  // Barrier arrivals; only the coordinator's copy counts.
  arc::semaphore arrive;
  // The coordinator's barrier epoch, multicast to every core.
  arc::semaphore release;
  // flags[i] for i < cores: the last phase core i published, one flag_bytes
  // page per core. flags[cores]: the last phase the hub broadcast. ARC has
  // no array of semaphores, so these are pages of a circular buffer whose
  // addresses alone are used.
  arc::circular_buffer<std::uint32_t> flags;
  arc::core_range grid;
  std::uint32_t cores;
  // The hub's index and logical coordinates.
  std::uint32_t hub;
  std::uint32_t hub_x;
  std::uint32_t hub_y;
};

inline grid_sync make_grid_sync(arc::handler &h, const arc::core_range &grid, std::uint32_t hub) {
  const arc::core_set cores(grid);
  const auto count = static_cast<std::uint32_t>(cores.size());
  return {
      .arrive = arc::semaphore(h, {.initial_value = 0, .cores = cores}),
      .release = arc::semaphore(h, {.initial_value = 0, .cores = cores}),
      .flags = arc::circular_buffer<std::uint32_t>(
          h, {.page_element_count = flag_words, .page_count = count + 1, .cores = cores}),
      .grid = grid,
      .cores = count,
      .hub = hub,
      .hub_x = cores[hub].x,
      .hub_y = cores[hub].y,
  };
}

// Weight pages per reader barrier: enough reads in flight to keep a core's
// NoC busy. A multiple of compute_chunk that divides deep_weight_pages.
inline constexpr std::uint32_t reader_group = 24;
// Compute takes weights in chunks of this many pages; it divides both K
// values (18 and 48).
inline constexpr std::uint32_t compute_chunk = 6;
// The weights buffer: deep enough that each core's reader can
// prefetch its whole LM head slice (at most 12 x 18 pages) during the layers.
inline constexpr std::uint32_t deep_weight_pages = 11 * reader_group;
static_assert(reader_group % compute_chunk == 0 && deep_weight_pages % reader_group == 0);

namespace device {

// A semaphore handle for core `core`'s flag word, so the semaphore calls can
// set, wait for, and send it.
inline arc::semaphore flag(const grid_sync &g, std::uint32_t core) {
  arc::semaphore s = g.arrive;
  s.descriptor.address = g.flags.descriptor.storage.base_address + core * flag_bytes;
  return s;
}

inline std::uint32_t flag_address(const grid_sync &g, std::uint32_t index) {
  return g.flags.descriptor.storage.base_address + index * flag_bytes;
}

// Reads an L1 word another core writes, without waiting. NoC writes do not
// invalidate the L0 data cache, so fence before the read.
inline std::uint32_t read_l1(std::uint32_t address) {
#if defined(__riscv)
  asm volatile("fence iorw, iorw" ::: "memory");
#endif
  return *reinterpret_cast<volatile std::uint32_t *>(address);
}

// Waits until core `core`'s flag on this core is at least `phase`. A flag can
// step past the phase a slow core waits for, so the wait is not for
// equality.
inline void wait_flag(const grid_sync &g, std::uint32_t core, std::uint32_t phase) {
  arc::noc_semaphore_wait_min(flag(g, core), phase);
}

// The logical coordinates of core index `core`: core_set orders the grid
// row by row, x fastest.
inline arc::core_coord core_of(const grid_sync &g, std::uint32_t core) {
  const auto width = g.grid.end.x - g.grid.start.x + 1;
  return {g.grid.start.x + core % width, g.grid.start.y + core / width};
}

// Returns once every core of the grid has called it. `epoch` counts this
// core's barriers and must start at 0 on every core. The coordinator, core
// index 0, counts arrivals and multicasts the epoch. Equality waits are
// safe: the epoch moves on only after every core, this one included, has
// arrived at the next barrier.
inline void barrier(const grid_sync &g, std::uint32_t &epoch) {
  ++epoch;
  const auto me = arc::this_core();
  arc::noc_semaphore_inc(g.arrive, g.grid.start.x, g.grid.start.y, 1);
  if (me.index == 0) {
    arc::noc_semaphore_wait(g.arrive, epoch * g.cores);
    arc::noc_semaphore_set(g.release, epoch);
    arc::noc_semaphore_set_multicast(g.release, g.grid);
  } else {
    arc::noc_semaphore_wait(g.release, epoch);
  }
}

// Prepares `g` for a launch. Every core of the grid calls it once, first.
// Zeroes this core's flags (circular buffer pages start with whatever the
// last launch left), then waits until every core has.
inline void setup(const grid_sync &g, std::uint32_t &epoch) {
  for (std::uint32_t i = 0; i <= g.cores; ++i) {
    arc::noc_semaphore_set(flag(g, i), 0);
  }
  barrier(g, epoch);
}

// Tells core `core` that this core's data for `phase` has landed: sets this
// core's flag to `phase` and writes it to this core's flag slot there, once
// every earlier write from this kernel is acknowledged.
inline void signal_core(const grid_sync &g, std::uint32_t core, std::uint32_t phase) {
  const auto own = flag(g, arc::this_core().index);
  const auto to = core_of(g, core);
  arc::noc_semaphore_set(own, phase);
  arc::noc_semaphore_set_remote(own, to.x, to.y);
}

// The sync RISC's half of an all-gather of `tiles` pages of `y` (see the
// protocol at the top of this file). Call it with all of y's pages reserved
// (cb_reserve_back(y, y.page_count())) and this core's slice already final in
// L1. Returns with every owner's slice on this core and all of y's pages
// pushed. `phase` must grow by at least one per call within a launch and
// start above 0. `range` names the owning cores.
template <typename DataT>
void all_gather(const grid_sync &g, const arc::circular_buffer<DataT> &y, std::uint32_t tiles,
                std::uint32_t phase, owner_range range) {
  const auto me = arc::this_core();
  const bool in_range = me.index - range.first < range.count; // unsigned: below first wraps
  const auto mine = in_range ? slice_of(tiles, range.count, me.index - range.first) : slice{};
  const auto owners = owners_of(tiles, range.count);
  const auto pages = static_cast<std::uint32_t>(y.page_count());
  const auto page_bytes = y.descriptor.storage.page_bytes;
  const bool is_hub = me.index == g.hub;
  if (mine.count != 0 && !is_hub) {
    const auto address = y.descriptor.storage.base_address + mine.first * page_bytes;
    arc::noc_async_write(reinterpret_cast<const volatile void *>(address), g.hub_x, g.hub_y,
                         address, (mine.count - 1) * page_bytes + row0_bytes);
    signal_core(g, g.hub, phase);
  }
  if (is_hub) {
    // Forward slices while the rest arrive: wait for the next owner in index
    // order, then multicast it together with every later slice already
    // here. Slices are contiguous in index order, so each multicast is one
    // range of pages.
    const auto arrived = [&](std::uint32_t i) {
      const auto core = range.first + i;
      return core == g.hub ||
             static_cast<std::int32_t>(read_l1(flag_address(g, core)) - phase) >= 0;
    };
    for (std::uint32_t i = 0; i < owners;) {
      if (range.first + i != g.hub) {
        wait_flag(g, range.first + i, phase);
      }
      auto j = i + 1;
      while (j < owners && arrived(j)) {
        ++j;
      }
      const auto first = slice_of(tiles, range.count, i).first;
      const auto end =
          slice_of(tiles, range.count, j - 1).first + slice_of(tiles, range.count, j - 1).count;
      arc::noc_async_write_multicast(y, end - first, g.grid, first);
      i = j;
    }
    // noc_semaphore_set_multicast waits for the data multicasts'
    // acknowledgements, so the flag lands after the data.
    const auto broadcast = flag(g, g.cores);
    arc::noc_semaphore_set(broadcast, phase);
    arc::noc_semaphore_set_multicast(broadcast, g.grid);
  } else {
    wait_flag(g, g.cores, phase);
  }
  arc::cb_push_back(y, pages);
}

// Waits until cores first, first + stride, ... (`count` of them) have
// signalled `phase` to this core with signal_core.
inline void wait_signals(const grid_sync &g, std::uint32_t first, std::uint32_t stride,
                         std::uint32_t count, std::uint32_t phase) {
  for (std::uint32_t i = 0; i < count; ++i) {
    wait_flag(g, first + i * stride, phase);
  }
}

// Sends the page at the front of `src` to L1 address `to` on core `core`,
// signals `phase` to that core, and pops the page. For K-split partial sums:
// `to` is a page of the receiver's partials buffer, which it hands to compute
// after wait_signals.
inline void send_page(const grid_sync &g, const cb_t &src, std::uint32_t to, std::uint32_t core,
                      std::uint32_t phase) {
  arc::cb_wait_front(src, 1);
  const auto c = core_of(g, core);
  arc::noc_async_write(arc::get_read_ptr(src), c.x, c.y, to, src.descriptor.storage.page_bytes);
  // Waits for the page's acknowledgement, so the page can be popped too.
  signal_core(g, core, phase);
  arc::cb_pop_front(src, 1);
}

// The sync RISC's part of one matvec phase that gathers its output into y:
// waits for compute to pack this core's slice into y.pack, then all_gather
// through y.in.
inline void gather_output(const grid_sync &g, const cb_t &y_in, const cb_t &y_pack,
                          std::uint32_t tiles, std::uint32_t phase, owner_range range) {
  const auto pages = static_cast<std::uint32_t>(y_in.page_count());
  const auto rank = arc::this_core().index - range.first;
  const bool owner = rank < range.count && slice_of(tiles, range.count, rank).count != 0;
  // Compute has popped y's last contents, so this core no longer reads them.
  arc::cb_reserve_back(y_in, pages);
  if (owner) {
    arc::cb_wait_front(y_pack, pages);
  }
  all_gather(g, y_in, tiles, phase, range);
  if (owner) {
    arc::cb_pop_front(y_pack, pages);
  }
}

// Reads pages [first, first + count) of `source` into `weights`, up to
// reader_group pages per barrier. `back` is the reader's position in
// `weights`, kept across calls. `count` must be a multiple of compute_chunk.
inline void stream_pages(const arc::accessor<bf16> &source, std::uint32_t first,
                         std::uint32_t count, const cb_t &weights, std::uint32_t &back) {
  const auto capacity = static_cast<std::uint32_t>(weights.page_count());
  while (count != 0) {
    auto group = count < reader_group ? count : reader_group;
    // A reservation cannot wrap past the end of the buffer.
    if (group > capacity - back) {
      group = capacity - back;
    }
    arc::cb_reserve_back(weights, group);
    for (std::uint32_t i = 0; i < group; ++i) {
      arc::noc_async_read_page(first + i, source, weights, i);
    }
    arc::noc_async_read_barrier();
    arc::cb_push_back(weights, group);
    back = (back + group) % capacity;
    first += group;
    count -= group;
  }
}

} // namespace device

namespace compute {

// Adds x[x_first..x_first + k_tiles) times the next k_tiles weight tiles
// into DST tile `dst`.
// Needs matmul_init(x, weights).
inline void matmul_row(const cb_t &x, const cb_t &weights, std::uint32_t k_tiles, std::uint32_t dst,
                       std::uint32_t x_first = 0) {
  for (std::uint32_t k = 0; k < k_tiles; k += compute_chunk) {
    arc::cb_wait_front(weights, compute_chunk);
    for (std::uint32_t i = 0; i < compute_chunk; ++i) {
      arc::matmul_tiles(x, weights, x_first + k + i, i, dst);
    }
    arc::cb_pop_front(weights, compute_chunk);
  }
}

// Adds tiles [0, count) of `partials` into DST tile `dst`, as partial * 1.0
// (mul_tiles accumulates; ops.hpp add_residual). `ones` holds an all-ones
// tile at its front. Calls mul_init, so call matmul_init again before the
// next matmul.
inline void add_partials(const cb_t &partials, const cb_t &ones, std::uint32_t count,
                         std::uint32_t dst) {
  arc::mul_init(partials, ones);
  for (std::uint32_t j = 0; j < count; ++j) {
    arc::mul_tiles(partials, ones, j, 0, dst);
  }
}

// Pushes `pages` pages of `cb` without packing them, to move compute's write
// pointer or to finish a use of a view.
inline void skip_pages(const cb_t &cb, std::uint32_t pages) {
  if (pages != 0) {
    arc::cb_reserve_back(cb, pages);
    arc::cb_push_back(cb, pages);
  }
}

} // namespace compute

} // namespace smollm2::grid
