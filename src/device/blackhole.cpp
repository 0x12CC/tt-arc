#include "blackhole_device.hpp"

#include <cstdint>

namespace {
constexpr std::uint32_t poll_limit = 1 << 24;
// ARC's limits on one page transfer.
constexpr std::uint32_t max_bank_count = 256;
constexpr std::uint32_t max_page_bytes = 16384;
constexpr std::uint32_t local_alignment = 16;
constexpr std::uint32_t address_max = ~std::uint32_t{0};

// The kernel's NoC, which arc_device_boot takes over.
struct {
  std::uint32_t registers = blackhole::noc0_registers;
  std::uint32_t reads = 0;
  // Write acknowledgements expected; a multicast expects one per destination.
  std::uint32_t writes = 0;
  std::uint32_t atomics = 0;
  std::uint32_t coordinates = 0;
  const blackhole::worker_grid *grid = nullptr;
  // This core's logical coordinates.
  std::uint32_t x = 0;
  std::uint32_t y = 0;
} noc;

// Where atomics write the value they replaced. It is in this RISC's image
// window, so BRISC and NCRISC never share it, and in L1, which the NoC can
// write, unlike local memory.
alignas(blackhole::atomic_return_bytes) std::uint32_t
    atomic_return[blackhole::atomic_return_bytes / sizeof(std::uint32_t)];

void wait_equal(std::uint32_t address, std::uint32_t expected) {
  for (std::uint32_t attempts = 0; attempts < poll_limit; ++attempts) {
    if (mmio::read(address) == expected) {
      return;
    }
  }
  mmio::fail(blackhole::error_noc_timeout);
}

// Takes over the launch's NoC for one kernel, starting the barrier counts
// from its status counters.
void initialize_noc() {
  const auto &grid = arc_launch.grid;
  const auto x = arc_launch.core.x, y = arc_launch.core.y;
  noc.registers = blackhole::noc0_registers + arc_launch.noc * blackhole::noc_stride;
  for (const auto command : blackhole::noc_commands) {
    wait_equal(noc.registers + command + blackhole::noc_command_control, 0);
  }
  noc.reads = mmio::read(noc.registers + blackhole::noc_read_responses);
  noc.writes = mmio::read(noc.registers + blackhole::noc_write_acks);
  noc.atomics = mmio::read(noc.registers + blackhole::noc_atomic_responses);
  const bool translated =
      mmio::read(noc.registers + blackhole::noc_niu_config) & blackhole::noc_translate_enable;
  const auto id = translated ? blackhole::noc_logical_id : blackhole::noc_node_id;
  noc.coordinates = mmio::read(noc.registers + id) & blackhole::noc_coordinates_mask;
  noc.grid = &grid;
  noc.x = x;
  noc.y = y;
  require(x < grid.width && y < grid.height && grid.width <= blackhole::max_grid_side &&
              grid.height <= blackhole::max_grid_side &&
              blackhole::noc_coordinates(grid.columns[x], grid.rows[y]) == noc.coordinates,
          blackhole::error_invalid_launch);
  // ARC never excludes nodes from a multicast, and the register keeps what
  // its last user left. tt-metal's dataflow API never writes it and relies
  // on it staying 0.
  mmio::write(noc.registers + blackhole::noc_write_command + blackhole::noc_broadcast_exclude, 0);
  mmio::write(noc.registers + blackhole::noc_small_write_command + blackhole::noc_broadcast_exclude,
              0);
  const auto atomic = noc.registers + blackhole::noc_atomic_command;
  mmio::write(atomic + blackhole::noc_return_address,
              reinterpret_cast<std::uintptr_t>(atomic_return));
  mmio::write(atomic + blackhole::noc_return_address_mid, 0);
  mmio::write(atomic + blackhole::noc_return_coordinates, noc.coordinates);
}

std::uint32_t worker(std::uint32_t x, std::uint32_t y) {
  require(x < noc.grid->width && y < noc.grid->height, blackhole::error_core_outside_grid);
  return blackhole::noc_coordinates(noc.grid->columns[x], noc.grid->rows[y]);
}

struct multicast_target {
  std::uint32_t rectangle;
  std::uint32_t destinations;
  bool include_source;
};

// The NoC encoding of a logical rectangle and how many cores acknowledge a
// write to it. The start corner is the one the NoC reaches first: the
// lowest coordinates in the NoC's own physical system, which is the
// highest logical index on an axis where the grid descends.
multicast_target destinations_of(std::uint32_t first_x, std::uint32_t first_y, std::uint32_t last_x,
                                 std::uint32_t last_y, bool loopback) {
  const auto &grid = *noc.grid;
  require(grid.multicast, blackhole::error_multicast_unsafe);
  require(first_x <= last_x && first_y <= last_y && last_x < grid.width && last_y < grid.height,
          blackhole::error_multicast_rectangle);
  const bool x_down = grid.descending & 1, y_down = grid.descending & 2;
  const auto rectangle = blackhole::noc_rectangle(
      grid.columns[x_down ? last_x : first_x], grid.rows[y_down ? last_y : first_y],
      grid.columns[x_down ? first_x : last_x], grid.rows[y_down ? first_y : last_y]);
  const bool inside = first_x <= noc.x && noc.x <= last_x && first_y <= noc.y && noc.y <= last_y;
  const auto destinations =
      (last_x - first_x + 1) * (last_y - first_y + 1) - (inside && !loopback ? 1 : 0);
  require(destinations != 0, blackhole::error_multicast_self_only);
  // The source includes itself only when it is a destination; otherwise
  // the flag would add this core's acknowledgement to a rectangle that
  // does not hold it.
  return {rectangle, destinations, loopback && inside};
}

std::uint32_t packet_length(std::uint32_t bytes, std::uint32_t offset) {
  return bytes - offset < blackhole::noc_max_burst_bytes ? bytes - offset
                                                         : blackhole::noc_max_burst_bytes;
}

bool in_user_l1(std::uint32_t address, std::uint32_t bytes) {
  return address >= blackhole::user_l1_begin && address <= blackhole::l1_bytes &&
         bytes <= blackhole::l1_bytes - address;
}

// A transfer moves whole 64-byte units between addresses that agree modulo 64
// (NoC Alignment.md). Both ranges lie in user L1, so a stray address cannot
// overwrite ARC's images or launch packets on either core.
void check_l1_transfer(std::uint32_t source, std::uint32_t target, std::uint32_t bytes) {
  require(bytes != 0 && bytes % blackhole::noc_alignment == 0 &&
              source % blackhole::noc_alignment == target % blackhole::noc_alignment,
          blackhole::error_noc_alignment);
  require(in_user_l1(source, bytes) && in_user_l1(target, bytes),
          blackhole::error_invalid_argument);
}

// Issues one command from command buffer `buffer`, once it is idle, as
// tt-metal's ncrisc_noc_fast_write, ncrisc_noc_fast_read, and
// noc_fast_atomic_increment do. The NoC reads from `target` on the node at
// `target_xy` and writes to `ret` on the node at `ret_xy`. An atomic has no
// return address: `ret` is its operand, and its old value goes where
// initialize_noc pointed it.
void issue_command(std::uint32_t buffer, std::uint32_t control, std::uint32_t target,
                   std::uint32_t target_xy, std::uint32_t ret, std::uint32_t ret_xy,
                   std::uint32_t length, std::uint32_t &responses, std::uint32_t expected) {
  const auto command = noc.registers + buffer;
  const bool atomic = (control & blackhole::noc_command_atomic) != 0;
  wait_equal(command + blackhole::noc_command_control, 0);
  mmio::write(command + blackhole::noc_target_address, target);
  mmio::write(command + blackhole::noc_target_address_mid, 0);
  mmio::write(command + blackhole::noc_target_coordinates, target_xy);
  if (!atomic) {
    mmio::write(command + blackhole::noc_return_address, ret);
    mmio::write(command + blackhole::noc_return_address_mid, 0);
    mmio::write(command + blackhole::noc_return_coordinates, ret_xy);
    mmio::write(command + blackhole::noc_packet_tag, 0);
  }
  mmio::write(command + blackhole::noc_control, control);
  mmio::write(command + blackhole::noc_length, length);
  if (atomic) {
    mmio::write(command + blackhole::noc_atomic_data, ret);
  }
  responses += expected;
  mmio::fence();
  mmio::write(command + blackhole::noc_command_control, 1);
}

constexpr std::uint32_t unicast_control = blackhole::noc_command_vc(blackhole::noc_unicast_vc) |
                                          blackhole::noc_command_static_vc |
                                          blackhole::noc_command_response_marked;

// Issues one unicast packet of at most 16 KiB between this core's address
// `local` and `remote` on the node at NoC `coordinates`, as tt-metal's
// ncrisc_noc_fast_write and ncrisc_noc_fast_read. The NoC reads from the
// target and writes to the return address, so a write puts the local
// address first.
void send_unicast(std::uint32_t buffer, bool write, std::uint32_t local, std::uint32_t coordinates,
                  std::uint32_t remote, std::uint32_t length) {
  issue_command(buffer, unicast_control | (write ? blackhole::noc_command_write : 0),
                write ? local : remote, write ? noc.coordinates : coordinates,
                write ? remote : local, write ? coordinates : noc.coordinates, length,
                write ? noc.writes : noc.reads, 1);
}

// Issues one multicast packet, as tt-metal's ncrisc_noc_fast_write with
// mcast and multicast_path_reserve set.
void send_multicast(std::uint32_t buffer, std::uint32_t address, std::uint32_t length,
                    const multicast_target &target) {
  issue_command(buffer,
                blackhole::noc_command_write | blackhole::noc_command_static_vc |
                    blackhole::noc_command_vc(blackhole::noc_multicast_vc) |
                    blackhole::noc_command_broadcast | blackhole::noc_command_path_reserve |
                    blackhole::noc_command_response_marked |
                    (target.include_source ? blackhole::noc_command_include_source : 0),
                address, noc.coordinates, address, target.rectangle, length, noc.writes,
                target.destinations);
}

void transfer(std::uint32_t page, const arc::detail::accessor_descriptor &remote,
              const arc::detail::accessor_descriptor &local, bool write) {
  require(remote.bank_count != 0 && remote.bank_count <= max_bank_count &&
              remote.bank_table_address != 0 &&
              remote.bank_table_address % alignof(blackhole::bank_entry) == 0 &&
              remote.page_bytes != 0 && remote.page_bytes <= max_page_bytes &&
              remote.page_bytes % blackhole::noc_alignment == 0 &&
              local.page_bytes >= remote.page_bytes && local.bank_count == 0 &&
              local.base_address % local_alignment == 0,
          blackhole::error_invalid_argument);
  const auto bank = page % remote.bank_count;
  const auto bank_page = page / remote.bank_count;
  require(remote.bank_table_address <= address_max - (bank + 1) * sizeof(blackhole::bank_entry),
          blackhole::error_invalid_argument);
  const auto entry = remote.bank_table_address + bank * sizeof(blackhole::bank_entry);
  const auto coordinates = mmio::read(entry + offsetof(blackhole::bank_entry, coordinates));
  const auto offset = mmio::read(entry + offsetof(blackhole::bank_entry, address_offset));
  require(coordinates <= blackhole::noc_coordinates_mask &&
              offset <= address_max - remote.base_address &&
              bank_page <= (address_max - remote.base_address - offset) / remote.page_bytes,
          blackhole::error_invalid_argument);
  const auto remote_address = remote.base_address + offset + bank_page * remote.page_bytes;
  require(remote_address % blackhole::noc_alignment ==
                  local.base_address % blackhole::noc_alignment &&
              remote_address <= address_max - remote.page_bytes &&
              local.base_address <= address_max - remote.page_bytes,
          blackhole::error_invalid_argument);
  if (write) {
    // Read L1 back so the CPU's last store lands before the NoC reads the
    // page (MemoryOrdering.md).
    mmio::fence();
    mmio::read(local.base_address);
  }
  send_unicast(write ? blackhole::noc_write_command : blackhole::noc_read_command, write,
               local.base_address, coordinates, remote_address, remote.page_bytes);
}

// The runtime places every semaphore in user L1 on a NoC-aligned address.
std::uint32_t checked(const arc::detail::semaphore_descriptor *semaphore) {
  require(semaphore->address >= blackhole::user_l1_begin &&
              semaphore->address <= blackhole::l1_bytes - sizeof(std::uint32_t) &&
              semaphore->address % blackhole::noc_alignment == 0,
          blackhole::error_invalid_argument);
  return semaphore->address;
}

// Page `index` of an L1 accessor on this core. The descriptor does not carry
// the buffer's page count, so this checks only that the page lies in user L1,
// which keeps a bad index out of ARC's reservation.
arc::detail::accessor_descriptor local_page(const arc::detail::accessor_descriptor &local,
                                            std::uint32_t index) {
  require(local.bank_count == 0 && local.page_bytes != 0 &&
              local.base_address >= blackhole::user_l1_begin &&
              local.base_address <= blackhole::l1_bytes &&
              index < (blackhole::l1_bytes - local.base_address) / local.page_bytes,
          blackhole::error_invalid_argument);
  auto page = local;
  page.base_address += index * local.page_bytes;
  return page;
}
} // namespace

extern "C" void arc_device_read_page(std::uint32_t page,
                                     const arc::detail::accessor_descriptor *remote,
                                     const arc::detail::accessor_descriptor *local,
                                     std::uint32_t index) {
  transfer(page, *remote, local_page(*local, index), false);
}

extern "C" void arc_device_write_page(std::uint32_t page,
                                      const arc::detail::accessor_descriptor *remote,
                                      const arc::detail::accessor_descriptor *local,
                                      std::uint32_t index) {
  transfer(page, *remote, local_page(*local, index), true);
}

// As tt-metal's noc_async_write(source, get_noc_addr(x, y, target), bytes),
// in 16 KiB packets, each acknowledged once.
extern "C" void arc_device_write(std::uint32_t source, std::uint32_t x, std::uint32_t y,
                                 std::uint32_t target, std::uint32_t bytes) {
  const auto coordinates = worker(x, y);
  check_l1_transfer(source, target, bytes);
  // The CPU's last store to the source must land before the NoC reads it.
  mmio::fence();
  mmio::read(source);
  for (std::uint32_t offset = 0; offset < bytes; offset += blackhole::noc_max_burst_bytes) {
    send_unicast(blackhole::noc_write_command, true, source + offset, coordinates, target + offset,
                 packet_length(bytes, offset));
  }
}

// As tt-metal's noc_async_read(get_noc_addr(x, y, source), target, bytes).
extern "C" void arc_device_read(std::uint32_t x, std::uint32_t y, std::uint32_t source,
                                std::uint32_t target, std::uint32_t bytes) {
  const auto coordinates = worker(x, y);
  check_l1_transfer(source, target, bytes);
  for (std::uint32_t offset = 0; offset < bytes; offset += blackhole::noc_max_burst_bytes) {
    send_unicast(blackhole::noc_read_command, false, target + offset, coordinates, source + offset,
                 packet_length(bytes, offset));
  }
}

extern "C" void arc_device_read_barrier() {
  wait_equal(noc.registers + blackhole::noc_read_responses, noc.reads);
  mmio::fence();
}

// Waits for at least the acknowledgements this kernel's writes expect. A
// multicast's can arrive together, so a count that expects too few can step
// past the expected value; arc_device_boot reports that.
extern "C" void arc_device_write_barrier() {
  for (std::uint32_t attempts = 0; attempts < poll_limit; ++attempts) {
    const auto ahead = mmio::read(noc.registers + blackhole::noc_write_acks) - noc.writes;
    if (static_cast<std::int32_t>(ahead) >= 0) {
      mmio::fence();
      return;
    }
  }
  mmio::fail(blackhole::error_noc_timeout);
}

// Waits until the NIU has read the source of every write this kernel
// issued, so the source pages can change. It does not wait for delivery.
// The NIU counts a packet out when it queues it and back when it has read
// its source (NoC Counters.md), as tt-metal's
// ncrisc_noc_nonposted_write_with_transaction_id_sent polls.
extern "C" void arc_device_writes_flushed() {
  wait_equal(noc.registers + blackhole::noc_writes_outgoing, 0);
  mmio::fence();
}

extern "C" void arc_device_semaphore_set(const arc::detail::semaphore_descriptor *semaphore,
                                         std::uint32_t value) {
  const auto address = checked(semaphore);
  mmio::write(address, value);
  // A fence does not order an L1 store before a later NoC command or stream
  // register store, so read L1 back: another core must not see this core's
  // next signal before this value (MemoryOrdering.md).
  mmio::fence();
  mmio::read(address);
  mmio::fence();
}

extern "C" void arc_device_semaphore_wait(const arc::detail::semaphore_descriptor *semaphore,
                                          std::uint32_t value) {
  const auto address = checked(semaphore);
  // NoC writes do not invalidate the L0 data cache, so fence before each read.
  do {
    mmio::fence();
  } while (mmio::read(address) != value);
}

// The same loop as arc_device_semaphore_wait, for counters that only grow:
// a waiter that falls behind can find the value already past the one it
// wants.
extern "C" void arc_device_semaphore_wait_min(const arc::detail::semaphore_descriptor *semaphore,
                                              std::uint32_t value) {
  const auto address = checked(semaphore);
  do {
    mmio::fence();
  } while (mmio::read(address) < value);
}

// Writes the semaphore word to the same address on the worker at logical
// (x, y), after every earlier write from this kernel has been acknowledged.
// A destination acknowledges a write only once every byte is in its L1, and
// NoC Ordering.md promises no order between two writes to different L1
// addresses, even on one virtual channel and route. Waiting for the
// acknowledgements is what makes a receiver that sees the word also see the
// data written before it.
extern "C" void arc_device_semaphore_set_remote(const arc::detail::semaphore_descriptor *semaphore,
                                                std::uint32_t x, std::uint32_t y) {
  const auto address = checked(semaphore);
  const auto coordinates = worker(x, y);
  arc_device_write_barrier();
  mmio::read(address);
  send_unicast(blackhole::noc_small_write_command, true, address, coordinates, address,
               sizeof(std::uint32_t));
}

// As tt-metal's noc_semaphore_inc. Blackhole atomics are always non-posted,
// so each one returns a response that arc_device_boot waits for. The atomic
// picks the semaphore's word within its 16-byte block.
extern "C" void arc_device_semaphore_increment(const arc::detail::semaphore_descriptor *semaphore,
                                               std::uint32_t x, std::uint32_t y,
                                               std::uint32_t increment) {
  const auto address = checked(semaphore);
  issue_command(blackhole::noc_atomic_command, unicast_control | blackhole::noc_command_atomic,
                address, worker(x, y), increment, 0,
                blackhole::noc_atomic_increment(address / sizeof(std::uint32_t) % 4), noc.atomics,
                1);
}

// Writes the semaphore word to every worker of the logical rectangle except
// this core, after every earlier write from this kernel has been
// acknowledged, by every destination of a multicast. NoC Ordering.md orders
// two writes on one virtual channel and route in transit, but at the
// destination only byte by byte where their ranges overlap, so a word sent
// after the data has merely left this core can land first. An
// acknowledgement comes only once every byte is in L1.
extern "C" void
arc_device_semaphore_set_multicast(const arc::detail::semaphore_descriptor *semaphore,
                                   std::uint32_t first_x, std::uint32_t first_y,
                                   std::uint32_t last_x, std::uint32_t last_y) {
  const auto address = checked(semaphore);
  const auto target = destinations_of(first_x, first_y, last_x, last_y, false);
  arc_device_write_barrier();
  mmio::read(address);
  send_multicast(blackhole::noc_small_write_command, address, sizeof(std::uint32_t), target);
}

extern "C" void arc_device_cb_reserve_back(const cb_descriptor *cb, std::uint32_t pages) {
  const auto &valid = checked(cb);
  require_contiguous(valid, cb_back[valid.stream], pages);
  while (valid.page_count - pages_filled(valid) < pages) {
  }
  // Flush the L0 data cache, so CPU reads of the reserved pages see the
  // consumer's last writes to them.
  mmio::fence();
}

extern "C" void arc_device_cb_push_back(const cb_descriptor *cb, std::uint32_t pages) {
  const auto &valid = checked(cb);
  auto &back = cb_back[valid.stream];
  require_contiguous(valid, back, pages);
  advance(back, valid, blackhole::stream_pages_pushed, pages);
}

extern "C" void arc_device_cb_wait_front(const cb_descriptor *cb, std::uint32_t pages) {
  const auto &valid = checked(cb);
  require_contiguous(valid, cb_front[valid.stream], pages);
  while (pages_filled(valid) < pages) {
  }
  // Flush the L0 data cache, so CPU reads of the pages see what the NoC wrote.
  mmio::fence();
}

extern "C" void arc_device_cb_pop_front(const cb_descriptor *cb, std::uint32_t pages) {
  const auto &valid = checked(cb);
  auto &front = cb_front[valid.stream];
  require_contiguous(valid, front, pages);
  advance(front, valid, blackhole::stream_pages_popped, pages);
}

extern "C" std::uint32_t arc_device_cb_write_address(const cb_descriptor *cb) {
  const auto &valid = checked(cb);
  return page_address(valid, cb_back[valid.stream]);
}

extern "C" std::uint32_t arc_device_cb_read_address(const cb_descriptor *cb) {
  const auto &valid = checked(cb);
  return page_address(valid, cb_front[valid.stream]);
}

extern "C" void arc_device_cb_read_page(std::uint32_t page,
                                        const arc::detail::accessor_descriptor *remote,
                                        const cb_descriptor *cb, std::uint32_t index) {
  const auto &valid = checked(cb);
  const auto back = cb_back[valid.stream];
  require_contiguous(valid, back, index + 1);
  transfer(
      page, *remote,
      {.base_address = page_address(valid, back + index), .page_bytes = valid.storage.page_bytes},
      false);
}

extern "C" void arc_device_cb_write_page(std::uint32_t page,
                                         const arc::detail::accessor_descriptor *remote,
                                         const cb_descriptor *cb, std::uint32_t index) {
  const auto &valid = checked(cb);
  const auto front = cb_front[valid.stream];
  require_contiguous(valid, front, index + 1);
  transfer(
      page, *remote,
      {.base_address = page_address(valid, front + index), .page_bytes = valid.storage.page_bytes},
      true);
}

namespace {
// The address of reserved page `index` past the back.
std::uint32_t reserved_pages(const cb_descriptor &cb, std::uint32_t index, std::uint32_t pages) {
  const auto back = cb_back[cb.stream];
  require(index < cb.page_count - back, blackhole::error_circular_buffer_wrap);
  require_contiguous(cb, back + index, pages);
  return page_address(cb, back + index);
}
} // namespace

extern "C" void arc_device_cb_write_unicast(const cb_descriptor *cb, std::uint32_t pages,
                                            std::uint32_t index, std::uint32_t x, std::uint32_t y) {
  const auto &valid = checked(cb);
  const auto address = reserved_pages(valid, index, pages);
  arc_device_write(address, x, y, address, pages * valid.storage.page_bytes);
}

// Writes the pages to the same address on every worker of the logical
// rectangle, except this core unless `loopback`.
extern "C" void arc_device_cb_write_multicast(const cb_descriptor *cb, std::uint32_t pages,
                                              std::uint32_t index, std::uint32_t first_x,
                                              std::uint32_t first_y, std::uint32_t last_x,
                                              std::uint32_t last_y, std::uint32_t loopback) {
  const auto &valid = checked(cb);
  const auto address = reserved_pages(valid, index, pages);
  const auto bytes = pages * valid.storage.page_bytes;
  const auto target = destinations_of(first_x, first_y, last_x, last_y, loopback != 0);
  require(bytes != 0 && bytes % blackhole::noc_alignment == 0 &&
              address % blackhole::noc_alignment == 0 && address <= address_max - bytes,
          blackhole::error_invalid_argument);
  // The CPU's last store to the pages must land before the NoC reads them.
  mmio::fence();
  mmio::read(address);
  for (std::uint32_t offset = 0; offset < bytes; offset += blackhole::noc_max_burst_bytes) {
    send_multicast(blackhole::noc_write_command, address + offset, packet_length(bytes, offset),
                   target);
  }
}

extern "C" void arc_device_boot() {
  const auto &kernel = launched_kernel();
  mmio::set_status(blackhole::launch_running);
  initialize_noc();
  kernel.entry(arc_launch.captures);
  // Drain the kernel's NoC work, so the host sees its last writes and
  // increments once it reports completion.
  arc_device_read_barrier();
  arc_device_write_barrier();
  // Each atomic's response writes the old value to atomic_return, in this
  // RISC's image window. Without this wait, a late one could land in the next
  // launch's image. Tests cannot observe that deterministically, so none fails
  // when this wait is removed.
  wait_equal(noc.registers + blackhole::noc_atomic_responses, noc.atomics);
  mmio::fence();
  // arc_device_write_barrier lets through more acknowledgements than the
  // kernel's writes expect.
  require(mmio::read(noc.registers + blackhole::noc_write_acks) == noc.writes,
          blackhole::error_extra_acks);
  mmio::set_status(blackhole::launch_complete);
}
