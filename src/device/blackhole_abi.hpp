#pragma once

#include "blackhole_target.hpp"

#include <arc/detail/data_format.hpp>

#include <cstddef>
#include <cstdint>

// The contract between ARC's runtime and its device code on a Blackhole Tensix
// worker: the L1 layout, the launch packet, and the hardware registers ARC
// touches. It builds on the compiler's target description in
// blackhole_target.hpp. Device code includes this header freestanding, so it
// holds only constants and plain types.
//
// Register addresses and bits follow tt-metal's Blackhole headers under
// tt_metal/hw/inc/internal/tt-1xx/blackhole and tt-isa-documentation's
// BlackholeA0/TensixTile pages. Comments give the tt-metal name.
namespace arc::detail::blackhole {

// Worker L1 below user_l1_begin belongs to ARC. The image windows sit between
// l1_barrier_address and bank_table_begin.
inline constexpr std::uint32_t brisc_reset_address = 0x0;
inline constexpr std::uint32_t l1_barrier_address = 0x40; // UMD's l1_membar flag
inline constexpr std::uint32_t bank_table_begin = 0x38000;
inline constexpr std::uint32_t user_l1_begin = 0x40000;
inline constexpr std::uint32_t l1_bytes = 1536 * 1024; // MEM_L1_SIZE
static_assert(trisc2.window + image_window_bytes <= bank_table_begin);
static_assert(bank_table_begin < user_l1_begin);

// Each RISC copies every status it writes to its launch packet into one word
// of its core's status summary, so the host polls a core's RISCs with one
// read. A RISC's word is its position in `processors`, which is also the
// order of their image windows. Launch zeroes the summary of each core it
// uses before it releases the RISCs.
inline constexpr std::uint32_t status_summary_address = 0x80;
inline constexpr std::uint32_t processor_count = sizeof(processors) / sizeof(processors[0]);
static_assert(status_summary_address >= l1_barrier_address + sizeof(std::uint32_t) &&
              status_summary_address + processor_count * sizeof(std::uint32_t) <= brisc.window);
constexpr std::uint32_t status_summary_word(std::uint32_t window) {
  return (window - brisc.window) / image_window_bytes;
}
static_assert(status_summary_word(brisc.window) == 0 && status_summary_word(ncrisc.window) == 1 &&
              status_summary_word(trisc0.window) == 2 && status_summary_word(trisc1.window) == 3 &&
              status_summary_word(trisc2.window) == 4);

// A NoC transfer moves whole multiples of this many bytes, and its source and
// destination addresses must agree modulo it.
inline constexpr std::uint32_t noc_alignment = 64;

// Where the logical worker grid sits on the kernel's NoC. Logical column x is
// NoC column columns[x] and logical row y is NoC row rows[y], in the
// coordinates the NoC addresses with. Bit 0 of `descending` is set when NoC x
// falls as logical x rises in the NoC's own physical coordinates, and bit 1
// likewise for y; a multicast orders its corners by them. `multicast` is 1
// when the routers keep every node inside the grid's NoC span that is not a
// worker, such as column 8 (L2CPU, security and router-only nodes) and column
// 9 (DRAM), out of multicasts; the device refuses to multicast otherwise. Launch fills the
// grid for data-movement kernels and leaves it zero for compute kernels.
inline constexpr std::uint32_t max_grid_side = 30;
struct worker_grid {
  std::uint8_t width;
  std::uint8_t height;
  std::uint8_t descending;
  std::uint8_t multicast;
  std::uint8_t columns[max_grid_side];
  std::uint8_t rows[max_grid_side];
};
static_assert(sizeof(worker_grid) == 64);

struct launch_packet {
  std::uint32_t abi_version;
  std::uint32_t capture_bytes;
  std::uint32_t status;
  std::uint32_t kernel_index;
  std::uint32_t noc;
  core_identity core;
  worker_grid grid;
  alignas(capture_alignment) std::uint8_t captures[max_capture_bytes];
};
static_assert(sizeof(launch_packet) == launch_packet_bytes);
inline constexpr std::uint32_t launch_status_offset = offsetof(launch_packet, status);

enum launch_status : std::uint32_t {
  launch_pending = 0,
  launch_running = 1,
  launch_complete = 2,
  launch_failed = 0x80000000u, // ORed with a device_error
};

enum device_error : std::uint32_t {
  error_noc_timeout = 1,
  error_invalid_argument = 2,
  error_invalid_launch = 3,
  // More than eight SFPU registers in use (live vfloat values and float
  // operands).
  error_sfpu_registers = 4,
  error_missing_init = 5, // a compute operation without its init before it
  error_sfpu_busy = 6,    // an SFPU tile operation while arc::sfpu values are in use
  // A multicast on a grid whose non-worker nodes the routers do not exclude.
  error_multicast_unsafe = 7,
  // More NoC write acknowledgements than the kernel's writes expect, as when
  // a multicast reaches a core it did not count.
  error_extra_acks = 8,
  // A circular buffer call for no pages, or for pages past the end of the
  // buffer from the current position.
  error_circular_buffer_wrap = 9,
  // A DST tile or SFPU row past the half of DST that a section uses.
  error_dst_out_of_range = 10,
  // A NoC operation that names a core outside the worker grid.
  error_core_outside_grid = 11,
  // A multicast rectangle outside the grid or with first after last.
  error_multicast_rectangle = 12,
  // A multicast rectangle with no core but the sender.
  error_multicast_self_only = 13,
  // A NoC transfer of no bytes or of bytes not a multiple of noc_alignment,
  // or whose source and destination addresses differ modulo noc_alignment.
  error_noc_alignment = 14,
};

// NoC registers. NoC1's follow NoC0's at noc_stride (NOC_INSTANCE_OFFSET_BIT).
inline constexpr std::uint32_t noc_count = 2;
inline constexpr std::uint32_t noc0_registers = 0xffb20000; // NOC_REGS_START_ADDR
inline constexpr std::uint32_t noc_stride = 0x10000;

// ARC writes through command buffer 0, reads through command buffer 1,
// writes semaphore words through command buffer 2, and issues atomics through
// command buffer 3 (NOC_CMD_BUF_OFFSET apart), as tt-metal's dedicated-NoC
// mode does. Offsets within a command buffer:
inline constexpr std::uint32_t noc_write_command = 0x000;
inline constexpr std::uint32_t noc_read_command = 0x800;
inline constexpr std::uint32_t noc_small_write_command = 0x1000; // NCRISC_WR_REG_CMD_BUF
inline constexpr std::uint32_t noc_atomic_command = 0x1800;      // NCRISC_AT_CMD_BUF
inline constexpr std::uint32_t noc_commands[] = {noc_write_command, noc_read_command,
                                                 noc_small_write_command, noc_atomic_command};
inline constexpr std::uint32_t noc_target_address = 0x00;     // NOC_TARG_ADDR_LO
inline constexpr std::uint32_t noc_target_address_mid = 0x04; // NOC_TARG_ADDR_MID
inline constexpr std::uint32_t noc_target_coordinates = 0x08; // NOC_TARG_ADDR_HI
inline constexpr std::uint32_t noc_return_address = 0x0c;     // NOC_RET_ADDR_LO
inline constexpr std::uint32_t noc_return_address_mid = 0x10; // NOC_RET_ADDR_MID
inline constexpr std::uint32_t noc_return_coordinates = 0x14; // NOC_RET_ADDR_HI
inline constexpr std::uint32_t noc_packet_tag = 0x18;         // NOC_PACKET_TAG
inline constexpr std::uint32_t noc_control = 0x1c;            // NOC_CTRL
inline constexpr std::uint32_t noc_length = 0x20;             // NOC_AT_LEN_BE
inline constexpr std::uint32_t noc_atomic_data = 0x28;        // NOC_AT_DATA
inline constexpr std::uint32_t noc_broadcast_exclude = 0x2c;  // NOC_BRCST_EXCLUDE
inline constexpr std::uint32_t noc_command_control = 0x40;    // NOC_CMD_CTRL; 0 when idle

// NOC_CTRL bits.
inline constexpr std::uint32_t noc_command_atomic = 1u << 0;          // NOC_CMD_AT
inline constexpr std::uint32_t noc_command_write = 1u << 1;           // NOC_CMD_WR
inline constexpr std::uint32_t noc_command_response_marked = 1u << 4; // NOC_CMD_RESP_MARKED
inline constexpr std::uint32_t noc_command_broadcast = 1u << 5;       // NOC_CMD_BRCST_PACKET
inline constexpr std::uint32_t noc_command_static_vc = 1u << 7;       // NOC_CMD_VC_STATIC
inline constexpr std::uint32_t noc_command_path_reserve = 1u << 8;    // NOC_CMD_PATH_RESERVE
inline constexpr std::uint32_t noc_command_include_source = 1u << 17; // NOC_CMD_BRCST_SRC_INCLUDE
constexpr std::uint32_t noc_command_vc(std::uint32_t vc) { return vc << 13; } // NOC_CMD_STATIC_VC
inline constexpr std::uint32_t noc_unicast_vc = 1;   // NOC_UNICAST_WRITE_VC
inline constexpr std::uint32_t noc_multicast_vc = 4; // NOC_MULTICAST_WRITE_VC
// One NoC packet carries at most this many bytes (NOC_MAX_BURST_SIZE).
inline constexpr std::uint32_t noc_max_burst_bytes = 16384;

// NOC_AT_LEN_BE for a 32-bit atomic add that returns the old value:
// NOC_AT_INS(NOC_AT_INS_INCR_GET) | NOC_AT_WRAP(31) | NOC_AT_IND_32(word), as
// tt-metal's noc_semaphore_inc issues it. `word` picks the 32-bit word within
// the target's 16-byte block.
constexpr std::uint32_t noc_atomic_increment(std::uint32_t word) {
  return (1u << 12) | (31u << 2) | word;
}
// The atomic writes the old value here, as tt-metal's
// MEM_NOC_ATOMIC_RET_VAL_ADDR. 16 bytes and 16-aligned, so the old value never
// shares a 16-byte block with other data.
inline constexpr std::uint32_t atomic_return_bytes = 16;

// Registers outside the command buffers.
inline constexpr std::uint32_t noc_node_id = 0x44;              // NOC_NODE_ID
inline constexpr std::uint32_t noc_niu_config = 0x100;          // NOC_CFG(NIU_CFG_0)
inline constexpr std::uint32_t noc_translate_enable = 1u << 14; // NIU_CFG_0_NOC_ID_TRANSLATE_EN
inline constexpr std::uint32_t noc_logical_id = 0x148;          // NOC_CFG(NOC_ID_LOGICAL)
inline constexpr std::uint32_t noc_atomic_responses =
    0x200;                                             // NOC_STATUS(NIU_MST_ATOMIC_RESP_RECEIVED)
inline constexpr std::uint32_t noc_write_acks = 0x204; // NOC_STATUS(NIU_MST_WR_ACK_RECEIVED)
// NOC_STATUS(NIU_MST_WRITE_REQS_OUTGOING_ID(0)): write packets with
// transaction ID 0 whose source the NIU has not finished reading. ARC sends
// every write with ID 0 (NOC_PACKET_TAG 0). NIU_MST_NONPOSTED_WR_REQ_SENT,
// which tt-metal's noc_async_writes_flushed polls, counts a packet before its
// source reads finish (NoC Counters.md), so it does not show that the source
// can change.
inline constexpr std::uint32_t noc_writes_outgoing = 0x280;
inline constexpr std::uint32_t noc_read_responses = 0x208; // NOC_STATUS(NIU_MST_RD_RESP_RECEIVED)

// A NoC coordinate packs x and then y in NOC_ADDR_NODE_ID_BITS bits each.
inline constexpr std::uint32_t noc_coordinate_bits = 6;
inline constexpr std::uint32_t noc_coordinate_max = (1u << noc_coordinate_bits) - 1;
inline constexpr std::uint32_t noc_coordinates_mask = (1u << 2 * noc_coordinate_bits) - 1;

constexpr std::uint32_t noc_coordinates(std::uint32_t x, std::uint32_t y) {
  return x | (y << noc_coordinate_bits);
}

// A multicast's destination rectangle, NOC_MULTICAST_ENCODING(x_start,
// y_start, x_end, y_end). The start is the corner the NoC reaches first.
constexpr std::uint32_t noc_rectangle(std::uint32_t x_start, std::uint32_t y_start,
                                      std::uint32_t x_end, std::uint32_t y_end) {
  return x_end | (y_end << noc_coordinate_bits) | (x_start << 2 * noc_coordinate_bits) |
         (y_start << 3 * noc_coordinate_bits);
}
static_assert(noc_rectangle(1, 2, 7, 11) == ((1u << 12) | (2u << 18) | 7u | (11u << 6)));

// Routers leave out of a multicast every node whose x has its bit set in
// NOC_CFG(ROUTER_CFG_1), which tt-metal calls the broadcast-disable row, or
// whose y has its bit set in NOC_CFG(ROUTER_CFG_3), the broadcast-disable
// column. Coordinates are the NoC's own physical ones. A p150's firmware sets
// x 0, 8, 9, and the harvested columns, and y 0 and 1, on NoC0.
// ROUTER_CFG_2 and _4 hold coordinates 32 and up, which Blackhole lacks.
inline constexpr std::uint32_t noc_broadcast_disable_x = 0x108; // NOC_CFG(ROUTER_CFG_1)
inline constexpr std::uint32_t noc_broadcast_disable_y = 0x110; // NOC_CFG(ROUTER_CFG_3)

struct bank_entry {
  std::uint32_t coordinates;
  std::uint32_t address_offset;
};
static_assert(sizeof(bank_entry) == 8);

// Overlay stream registers. Two per stream count a circular buffer's pages, as
// in tt-metal's get_cb_tiles_received_ptr and get_cb_tiles_acked_ptr.
inline constexpr std::uint32_t stream_registers = 0xffb40000; // NOC_OVERLAY_START_ADDR
inline constexpr std::uint32_t stream_stride = 0x1000;        // NOC_STREAM_REG_SPACE_SIZE
// STREAM_REMOTE_DEST_BUF_START_REG_INDEX
inline constexpr std::uint32_t stream_pages_popped = 8 * 4;
// STREAM_REMOTE_DEST_BUF_SIZE_REG_INDEX
inline constexpr std::uint32_t stream_pages_pushed = 10 * 4;

constexpr std::uint32_t stream_register(std::uint32_t stream, std::uint32_t offset) {
  return stream_registers + stream * stream_stride + offset;
}

} // namespace arc::detail::blackhole
