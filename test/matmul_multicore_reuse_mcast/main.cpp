// ARC port of tt-metal's matmul_multicore_reuse_mcast example at v0.80.0:
// https://github.com/tenstorrent/tt-metal/tree/v0.80.0/tt_metal/programming_examples/matmul/matmul_multicore_reuse_mcast
//
// Differences from upstream:
// - Uses the example's CI sizes (M = 2048, N = 1024, K = 512), not its default sizes
//   (M = 3584, N = 3072, K = 768).
// - Fills the output buffer with NaN before the launch.

#include "../common/example.hpp"
#include "../common/matmul_host.hpp"

#include <arc/arc.hpp>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <print>
#include <span>
#include <vector>

using matmul_host::random_vector;

namespace {

// tt-metal's VALID and INVALID semaphore values (hostdevcommon common_values.hpp).
constexpr std::uint32_t VALID = 1;
constexpr std::uint32_t INVALID = 0;

// The values tt-metal passes every reader as runtime arguments, less the
// per-core tile offsets and NoC coordinates, which each core derives from
// arc::this_core().
struct reader_args {
  std::uint32_t Kt, Nt, MtKt, KtNt;
  std::uint32_t in0_block_w, per_core_M, per_core_N;
  std::uint32_t num_blocks, batch, bcast_B;
  // The core grid is num_cores_c x num_cores_r, starting at (0, 0).
  std::uint32_t num_cores_c, num_cores_r;
};

using bf16_cb = arc::circular_buffer<arc::bfloat16>;
using bf16_dram = arc::accessor<arc::bfloat16>;

// Reads one K block of A's rows into cb_in0's reserved pages, row by row.
void read_in0_block(const reader_args &a, std::uint32_t start_tile_id, const bf16_dram &s0,
                    const bf16_cb &cb_in0) {
  std::uint32_t page = 0;
  std::uint32_t row_start_tile_id = start_tile_id;
  for (std::uint32_t h = 0; h < a.per_core_M; ++h) {
    for (std::uint32_t w = 0; w < a.in0_block_w; ++w) {
      arc::noc_async_read_page(row_start_tile_id + w, s0, cb_in0, page++);
    }
    row_start_tile_id += a.Kt;
  }
  arc::noc_async_read_barrier();
}

// Reads one K block of B's columns into cb_in1's reserved pages, row by row.
void read_in1_block(const reader_args &a, std::uint32_t start_tile_id, const bf16_dram &s1,
                    const bf16_cb &cb_in1) {
  std::uint32_t page = 0;
  std::uint32_t row_start_tile_id = start_tile_id;
  for (std::uint32_t h = 0; h < a.in0_block_w; ++h) {
    for (std::uint32_t w = 0; w < a.per_core_N; ++w) {
      arc::noc_async_read_page(row_start_tile_id + w, s1, cb_in1, page++);
    }
    row_start_tile_id += a.Nt;
  }
  arc::noc_async_read_barrier();
}

// The sender's side of one block: wait until every receiver has reserved
// its pages, multicast the block from the reserved pages to the same pages on
// the receivers, then multicast VALID to their receiver semaphore. tt-metal
// calls noc_async_writes_flushed between the two multicasts on Blackhole;
// noc_semaphore_set_multicast waits for the block's acknowledgements itself.
void send_block(const bf16_cb &cb, std::uint32_t tiles, std::uint32_t receivers,
                const arc::semaphore &sender_sem, const arc::semaphore &receiver_sem,
                const arc::core_range &dests) {
  arc::noc_semaphore_wait(sender_sem, receivers);
  arc::noc_semaphore_set(sender_sem, 0);
  arc::noc_async_write_multicast(cb, tiles, dests);
  arc::noc_semaphore_set_multicast(receiver_sem, dests);
}

// A receiver's side of one block: reserve the pages, tell the sender at
// logical (x, y) that they are free, and wait for the block.
void receive_block(const bf16_cb &cb, std::uint32_t tiles, std::uint32_t sender_x,
                   std::uint32_t sender_y, const arc::semaphore &sender_sem,
                   const arc::semaphore &receiver_sem) {
  arc::cb_reserve_back(cb, tiles);
  arc::noc_semaphore_set(receiver_sem, INVALID);
  arc::noc_semaphore_inc(sender_sem, sender_x, sender_y, 1);
  arc::noc_semaphore_wait(receiver_sem, VALID);
  arc::cb_push_back(cb, tiles);
}

} // namespace

int main() {
  arc::queue q;

  // C (M x N) = A (M x K) x B (K x N), in 32x32 tiles, for a batch of B. These
  // are the example's CI sizes (TT_METAL_CI_MODE).
  constexpr std::uint32_t M = 2048;
  constexpr std::uint32_t N = 1024;
  constexpr std::uint32_t K = 512;
  constexpr std::uint32_t B = 1;
  constexpr std::uint32_t Mt = M / 32;
  constexpr std::uint32_t Kt = K / 32;
  constexpr std::uint32_t Nt = N / 32;
  constexpr std::size_t elements_per_tile = 32 * 32;
  // The reader does not reuse B across a batch.
  constexpr std::uint32_t bcast_batch = 0;

  const auto grid = q.compute_grid_size();
  constexpr std::uint32_t in0_block_w = 2;
  const auto blocking = matmul_host::get_large_matmul_params(Mt, Nt, grid.y, grid.x, in0_block_w);
  const std::uint32_t per_core_M = blocking.per_core_M;
  const std::uint32_t per_core_N = blocking.per_core_N;
  const std::uint32_t out_subblock_h = blocking.out_subblock_h;
  const std::uint32_t out_subblock_w = blocking.out_subblock_w;
  std::println(" -- ARC Core Sizing --");
  std::println(
      " -- per_core_M= {} -- per_core_N= {} -- out_subblock_h= {} -- out_subblock_w= {} --",
      per_core_M, per_core_N, out_subblock_h, out_subblock_w);
  if (per_core_M == 0 || Mt % per_core_M != 0 || Nt % per_core_N != 0 || Kt % in0_block_w != 0) {
    std::println("No blocking fits the {}x{} grid", grid.x, grid.y);
    return EXIT_FAILURE;
  }

  const std::uint32_t in0_block_tiles = per_core_M * in0_block_w;
  const std::uint32_t in0_cb_tiles = in0_block_tiles * 2; // double buffer
  const std::uint32_t in1_block_tiles = per_core_N * in0_block_w;
  const std::uint32_t in1_cb_tiles = in1_block_tiles * 2;     // double buffer
  const std::uint32_t out_cb_tiles = per_core_M * per_core_N; // no double buffer

  // The compute kernel's compile-time arguments in tt-metal.
  const std::uint32_t num_blocks = Kt / in0_block_w;
  const std::uint32_t in0_num_subblocks = per_core_M / out_subblock_h;
  const std::uint32_t in0_block_num_tiles = out_subblock_h * in0_block_w * in0_num_subblocks;
  const std::uint32_t in0_subblock_num_tiles = out_subblock_h * in0_block_w;
  const std::uint32_t in1_num_subblocks = per_core_N / out_subblock_w;
  const std::uint32_t in1_block_num_tiles = out_subblock_w * in0_block_w * in1_num_subblocks;
  const std::uint32_t in1_per_core_w = out_subblock_w * in1_num_subblocks;
  const std::uint32_t out_subblock_num_tiles = out_subblock_h * out_subblock_w;
  const matmul_host::bmm_large_block_args compute_args{
      .in0_block_w = in0_block_w,
      .in0_num_subblocks = in0_num_subblocks,
      .in0_block_num_tiles = in0_block_num_tiles,
      .in0_subblock_num_tiles = in0_subblock_num_tiles,
      .in1_num_subblocks = in1_num_subblocks,
      .in1_block_num_tiles = in1_block_num_tiles,
      .in1_per_core_w = in1_per_core_w,
      .num_blocks = num_blocks,
      .out_subblock_h = out_subblock_h,
      .out_subblock_w = out_subblock_w,
      .out_subblock_num_tiles = out_subblock_num_tiles,
      .batch = B,
  };

  // Output block (y, x) runs on core (x, y) of a num_cores_c x num_cores_r
  // rectangle at (0, 0), as bmm_op_utils::get_core_range lays it out. The
  // left column sends A's block rows along its row, and the top row sends B's
  // block columns down its column.
  const std::uint32_t num_blocks_y = Mt / per_core_M;
  const std::uint32_t num_blocks_x = Nt / per_core_N;
  if ((num_blocks_y == 1 && num_blocks_x == 1) || num_blocks_y > grid.y || num_blocks_x > grid.x) {
    std::println("{}x{} blocks do not fit the {}x{} grid", num_blocks_x, num_blocks_y, grid.x,
                 grid.y);
    return EXIT_FAILURE;
  }
  const std::uint32_t num_cores_c = num_blocks_x;
  const std::uint32_t num_cores_r = num_blocks_y;
  const auto all_cores = arc::core_set(arc::core_range{{0, 0}, {num_cores_c - 1, num_cores_r - 1}});
  const auto left_column = arc::core_set(arc::core_range{{0, 0}, {0, num_cores_r - 1}});
  const auto all_except_left_column =
      arc::core_set(arc::core_range{{1, 0}, {num_cores_c - 1, num_cores_r - 1}});
  const auto in0_sender_in1_sender = arc::core_set(arc::core_range{{0, 0}, {0, 0}});
  const auto in0_sender_in1_receiver = arc::core_set(arc::core_range{{0, 1}, {0, num_cores_r - 1}});
  const auto in0_receiver_in1_sender = arc::core_set(arc::core_range{{1, 0}, {num_cores_c - 1, 0}});
  const auto in0_receiver_in1_receiver =
      arc::core_set(arc::core_range{{1, 1}, {num_cores_c - 1, num_cores_r - 1}});
  std::println("Grid {}x{}, {}x{} cores", grid.x, grid.y, num_cores_c, num_cores_r);

  arc::buffer<arc::bfloat16> src0_dram(q, example::dram_tiles(M * K));
  arc::buffer<arc::bfloat16> src1_dram(q, example::dram_tiles(K * N));
  arc::buffer<arc::bfloat16> dst_dram(q, example::dram_tiles(M * N));

  const auto cb_config = [&](std::size_t tiles) {
    return arc::circular_buffer_config{
        .page_element_count = elements_per_tile,
        .page_count = tiles,
        .cores = all_cores,
    };
  };
  // A kernel name declared in the submission mangles differently on the host
  // and the device if the submission calls cb_config, so call it here.
  const auto in0_config = cb_config(in0_cb_tiles);
  const auto in1_config = cb_config(in1_cb_tiles);
  const auto out_config = cb_config(out_cb_tiles);

  // tt-metal's CreateSemaphore(program, all_cores, INVALID), four times.
  const arc::semaphore_config semaphore_config{.initial_value = INVALID, .cores = all_cores};

  // A is random in [-0.4, 0.6) and B in [-0.3, 0.7), from tt-metal's seeds.
  const auto src0_vec = random_vector(M * K, 123, -0.4f);
  const auto src1_vec = random_vector(K * N, 12522, -0.3f);
  const auto golden_vec = matmul_host::golden_matmul(src0_vec, src1_vec, M, N, K);

  // The device reads and writes whole 32x32 tiles, each stored as four
  // 16x16 faces. q.copy reads these vectors asynchronously, so they must
  // outlive the queue's work.
  const auto src0_tiled = matmul_host::tilize(src0_vec, M, K);
  const auto src1_tiled = matmul_host::tilize(src1_vec, K, N);
  q.copy(std::span(src0_tiled), src0_dram);
  q.copy(std::span(src1_tiled), src1_dram);
  auto result_vec = example::nan_filled(q, dst_dram);

  const reader_args args{.Kt = Kt,
                         .Nt = Nt,
                         .MtKt = Mt * Kt,
                         .KtNt = Kt * Nt,
                         .in0_block_w = in0_block_w,
                         .per_core_M = per_core_M,
                         .per_core_N = per_core_N,
                         .num_blocks = num_blocks,
                         .batch = B,
                         .bcast_B = bcast_batch,
                         .num_cores_c = num_cores_c,
                         .num_cores_r = num_cores_r};

  q.submit([&](arc::handler &h) {
    auto s0 = h.get_access(src0_dram);
    auto s1 = h.get_access(src1_dram);
    auto s = h.get_access(dst_dram);
    arc::circular_buffer<arc::bfloat16> cb_in0(h, in0_config);
    arc::circular_buffer<arc::bfloat16> cb_in1(h, in1_config);
    // tt-metal gives the output (c_16) and the partial results (c_24) one
    // allocation. They share pages here, each with its own page counters.
    arc::circular_buffer<arc::bfloat16> cb_out0(h, out_config);
    arc::circular_buffer<arc::bfloat16> cb_interm0(h, arc::share_pages, cb_out0);
    arc::semaphore in0_sender_sem(h, semaphore_config);
    arc::semaphore in0_receiver_sem(h, semaphore_config);
    arc::semaphore in1_sender_sem(h, semaphore_config);
    arc::semaphore in1_receiver_sem(h, semaphore_config);

    // The four readers. Core (x, y) reads A's block row y and B's block
    // column x. A core in the left column reads A from DRAM and multicasts
    // it along its row; the rest of the row receives it. A core in the top
    // row does the same for B down its column. tt-metal passes each reader
    // its rectangles' NoC corners and destination counts; ARC names the
    // rectangles in logical coordinates, and the device finds the rest.
    const arc::data_movement_config reader_noc0{.processor = arc::data_movement_processor::riscv_1,
                                                .noc = arc::noc::noc_0};
    const arc::data_movement_config reader_noc1{.processor = arc::data_movement_processor::riscv_1,
                                                .noc = arc::noc::noc_1};
    const auto on = [](arc::data_movement_config config, const arc::core_set &cores) {
      config.cores = cores;
      return config;
    };

    // reader_bmm_tile_layout_in0_sender_in1_sender
    h.create_kernel<struct reader_in0_sender_in1_sender>(
        on(reader_noc0, in0_sender_in1_sender), [=] {
          const auto me = arc::this_core();
          const arc::core_range in0_dests{{1, me.y}, {args.num_cores_c - 1, me.y}};
          const arc::core_range in1_dests{{me.x, 1}, {me.x, args.num_cores_r - 1}};
          // The VALID that the multicasts copy to the receivers.
          arc::noc_semaphore_set(in0_receiver_sem, VALID);
          arc::noc_semaphore_set(in1_receiver_sem, VALID);
          std::uint32_t in0_tensor_start_tile_id = args.Kt * args.per_core_M * me.y;
          std::uint32_t in1_tensor_start_tile_id = args.per_core_N * me.x;
          for (std::uint32_t b = 0; b < args.batch; ++b) {
            std::uint32_t in0_block_start = in0_tensor_start_tile_id;
            std::uint32_t in1_block_start = in1_tensor_start_tile_id;
            for (std::uint32_t block = 0; block < args.num_blocks; ++block) {
              arc::cb_reserve_back(cb_in0, in0_block_tiles);
              read_in0_block(args, in0_block_start, s0, cb_in0);
              in0_block_start += args.in0_block_w;
              send_block(cb_in0, in0_block_tiles, args.num_cores_c - 1, in0_sender_sem,
                         in0_receiver_sem, in0_dests);
              arc::cb_push_back(cb_in0, in0_block_tiles);

              arc::cb_reserve_back(cb_in1, in1_block_tiles);
              read_in1_block(args, in1_block_start, s1, cb_in1);
              in1_block_start += args.in0_block_w * args.Nt;
              send_block(cb_in1, in1_block_tiles, args.num_cores_r - 1, in1_sender_sem,
                         in1_receiver_sem, in1_dests);
              arc::cb_push_back(cb_in1, in1_block_tiles);
            }
            if (args.bcast_B == 0) {
              in1_tensor_start_tile_id += args.KtNt;
            }
            in0_tensor_start_tile_id += args.MtKt;
          }
        });

    // reader_bmm_tile_layout_in0_sender_in1_receiver
    h.create_kernel<struct reader_in0_sender_in1_receiver>(
        on(reader_noc0, in0_sender_in1_receiver), [=] {
          const auto me = arc::this_core();
          const arc::core_range in0_dests{{1, me.y}, {args.num_cores_c - 1, me.y}};
          arc::noc_semaphore_set(in0_receiver_sem, VALID);
          std::uint32_t in0_tensor_start_tile_id = args.Kt * args.per_core_M * me.y;
          for (std::uint32_t b = 0; b < args.batch; ++b) {
            std::uint32_t in0_block_start = in0_tensor_start_tile_id;
            for (std::uint32_t block = 0; block < args.num_blocks; ++block) {
              arc::cb_reserve_back(cb_in0, in0_block_tiles);
              read_in0_block(args, in0_block_start, s0, cb_in0);
              in0_block_start += args.in0_block_w;
              send_block(cb_in0, in0_block_tiles, args.num_cores_c - 1, in0_sender_sem,
                         in0_receiver_sem, in0_dests);
              arc::cb_push_back(cb_in0, in0_block_tiles);

              receive_block(cb_in1, in1_block_tiles, me.x, 0, in1_sender_sem, in1_receiver_sem);
            }
            in0_tensor_start_tile_id += args.MtKt;
          }
        });

    // reader_bmm_tile_layout_in0_receiver_in1_sender
    h.create_kernel<struct reader_in0_receiver_in1_sender>(
        on(reader_noc1, in0_receiver_in1_sender), [=] {
          const auto me = arc::this_core();
          const arc::core_range in1_dests{{me.x, 1}, {me.x, args.num_cores_r - 1}};
          arc::noc_semaphore_set(in1_receiver_sem, VALID);
          std::uint32_t in1_tensor_start_tile_id = args.per_core_N * me.x;
          for (std::uint32_t b = 0; b < args.batch; ++b) {
            std::uint32_t in1_block_start = in1_tensor_start_tile_id;
            for (std::uint32_t block = 0; block < args.num_blocks; ++block) {
              receive_block(cb_in0, in0_block_tiles, 0, me.y, in0_sender_sem, in0_receiver_sem);

              arc::cb_reserve_back(cb_in1, in1_block_tiles);
              read_in1_block(args, in1_block_start, s1, cb_in1);
              in1_block_start += args.in0_block_w * args.Nt;
              send_block(cb_in1, in1_block_tiles, args.num_cores_r - 1, in1_sender_sem,
                         in1_receiver_sem, in1_dests);
              arc::cb_push_back(cb_in1, in1_block_tiles);
            }
            if (args.bcast_B == 0) {
              in1_tensor_start_tile_id += args.KtNt;
            }
          }
        });

    // reader_bmm_tile_layout_in0_receiver_in1_receiver
    h.create_kernel<struct reader_in0_receiver_in1_receiver>(
        on(reader_noc1, in0_receiver_in1_receiver), [=] {
          const auto me = arc::this_core();
          for (std::uint32_t b = 0; b < args.batch; ++b) {
            for (std::uint32_t block = 0; block < args.num_blocks; ++block) {
              receive_block(cb_in0, in0_block_tiles, 0, me.y, in0_sender_sem, in0_receiver_sem);
              receive_block(cb_in1, in1_block_tiles, me.x, 0, in1_sender_sem, in1_receiver_sem);
            }
          }
        });

    // writer_bmm_tile_layout: each output subblock's tiles, row by row. One
    // kernel on two core sets: NoC 1 on the left column, NoC 0 elsewhere.
    const auto writer = [=] {
      const auto me = arc::this_core();
      std::uint32_t out_tensor_start_tile_id = me.x * per_core_N + me.y * per_core_M * Nt;
      for (std::uint32_t b = 0; b < B; ++b) {
        std::uint32_t out_tensor_sbh_start_tile_id = out_tensor_start_tile_id;
        for (std::uint32_t sbh = 0; sbh < in0_num_subblocks; ++sbh) {
          std::uint32_t out_tensor_sbw_start_tile_id = out_tensor_sbh_start_tile_id;
          for (std::uint32_t sbw = 0; sbw < in1_num_subblocks; ++sbw) {
            arc::cb_wait_front(cb_out0, out_subblock_num_tiles);
            std::uint32_t page = 0;
            std::uint32_t out_tensor_sb_row_start_tile_id = out_tensor_sbw_start_tile_id;
            for (std::uint32_t h = 0; h < out_subblock_h; ++h) {
              for (std::uint32_t w = 0; w < out_subblock_w; ++w) {
                arc::noc_async_write_page(out_tensor_sb_row_start_tile_id + w, s, cb_out0, page++);
              }
              out_tensor_sb_row_start_tile_id += Nt;
            }
            arc::noc_async_write_barrier();
            arc::cb_pop_front(cb_out0, out_subblock_num_tiles);
            out_tensor_sbw_start_tile_id += out_subblock_w;
          }
          out_tensor_sbh_start_tile_id += out_subblock_h * Nt;
        }
        out_tensor_start_tile_id += Mt * Nt;
      }
    };
    h.create_kernel<struct matmul_multicore_reuse_mcast_writer>(
        arc::data_movement_config{
            .cores = all_except_left_column,
            .processor = arc::data_movement_processor::riscv_0,
            .noc = arc::noc::noc_0,
        },
        writer);
    h.create_kernel<struct matmul_multicore_reuse_mcast_writer>(
        arc::data_movement_config{
            .cores = left_column,
            .processor = arc::data_movement_processor::riscv_0,
            .noc = arc::noc::noc_1,
        },
        writer);

    // bmm_large_block_zm, in matmul_host.hpp, as in matmul_multicore_reuse.
    h.create_kernel<struct matmul_multicore_reuse_mcast_compute>(
        arc::compute_config{.cores = all_cores}, [=] {
          matmul_host::bmm_large_block_zm(compute_args, cb_in0, cb_in1, cb_out0, cb_interm0);
        });
  });

  q.copy(dst_dram, std::span(result_vec)).wait_and_throw();
  result_vec = matmul_host::untilize(result_vec, M, N);

  return example::check_pcc("Matmul multicore reuse mcast", result_vec.size(),
                            matmul_host::pcc(golden_vec, result_vec), 0.98f);
}
