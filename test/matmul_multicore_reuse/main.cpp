// ARC port of tt-metal's matmul_multicore_reuse example at v0.80.0:
// https://github.com/tenstorrent/tt-metal/tree/v0.80.0/tt_metal/programming_examples/matmul/matmul_multicore_reuse
//
// Differences from upstream:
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

int main() {
  arc::queue q;

  // C (M x N) = A (M x K) x B (K x N), in 32x32 tiles, for a batch of B.
  constexpr std::uint32_t M = 640;
  constexpr std::uint32_t N = 640;
  constexpr std::uint32_t K = 640;
  constexpr std::uint32_t B = 1;
  constexpr std::uint32_t Mt = M / 32;
  constexpr std::uint32_t Kt = K / 32;
  constexpr std::uint32_t Nt = N / 32;
  constexpr std::size_t elements_per_tile = 32 * 32;
  // The reader does not reuse B across a batch.
  constexpr std::uint32_t bcast_batch = 0;

  // Each core computes a per_core_M x per_core_N block of output tiles. It
  // reads A's block row and B's block column in K blocks of in0_block_w
  // tiles, and computes its block one out_subblock_h x out_subblock_w
  // subblock (one DST acquire) at a time.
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

  // Block (y, x) of the num_blocks_y x num_blocks_x output blocks runs on
  // core n = y * num_blocks_x + x, the nth core of the grid in row-major
  // order, as in tt-metal. tt-metal passes each core its block's tile offsets
  // as runtime arguments. ARC captures one set of arguments for all cores, so
  // each kernel computes its block from arc::this_core().
  const std::uint32_t num_blocks_y = Mt / per_core_M;
  const std::uint32_t num_blocks_x = Nt / per_core_N;
  const std::uint32_t num_blocks_total = num_blocks_y * num_blocks_x;
  if (num_blocks_total > grid.x * grid.y) {
    std::println("{} blocks do not fit the {}x{} grid", num_blocks_total, grid.x, grid.y);
    return EXIT_FAILURE;
  }
  arc::core_set all_cores;
  for (std::uint32_t n = 0; n < num_blocks_total; ++n) {
    all_cores.push_back({n % grid.x, n / grid.x});
  }
  std::println("Grid {}x{}, {} cores", grid.x, grid.y, all_cores.size());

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

    // reader_bmm_tile_layout: for each K block, A's per_core_M x in0_block_w
    // tiles and B's in0_block_w x per_core_N tiles, each row by row.
    h.create_kernel<struct matmul_multicore_reuse_reader>(
        arc::data_movement_config{
            .cores = all_cores,
            .processor = arc::data_movement_processor::riscv_1,
            .noc = arc::noc::noc_1,
        },
        [=] {
          const std::uint32_t n = arc::this_core().index;
          const std::uint32_t output_idx_y = n / num_blocks_x;
          const std::uint32_t output_idx_x = n % num_blocks_x;
          std::uint32_t in0_tensor_start_tile_id = Kt * per_core_M * output_idx_y;
          std::uint32_t in1_tensor_start_tile_id = per_core_N * output_idx_x;
          for (std::uint32_t b = 0; b < B; ++b) {
            std::uint32_t in0_tensor_current_block_start_tile_id = in0_tensor_start_tile_id;
            std::uint32_t in1_tensor_current_block_start_tile_id = in1_tensor_start_tile_id;
            for (std::uint32_t block = 0; block < num_blocks; ++block) {
              arc::cb_reserve_back(cb_in0, in0_block_tiles);
              arc::cb_reserve_back(cb_in1, in1_block_tiles);

              std::uint32_t page = 0;
              std::uint32_t in0_tensor_row_start_tile_id = in0_tensor_current_block_start_tile_id;
              for (std::uint32_t h = 0; h < per_core_M; ++h) {
                for (std::uint32_t w = 0; w < in0_block_w; ++w) {
                  arc::noc_async_read_page(in0_tensor_row_start_tile_id + w, s0, cb_in0, page++);
                }
                in0_tensor_row_start_tile_id += Kt;
              }
              in0_tensor_current_block_start_tile_id += in0_block_w;

              page = 0;
              std::uint32_t in1_tensor_row_start_tile_id = in1_tensor_current_block_start_tile_id;
              for (std::uint32_t h = 0; h < in0_block_w; ++h) {
                for (std::uint32_t w = 0; w < per_core_N; ++w) {
                  arc::noc_async_read_page(in1_tensor_row_start_tile_id + w, s1, cb_in1, page++);
                }
                in1_tensor_row_start_tile_id += Nt;
              }
              in1_tensor_current_block_start_tile_id += in0_block_w * Nt;

              arc::noc_async_read_barrier();
              arc::cb_push_back(cb_in0, in0_block_tiles);
              arc::cb_push_back(cb_in1, in1_block_tiles);
            }
            if (bcast_batch == 0) {
              in1_tensor_start_tile_id += Kt * Nt;
            }
            in0_tensor_start_tile_id += Mt * Kt;
          }
        });

    // writer_bmm_tile_layout: each output subblock's tiles, row by row.
    h.create_kernel<struct matmul_multicore_reuse_writer>(
        arc::data_movement_config{
            .cores = all_cores,
            .processor = arc::data_movement_processor::riscv_0,
            .noc = arc::noc::noc_0,
        },
        [=] {
          const std::uint32_t n = arc::this_core().index;
          const std::uint32_t output_idx_y = n / num_blocks_x;
          const std::uint32_t output_idx_x = n % num_blocks_x;
          std::uint32_t out_tensor_start_tile_id =
              output_idx_x * per_core_N + output_idx_y * per_core_M * Nt;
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
                    arc::noc_async_write_page(out_tensor_sb_row_start_tile_id + w, s, cb_out0,
                                              page++);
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
        });

    // bmm_large_block_zm, in matmul_host.hpp.
    h.create_kernel<struct matmul_multicore_reuse_compute>(
        arc::compute_config{.cores = all_cores}, [=] {
          matmul_host::bmm_large_block_zm(compute_args, cb_in0, cb_in1, cb_out0, cb_interm0);
        });
  });

  q.copy(dst_dram, std::span(result_vec)).wait_and_throw();
  result_vec = matmul_host::untilize(result_vec, M, N);

  return example::check_pcc("Matmul multicore reuse", result_vec.size(),
                            matmul_host::pcc(golden_vec, result_vec), 0.99f);
}
