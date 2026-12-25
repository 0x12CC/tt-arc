// ARC port of tt-metal's matmul_single_core example at v0.80.0:
// https://github.com/tenstorrent/tt-metal/tree/v0.80.0/tt_metal/programming_examples/matmul/matmul_single_core
//
// Differences from upstream:
// - Seeds the generator with 42, where upstream seeds it from std::random_device.
// - Fills the output buffer with NaN before the launch.

#include "../common/example.hpp"
#include "../common/matmul_host.hpp"

#include <arc/arc.hpp>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

using matmul_host::to_bfloat16;

int main() {
  arc::queue q;
  arc::core_coord core{0, 0};

  // C (M x N) = A (M x K) x B (K x N), in 32x32 tiles.
  constexpr std::uint32_t M = 640;
  constexpr std::uint32_t N = 640;
  constexpr std::uint32_t K = 640;
  constexpr std::uint32_t Mt = M / 32;
  constexpr std::uint32_t Kt = K / 32;
  constexpr std::uint32_t Nt = N / 32;
  constexpr std::size_t elements_per_tile = 32 * 32;
  // Two pages per circular buffer let each producer fill one tile while its
  // consumer works on the other.
  constexpr std::size_t tiles_per_cb = 2;

  arc::buffer<arc::bfloat16> src0_dram(q, example::dram_tiles(M * K));
  arc::buffer<arc::bfloat16> src1_dram(q, example::dram_tiles(K * N));
  arc::buffer<arc::bfloat16> dst_dram(q, example::dram_tiles(M * N));

  const arc::circular_buffer_config cb_config{
      .page_element_count = elements_per_tile,
      .page_count = tiles_per_cb,
      .cores = {core},
  };

  // A and B are random in [0, 1).
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  std::vector<arc::bfloat16> src0_vec(M * K);
  std::vector<arc::bfloat16> src1_vec(K * N);
  for (auto &v : src0_vec) {
    v = to_bfloat16(dist(rng));
  }
  for (auto &v : src1_vec) {
    v = to_bfloat16(dist(rng));
  }
  const auto golden_vec = matmul_host::golden_matmul(src0_vec, src1_vec, M, N, K);

  // The device reads and writes whole 32x32 tiles, each stored as four
  // 16x16 faces. q.copy reads these vectors asynchronously, so they must
  // outlive the queue's work.
  const auto src0_tiled = matmul_host::tilize(src0_vec, M, K);
  const auto src1_tiled = matmul_host::tilize(src1_vec, K, N);
  q.copy(std::span(src0_tiled), src0_dram);
  q.copy(std::span(src1_tiled), src1_dram);
  auto result_vec = example::nan_filled(q, dst_dram);

  // For each output tile (mt, nt), the reader feeds the tiles of A's row mt
  // and B's column nt in K order. Compute accumulates their products in DST
  // and passes the output tile to the writer.
  q.submit([&](arc::handler &h) {
    auto src0 = h.get_access(src0_dram);
    auto src1 = h.get_access(src1_dram);
    auto dst = h.get_access(dst_dram);
    arc::circular_buffer<arc::bfloat16> cb_in0(h, cb_config);
    arc::circular_buffer<arc::bfloat16> cb_in1(h, cb_config);
    arc::circular_buffer<arc::bfloat16> cb_out(h, cb_config);

    h.create_kernel<struct matmul_single_core_reader>(
        arc::data_movement_config{
            .cores = {core},
            .processor = arc::data_movement_processor::riscv_1,
            .noc = arc::noc::noc_1,
        },
        [=] {
          for (std::uint32_t mt = 0; mt < Mt; ++mt) {
            for (std::uint32_t nt = 0; nt < Nt; ++nt) {
              for (std::uint32_t kt = 0; kt < Kt; ++kt) {
                arc::cb_reserve_back(cb_in0, 1);
                arc::noc_async_read_page(mt * Kt + kt, src0, cb_in0);
                arc::noc_async_read_barrier();
                arc::cb_push_back(cb_in0, 1);

                arc::cb_reserve_back(cb_in1, 1);
                arc::noc_async_read_page(kt * Nt + nt, src1, cb_in1);
                arc::noc_async_read_barrier();
                arc::cb_push_back(cb_in1, 1);
              }
            }
          }
        });

    h.create_kernel<struct matmul_single_core_writer>(
        arc::data_movement_config{
            .cores = {core},
            .processor = arc::data_movement_processor::riscv_0,
            .noc = arc::noc::noc_0,
        },
        [=] {
          for (std::uint32_t m = 0; m < Mt; ++m) {
            for (std::uint32_t n = 0; n < Nt; ++n) {
              arc::cb_wait_front(cb_out, 1);
              arc::noc_async_write_page(m * Nt + n, dst, cb_out);
              arc::noc_async_write_barrier();
              arc::cb_pop_front(cb_out, 1);
            }
          }
        });

    // tt-metal builds this kernel with MathFidelity::HiFi4, which is what
    // matmul_tiles runs.
    h.create_kernel<struct matmul_single_core_compute>(arc::compute_config{.cores = {core}}, [=] {
      arc::compute_kernel_hw_startup<arc::src_order::reverse>(cb_in0, cb_in1, cb_out);
      arc::matmul_init(cb_in0, cb_in1);

      for (std::uint32_t mt = 0; mt < Mt; ++mt) {
        for (std::uint32_t nt = 0; nt < Nt; ++nt) {
          arc::tile_regs_acquire();
          for (std::uint32_t kt = 0; kt < Kt; ++kt) {
            arc::cb_wait_front(cb_in0, 1);
            arc::cb_wait_front(cb_in1, 1);
            arc::matmul_tiles(cb_in0, cb_in1, 0, 0, 0);
            arc::cb_pop_front(cb_in0, 1);
            arc::cb_pop_front(cb_in1, 1);
          }
          arc::tile_regs_commit();
          arc::tile_regs_wait();
          arc::cb_reserve_back(cb_out, 1);
          arc::pack_tile(0, cb_out);
          arc::cb_push_back(cb_out, 1);
          arc::tile_regs_release();
        }
      }
    });
  });

  q.copy(dst_dram, std::span(result_vec)).wait_and_throw();
  result_vec = matmul_host::untilize(result_vec, M, N);

  return example::check_pcc("Matmul single core", result_vec.size(),
                            matmul_host::pcc(golden_vec, result_vec), 0.97f);
}
