// Measures the costs that decide how to fuse a small LLM's decode step into
// megakernels: what one submission costs as the core count and the number of
// RISCs per core grow, how long matmul_tiles with a bfloat16 or bfp8_b in1
// and a copy-and-pack round trip take per tile on one core, and what exp_tile
// and a short arc::sfpu pass cost per call. Prints one line per measurement.
//
// Every compute kernel here starts in one DST mode: bfloat16 in costs_arc and
// float32 in costs_arc_float32, built with ARC_COSTS_FLOAT32. When all the
// compute kernels of an image share a mode, LTO folds the mode to a constant,
// as it does for a real program. An image that mixes modes checks the mode
// at run time on every SFPU row load and store, which costs about 13% on
// arc::sfpu x * x - x.
//
// costs_arc_fidelities, built with ARC_COSTS_FIDELITIES, times matmul_tiles
// at each math_fidelity instead. Its image calls matmul_init with all four,
// so matmul_tiles reads its phase count at run time, where costs_arc's image,
// with HiFi4 only, folds it to a constant.
//
// Per-tile times come from the difference between two launches that differ
// only in repetitions, so launch cost cancels out.

#include <arc/arc.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <print>
#include <span>
#include <utility>
#include <vector>

namespace {

#ifdef ARC_COSTS_FLOAT32
constexpr auto dst_mode = arc::dst_accumulation::float32;
constexpr const char *dst_name = "float32";
#else
constexpr auto dst_mode = arc::dst_accumulation::bfloat16;
constexpr const char *dst_name = "bf16";
#endif

#ifdef ARC_COSTS_FIDELITIES
constexpr bool all_fidelities = true;
#else
constexpr bool all_fidelities = false;
#endif

struct empty_brisc;
struct empty_ncrisc;
struct empty_compute;
struct matmul_reader;
struct matmul_writer;
struct matmul_compute;
struct copy_reader;
struct copy_drain;
struct copy_compute;
struct sfpu_reader;
struct sfpu_drain;
struct sfpu_compute;

using clock_type = std::chrono::steady_clock;
constexpr std::size_t tile_elements = 32 * 32;

double seconds_since(clock_type::time_point start) {
  return std::chrono::duration<double>(clock_type::now() - start).count();
}

// The fastest of `runs` calls to `run`, in seconds. The fastest run is the one
// least disturbed by the host.
template <typename Run> double fastest(int runs, Run run) {
  double best = 1e30;
  for (int i = 0; i < runs; ++i) {
    const auto start = clock_type::now();
    run();
    best = std::min(best, seconds_since(start));
  }
  return best;
}

double launch_seconds(arc::queue &q, const arc::core_set &cores, bool all_riscs) {
  const auto submit = [&] {
    q.submit([&](arc::handler &h) {
       h.create_kernel<empty_brisc>(
           arc::data_movement_config{.cores = cores,
                                     .processor = arc::data_movement_processor::riscv_0,
                                     .noc = arc::noc::noc_0},
           [] {});
       if (all_riscs) {
         h.create_kernel<empty_ncrisc>(
             arc::data_movement_config{.cores = cores,
                                       .processor = arc::data_movement_processor::riscv_1,
                                       .noc = arc::noc::noc_1},
             [] {});
         h.create_kernel<empty_compute>(arc::compute_config{.cores = cores}, [] {});
       }
     }).wait_and_throw();
  };
  submit(); // The first lookup of an image parses it.
  return fastest(20, submit);
}

// Runs `repetitions` matmul_tiles on one pair of tiles into one DST tile, at
// `fidelity`, which must be HiFi4 unless all_fidelities. `b` holds one tile
// in `b_format`.
void run_matmul(arc::queue &q, arc::buffer<arc::bfloat16> &a, arc::buffer<std::uint8_t> &b,
                arc::data_format b_format, arc::buffer<arc::bfloat16> &out,
                std::uint32_t repetitions,
                arc::math_fidelity fidelity = arc::math_fidelity::hifi4) {
  const auto phases = static_cast<std::uint32_t>(fidelity);
  const arc::core_set core{{0, 0}};
  const arc::circular_buffer_config cb_config{
      .page_element_count = tile_elements, .page_count = 1, .cores = core};
  q.submit([&](arc::handler &h) {
     auto a_dram = h.get_access(a);
     auto b_dram = h.get_access(b);
     auto out_dram = h.get_access(out);
     arc::circular_buffer<arc::bfloat16> in0(h, cb_config);
     arc::circular_buffer<std::uint8_t> in1(h, {.page_element_count = arc::tile_bytes(b_format),
                                                .page_count = 1,
                                                .cores = core,
                                                .format = b_format});
     arc::circular_buffer<arc::bfloat16> result(h, cb_config);
     h.create_kernel<matmul_reader>(
         arc::data_movement_config{.cores = core,
                                   .processor = arc::data_movement_processor::riscv_1,
                                   .noc = arc::noc::noc_1},
         [=] {
           arc::cb_reserve_back(in0, 1);
           arc::cb_reserve_back(in1, 1);
           arc::noc_async_read_page(0, a_dram, in0);
           arc::noc_async_read_page(0, b_dram, in1);
           arc::noc_async_read_barrier();
           arc::cb_push_back(in0, 1);
           arc::cb_push_back(in1, 1);
         });
     h.create_kernel<matmul_writer>(
         arc::data_movement_config{.cores = core,
                                   .processor = arc::data_movement_processor::riscv_0,
                                   .noc = arc::noc::noc_0},
         [=] {
           arc::cb_wait_front(result, 1);
           arc::noc_async_write_page(0, out_dram, result);
           arc::noc_async_write_barrier();
           arc::cb_pop_front(result, 1);
         });
     h.create_kernel<matmul_compute>(arc::compute_config{.cores = core}, [=] {
       arc::compute_kernel_hw_startup<arc::src_order::reverse, dst_mode>(in0, in1, result);
       using arc::math_fidelity;
       if constexpr (all_fidelities) {
         if (phases == static_cast<std::uint32_t>(math_fidelity::lofi)) {
           arc::matmul_init<math_fidelity::lofi>(in0, in1);
         } else if (phases == static_cast<std::uint32_t>(math_fidelity::hifi2)) {
           arc::matmul_init<math_fidelity::hifi2>(in0, in1);
         } else if (phases == static_cast<std::uint32_t>(math_fidelity::hifi3)) {
           arc::matmul_init<math_fidelity::hifi3>(in0, in1);
         } else {
           arc::matmul_init(in0, in1);
         }
       } else {
         arc::matmul_init(in0, in1);
       }
       arc::cb_wait_front(in0, 1);
       arc::cb_wait_front(in1, 1);
       arc::tile_regs_acquire();
       for (std::uint32_t i = 0; i < repetitions; ++i) {
         arc::matmul_tiles(in0, in1, 0, 0, 0);
       }
       arc::tile_regs_commit();
       arc::tile_regs_wait();
       arc::cb_reserve_back(result, 1);
       arc::pack_tile(0, result);
       arc::cb_push_back(result, 1);
       arc::tile_regs_release();
       arc::cb_pop_front(in0, 1);
       arc::cb_pop_front(in1, 1);
     });
   }).wait_and_throw();
}

// Runs `repetitions` rounds of copy_tile into DST and pack_tile out of it, the
// unpack-math-pack round trip every fused step between matmuls pays. A data-
// movement kernel pops each packed tile without moving it.
void run_copy_pack(arc::queue &q, arc::buffer<arc::bfloat16> &a, std::uint32_t repetitions) {
  const arc::core_set core{{0, 0}};
  const arc::circular_buffer_config in_config{
      .page_element_count = tile_elements, .page_count = 1, .cores = core};
  const arc::circular_buffer_config out_config{
      .page_element_count = tile_elements, .page_count = 2, .cores = core};
  q.submit([&](arc::handler &h) {
     auto a_dram = h.get_access(a);
     arc::circular_buffer<arc::bfloat16> in(h, in_config);
     arc::circular_buffer<arc::bfloat16> result(h, out_config);
     h.create_kernel<copy_reader>(
         arc::data_movement_config{.cores = core,
                                   .processor = arc::data_movement_processor::riscv_1,
                                   .noc = arc::noc::noc_1},
         [=] {
           arc::cb_reserve_back(in, 1);
           arc::noc_async_read_page(0, a_dram, in);
           arc::noc_async_read_barrier();
           arc::cb_push_back(in, 1);
         });
     h.create_kernel<copy_drain>(
         arc::data_movement_config{.cores = core,
                                   .processor = arc::data_movement_processor::riscv_0,
                                   .noc = arc::noc::noc_0},
         [=] {
           for (std::uint32_t i = 0; i < repetitions; ++i) {
             arc::cb_wait_front(result, 1);
             arc::cb_pop_front(result, 1);
           }
         });
     h.create_kernel<copy_compute>(arc::compute_config{.cores = core}, [=] {
       arc::compute_kernel_hw_startup<dst_mode>(in, result);
       arc::copy_init(in);
       arc::cb_wait_front(in, 1);
       for (std::uint32_t i = 0; i < repetitions; ++i) {
         arc::tile_regs_acquire();
         arc::copy_tile(in, 0, 0);
         arc::tile_regs_commit();
         arc::tile_regs_wait();
         arc::cb_reserve_back(result, 1);
         arc::pack_tile(0, result);
         arc::cb_push_back(result, 1);
         arc::tile_regs_release();
       }
       arc::cb_pop_front(in, 1);
     });
   }).wait_and_throw();
}

// What run_sfpu repeats on one DST tile.
enum sfpu_case : std::uint32_t {
  sfpu_exp,      // exp_tile
  sfpu_multiply, // x * x - x on every row, through arc::sfpu
};

// Runs `repetitions` of `operation` on one DST tile inside one acquire.
void run_sfpu(arc::queue &q, arc::buffer<arc::bfloat16> &a, std::uint32_t repetitions,
              sfpu_case operation) {
  const arc::core_set core{{0, 0}};
  const arc::circular_buffer_config cb_config{
      .page_element_count = tile_elements, .page_count = 1, .cores = core};
  const std::uint32_t mode = operation;
  q.submit([&](arc::handler &h) {
     auto a_dram = h.get_access(a);
     arc::circular_buffer<arc::bfloat16> in(h, cb_config);
     arc::circular_buffer<arc::bfloat16> result(h, cb_config);
     h.create_kernel<sfpu_reader>(
         arc::data_movement_config{.cores = core,
                                   .processor = arc::data_movement_processor::riscv_1,
                                   .noc = arc::noc::noc_1},
         [=] {
           arc::cb_reserve_back(in, 1);
           arc::noc_async_read_page(0, a_dram, in);
           arc::noc_async_read_barrier();
           arc::cb_push_back(in, 1);
         });
     h.create_kernel<sfpu_drain>(
         arc::data_movement_config{.cores = core,
                                   .processor = arc::data_movement_processor::riscv_0,
                                   .noc = arc::noc::noc_0},
         [=] {
           arc::cb_wait_front(result, 1);
           arc::cb_pop_front(result, 1);
         });
     h.create_kernel<sfpu_compute>(arc::compute_config{.cores = core}, [=] {
       arc::compute_kernel_hw_startup<dst_mode>(in, result);
       arc::copy_init(in);
       arc::exp_tile_init();
       arc::cb_wait_front(in, 1);
       arc::tile_regs_acquire();
       arc::copy_tile(in, 0, 0);
       for (std::uint32_t i = 0; i < repetitions; ++i) {
         if (mode == sfpu_exp) {
           arc::exp_tile(0);
         } else {
           arc::sfpu::for_each_face(0, [](std::uint32_t row) {
             for (std::uint32_t r = 0; r < arc::sfpu::rows_per_face; ++r) {
               arc::sfpu::vfloat x = arc::sfpu::dst_reg[row + r];
               arc::sfpu::dst_reg[row + r] = x * x - x;
             }
           });
         }
       }
       arc::tile_regs_commit();
       arc::tile_regs_wait();
       arc::cb_reserve_back(result, 1);
       arc::pack_tile(0, result);
       arc::cb_push_back(result, 1);
       arc::tile_regs_release();
       arc::cb_pop_front(in, 1);
     });
   }).wait_and_throw();
}

// A DRAM buffer holding one zero tile in `format`.
arc::buffer<std::uint8_t> zero_tile(arc::queue &q, arc::data_format format) {
  const auto bytes = arc::tile_bytes(format);
  arc::buffer<std::uint8_t> tile(q, {.element_count = bytes, .page_element_count = bytes});
  const std::vector<std::uint8_t> zeros(bytes, 0);
  q.copy(std::span(zeros), tile).wait_and_throw();
  return tile;
}

// Seconds per repetition, from two runs that differ only in repetitions.
template <typename Run> double per_repetition(Run run, std::uint32_t few, std::uint32_t many) {
  run(few); // Warm the image lookup.
  const double t_few = fastest(5, [&] { run(few); });
  const double t_many = fastest(5, [&] { run(many); });
  return (t_many - t_few) / (many - few);
}

} // namespace

int main() {
  arc::queue q;
  if constexpr (all_fidelities) {
    const auto dram_tile = arc::buffer_config{.element_count = tile_elements,
                                              .page_element_count = tile_elements,
                                              .location = arc::address_space::dram};
    arc::buffer<arc::bfloat16> a(q, dram_tile);
    auto b = zero_tile(q, arc::data_format::float16_b);
    arc::buffer<arc::bfloat16> out(q, dram_tile);
    const std::vector<arc::bfloat16> zeros(tile_elements, 0);
    q.copy(std::span(zeros), a).wait_and_throw();
    constexpr std::pair<arc::math_fidelity, const char *> fidelities[] = {
        {arc::math_fidelity::lofi, "LoFi"},
        {arc::math_fidelity::hifi2, "HiFi2"},
        {arc::math_fidelity::hifi3, "HiFi3"},
        {arc::math_fidelity::hifi4, "HiFi4"}};
    for (const auto &[fidelity, name] : fidelities) {
      const double matmul = per_repetition(
          [&](std::uint32_t n) {
            run_matmul(q, a, b, arc::data_format::float16_b, out, n, fidelity);
          },
          1000, 101000);
      std::println("matmul_tiles, 32x32x32 bf16 {:5}, {:7} DST: {:8.1f} ns/tile", name, dst_name,
                   1e9 * matmul);
    }
    return EXIT_SUCCESS;
  }
  const auto grid = q.compute_grid_size();
  const arc::core_set one_core{{0, 0}};
  const arc::core_set all_cores(arc::core_range{{0, 0}, {grid.x - 1, grid.y - 1}});
  std::println("grid {}x{} = {} cores", grid.x, grid.y, all_cores.size());

  std::println("launch, 1 core, BRISC only:           {:8.3f} ms",
               1e3 * launch_seconds(q, one_core, false));
  std::println("launch, 1 core, all 5 RISCs:          {:8.3f} ms",
               1e3 * launch_seconds(q, one_core, true));
  std::println("launch, {} cores, BRISC only:        {:8.3f} ms", all_cores.size(),
               1e3 * launch_seconds(q, all_cores, false));
  std::println("launch, {} cores, all 5 RISCs:       {:8.3f} ms", all_cores.size(),
               1e3 * launch_seconds(q, all_cores, true));

  const auto dram_tile = arc::buffer_config{.element_count = tile_elements,
                                            .page_element_count = tile_elements,
                                            .location = arc::address_space::dram};
  arc::buffer<arc::bfloat16> a(q, dram_tile);
  arc::buffer<arc::bfloat16> out(q, dram_tile);
  // Zeros keep the accumulating sum finite however many repetitions run.
  const std::vector<arc::bfloat16> zeros(tile_elements, 0);
  q.copy(std::span(zeros), a).wait_and_throw();

  constexpr std::pair<arc::data_format, const char *> b_formats[] = {
      {arc::data_format::float16_b, "bf16  "}, {arc::data_format::bfp8_b, "bfp8_b"}};
  for (const auto &[format, name] : b_formats) {
    auto b = zero_tile(q, format);
    const double matmul =
        per_repetition([&](std::uint32_t n) { run_matmul(q, a, b, format, out, n); }, 1000, 101000);
    std::println("matmul_tiles, 32x32x32 bf16 x {} HiFi4, {:7} DST: {:8.1f} ns/tile", name,
                 dst_name, 1e9 * matmul);
  }

  const double copy_pack =
      per_repetition([&](std::uint32_t n) { run_copy_pack(q, a, n); }, 1000, 51000);
  std::println("copy_tile + pack_tile, {:7} DST:      {:8.1f} ns/tile", dst_name, 1e9 * copy_pack);

  const double exp =
      per_repetition([&](std::uint32_t n) { run_sfpu(q, a, n, sfpu_exp); }, 1000, 21000);
  std::println("exp_tile, {:7} DST:                {:8.1f} ns/tile", dst_name, 1e9 * exp);
  const double multiply =
      per_repetition([&](std::uint32_t n) { run_sfpu(q, a, n, sfpu_multiply); }, 1000, 21000);
  std::println("arc::sfpu x * x - x, {:7} DST:     {:8.1f} ns/tile", dst_name, 1e9 * multiply);
  return EXIT_SUCCESS;
}
