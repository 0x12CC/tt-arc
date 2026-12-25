// arc++ must reject this kernel. Only the math pass names `limit`, so the
// closure differs between TRISCs, and one set of host arguments cannot fit all
// three. Built once with #ifdef and once with if constexpr
// (-DARC_TEST_IF_CONSTEXPR); both drop the name from the other passes.
#include <arc/arc.hpp>

#include <cstdint>

int main(int argc, char **) {
  arc::queue q;
  // Not a constant, so naming it captures it.
  const auto limit = static_cast<std::uint32_t>(argc);
  q.submit([&](arc::handler &h) {
    arc::circular_buffer<arc::bfloat16> cb(h, {.page_element_count = 32 * 32, .page_count = 2});
    h.create_kernel<struct capture_mismatch_compute>(arc::compute_config{.cores = {{0, 0}}}, [=] {
      arc::cb_wait_front(cb, 1);
#if defined(ARC_TEST_IF_CONSTEXPR)
      if constexpr (arc::current_trisc == arc::trisc::math) {
        for (std::uint32_t i = 0; i < limit; ++i) {
          arc::tile_regs_acquire();
        }
      }
#elif defined(ARC_COMPILING_TRISC_MATH)
      for (std::uint32_t i = 0; i < limit; ++i) {
        arc::tile_regs_acquire();
      }
#endif
      arc::cb_pop_front(cb, 1);
    });
  });
}
