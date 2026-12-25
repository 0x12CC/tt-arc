// arc++ must reject this kernel, because the pack pass never creates it, so the
// pack TRISC would have no code to run.
#include <arc/arc.hpp>

int main() {
  arc::queue q;
  q.submit([&](arc::handler &h) {
#ifndef ARC_COMPILING_TRISC_PACK
    h.create_kernel<struct missing_pass_compute>(arc::compute_config{.cores = {{0, 0}}},
                                                 [] { arc::tile_regs_acquire(); });
#endif
  });
}
