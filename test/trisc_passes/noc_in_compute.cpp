// The link must fail: a compute kernel cannot use the NoC, so no TRISC support
// library defines the NoC functions.
#include <arc/arc.hpp>

int main() {
  arc::queue q;
  arc::buffer<arc::bfloat16> dram(q, {.element_count = 32 * 32,
                                      .page_element_count = 32 * 32,
                                      .location = arc::address_space::dram,
                                      .layout = arc::layout::interleaved});
  q.submit([&](arc::handler &h) {
    auto src = h.get_access(dram);
    arc::circular_buffer<arc::bfloat16> cb(h, {.page_element_count = 32 * 32, .page_count = 2});
    h.create_kernel<struct noc_compute>(arc::compute_config{.cores = {{0, 0}}},
                                        [=] { arc::noc_async_read_page(0, src, cb); });
  });
}
