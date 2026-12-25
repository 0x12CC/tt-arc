# ARC

ARC is an alternative programming model to tt-metal for Tenstorrent devices.
It expresses device kernels as C++ callables, with queues, buffers, and accessors
for host-side submission and data movement.

- **Direct driver access:** ARC uses tt-umd directly for device management,
  transfers, and kernel launch. It has no TT-Metalium dependency. The CI Docker
  image installs the tt-metalium packages only for tt-umd, the SFPI RISC-V
  sysroot, and ttsim's SoC descriptor.
- **AOT only:** `arc++` compiles kernels ahead of time and embeds the device image
  in the host executable. Runtime submission launches precompiled kernels;
  there is no JIT compilation support.

## Getting started

tt-metal's `eltwise_binary` programming example is a host program and three
kernel files: a reader, a compute kernel, and a writer. In ARC it is one
function. Each kernel is a lambda passed to `create_kernel`, and whatever it
captures (accessors, circular buffers, sizes) becomes its arguments:

```cpp
arc::queue q;
const arc::core_set core{{0, 0}};
const arc::buffer_config tiles{.element_count = n_tiles * 1024, .page_element_count = 1024};
arc::buffer<arc::bfloat16> a(q, tiles), b(q, tiles), sum(q, tiles);
q.copy(std::span(a_data), a);
q.copy(std::span(b_data), b);

q.submit([&](arc::handler &h) {
  auto src0 = h.get_access(a), src1 = h.get_access(b), dst = h.get_access(sum);
  const arc::circular_buffer_config two_tiles{
      .page_element_count = 1024, .page_count = 2, .cores = core};
  arc::circular_buffer<arc::bfloat16> in0(h, two_tiles), in1(h, two_tiles), out(h, two_tiles);

  h.create_kernel<struct reader>(
      {.cores = core, .processor = arc::data_movement_processor::riscv_0, .noc = arc::noc::noc_0},
      [=] {
        for (std::size_t i = 0; i < n_tiles; ++i) {
          arc::cb_reserve_back(in0, 1);
          arc::cb_reserve_back(in1, 1);
          arc::noc_async_read_page(i, src0, in0);
          arc::noc_async_read_page(i, src1, in1);
          arc::noc_async_read_barrier();
          arc::cb_push_back(in0, 1);
          arc::cb_push_back(in1, 1);
        }
      });
  h.create_kernel<struct compute>(arc::compute_config{.cores = core}, [=] {
    arc::compute_kernel_hw_startup(in0, in1, out);
    arc::add_init(in0, in1);
    for (std::size_t i = 0; i < n_tiles; ++i) {
      arc::cb_wait_front(in0, 1);
      arc::cb_wait_front(in1, 1);
      arc::tile_regs_acquire();
      arc::add_tiles(in0, in1, 0, 0, 0);
      arc::tile_regs_commit();
      arc::tile_regs_wait();
      arc::cb_reserve_back(out, 1);
      arc::pack_tile(0, out);
      arc::cb_push_back(out, 1);
      arc::cb_pop_front(in0, 1);
      arc::cb_pop_front(in1, 1);
      arc::tile_regs_release();
    }
  });
  h.create_kernel<struct writer>(
      {.cores = core, .processor = arc::data_movement_processor::riscv_1, .noc = arc::noc::noc_1},
      [=] {
        for (std::size_t i = 0; i < n_tiles; ++i) {
          arc::cb_wait_front(out, 1);
          arc::noc_async_write_page(i, dst, out);
          arc::noc_async_write_barrier();
          arc::cb_pop_front(out, 1);
        }
      });
});
q.copy(sum, std::span(result)).wait_and_throw();
```

The full port, with its check against the host, is
[test/eltwise_binary/main.cpp](test/eltwise_binary/main.cpp). To build ARC and
run a kernel on the simulator, follow
[Run your first ARC kernel](docs/getting-started.md). To run on a device host
without Docker, see [Build and run ARC without Docker](docs/native-build.md).

## Coming from tt-metal

Kernel bodies keep tt-metal's device API names. The host side differs:

| | tt-metal | ARC |
| --- | --- | --- |
| Kernel source | A separate file per kernel, named by path in `CreateKernel` | A lambda in the host source, passed to `handler::create_kernel<Name>` |
| Kernel arguments | `SetRuntimeArgs` on the host, `get_arg_val` on the device, by index | Lambda captures, checked against the host at build time |
| Circular buffers and semaphores | `CreateCircularBuffer` with a CB index, `CreateSemaphore` with an L1 address | `arc::circular_buffer<T>` and `arc::semaphore` objects, captured by the kernel |
| Kernel compilation | At run time, with a cache | Ahead of time by `arc++`, embedded in the executable |

Mistakes that tt-metal finds at run time, or not at all, fail the ARC build:
host and device disagreeing on a kernel's captures, a kernel capturing a
pointer, or a compute kernel calling a NoC function.

If you know SYCL, the host side will look familiar: `queue::submit` passes a
`handler` to your function, `get_access` makes an accessor from a `buffer`, and
`wait_and_throw` rethrows failures. ARC is to tt-metal roughly what SYCL is to
OpenCL, but it is not a SYCL implementation.

## Documentation

- [Run your first ARC kernel](docs/getting-started.md) builds ARC in Docker and
  runs a kernel on the simulator.
- [Build and run ARC without Docker](docs/native-build.md) builds ARC on a host
  with Tenstorrent devices.
- [How the ARC runtime works](docs/runtime.md) and
  [How ARC compiles kernels](docs/compiler.md) explain the design.
- [ARC for tt-metal programmers](docs/tt-metal.md) maps tt-metal's API to ARC's.
- [ttsim workarounds](docs/ttsim.md) lists the code that exists only for the
  simulator.
- [Contributing to ARC](CONTRIBUTING.md) says what to do before you open a pull
  request.

The headers under `include/arc/detail` document each type and operation.

ARC programs the hardware directly, so its device code depends on Blackhole
details such as the baby RISC-V memory map, soft reset, memory ordering, and NoC
registers. [tt-isa-documentation](https://github.com/tenstorrent/tt-isa-documentation)
describes these. Start with its
[BlackholeA0](https://github.com/tenstorrent/tt-isa-documentation/tree/main/BlackholeA0)
tree.

## License

ARC is licensed under the [MIT License](LICENSE).
