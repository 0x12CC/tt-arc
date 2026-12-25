# Run your first ARC kernel

In this tutorial, we build ARC, write a program whose kernel copies one page
of DRAM through L1, and run it on ttsim, Tenstorrent's Blackhole simulator. No
Tenstorrent device is needed.

We build in the CI's Docker image, which has the toolchain and ttsim. To build
without Docker, follow [Build and run ARC without Docker](native-build.md)
instead, then continue from [Write the program](#write-the-program).

## Build ARC

1. From the root of the ARC checkout, build the image at the tt-metalium
   release CI uses:

	```bash
	docker/scripts/build.sh --build-arg METAL_REF=v0.80.0
	```

2. Start a shell in the image. It mounts your home directory, so the checkout
   must be under it:

	```bash
	docker/scripts/run.sh
	```

3. In that shell, change to the checkout and build ARC:

	```bash
	cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
	cmake --build build
	```

	The build produces `build/arc++`, the compiler for ARC programs.

## Write the program

Save this as `example.cpp`:

```cpp
#include <arc/arc.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <span>

int main() {
  std::array<std::uint32_t, 16> input{};
  std::array<std::uint32_t, 16> output{};
  for (std::uint32_t index = 0; index < input.size(); ++index) {
    input[index] = index + 1;
  }

  arc::queue q;
  arc::buffer<std::uint32_t> source(
      q, {.element_count = 16, .page_element_count = 16});
  arc::buffer<std::uint32_t> destination(
      q, {.element_count = 16, .page_element_count = 16});
  arc::buffer<std::uint32_t> scratch(
      q, {.element_count = 16,
          .page_element_count = 16,
          .location = arc::address_space::l1,
          .cores = {{0, 0}}});

  q.copy(std::span<const std::uint32_t>(input), source);
  q.submit([&](arc::handler &h) {
    auto in = h.get_access(source);
    auto out = h.get_access(destination);
    auto local = h.get_access(scratch);
    h.create_kernel<struct copy_page>(
        {.cores = {{0, 0}},
         .processor = arc::data_movement_processor::riscv_0,
         .noc = arc::noc::noc_0},
        [=] {
          arc::noc_async_read_page(0, in, local);
          arc::noc_async_read_barrier();
          arc::noc_async_write_page(0, out, local);
          arc::noc_async_write_barrier();
        });
  });
  q.copy(destination, std::span(output)).wait_and_throw();

  const bool copied = std::equal(input.begin(), input.end(), output.begin());
  std::puts(copied ? "Copied 16 words" : "Copy failed");
  return copied ? 0 : 1;
}
```

The program makes two DRAM buffers and an L1 buffer on core (0, 0), and
uploads the input. The function passed to `submit` runs on the host. The
lambda passed to `create_kernel` is the kernel, and it runs on BRISC, core (0,
0)'s first data-movement RISC. It reads the page from DRAM into L1, then writes
it back to the second DRAM buffer. The last copy downloads the result.
`wait_and_throw` waits for it and rethrows any failure from the work queued
before it.

## Compile and run it

1. Compile the program with `arc++`:

	```bash
	build/arc++ -O2 example.cpp -o example
	```

	`arc++` compiles the kernel for the device and embeds it in `example`.
	Plain Clang cannot build this program.

2. Run it on ttsim. If you built without Docker, use the path of the
	`libttsim.so` you downloaded in
	[Run the tests](native-build.md#run-the-tests).

	```bash
	ARC_SIMULATOR_PATH=/opt/tenstorrent/ttsim/blackhole/libttsim.so ./example
	```

	The output ends with `Copied 16 words`.

Without `ARC_SIMULATOR_PATH`, the program opens a Tenstorrent device instead.

## Next steps

- [How the ARC runtime works](runtime.md) explains queues, memory, and how
  kernels launch.
- [How ARC compiles kernels](compiler.md) explains what `arc++` did in step 1.
- [ARC for tt-metal programmers](tt-metal.md) maps tt-metal's API to ARC's.
- The programs under `test/` are larger examples, ported from tt-metal's
  programming examples. Start with
  [test/dram/main.cpp](../test/dram/main.cpp).
