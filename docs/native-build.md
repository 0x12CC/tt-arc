# Build and run ARC without Docker

This guide builds ARC on an x86_64 Linux host that has Tenstorrent devices, then runs
the DRAM loopback example on hardware. You do not need root access or Docker. All
dependencies go into one directory, about 5.5 GB.

The steps were tested on Ubuntu 22.04 with a Blackhole p150 Loudbox (KMD 2.8.0,
firmware 19.12.0).

The Docker image gets its dependencies from apt and from the tt-metal release
packages. Without root, this guide gets them from these sources instead:

- LLVM and Clang 23.1.4 from conda-forge. The Docker image also uses LLVM 23.
- libstdc++ from GCC 14, from conda-forge. `test/dram/main.cpp` includes `<print>`,
  which libstdc++ 12 (the newest GCC on Ubuntu 22.04) does not provide.
- tt-umd built from source at `5437fe38`, the commit pinned by tt-metal v0.80.0.
- The sfpi 7.85.0 RISC-V sysroot, the version pinned by tt-metal v0.80.0.

## Choose a dependency directory

Set `ARC_DEPS` to an empty directory. Every later step uses this variable.

```bash
export ARC_DEPS=$HOME/arc-deps
mkdir -p "$ARC_DEPS"
```

## Install the toolchain

1. Download micromamba:

	```bash
	cd "$ARC_DEPS"
	curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba
	```

2. Create the environment:

	```bash
	MAMBA_ROOT_PREFIX="$ARC_DEPS/mamba" "$ARC_DEPS/bin/micromamba" create -y \
		-p "$ARC_DEPS/prefix" -c conda-forge \
		clangdev=23 llvmdev=23 clang=23 clangxx=23 lld=23 compiler-rt=23 \
		gxx_linux-64=14 gcc_linux-64=14 libstdcxx-devel_linux-64=14 sysroot_linux-64=2.34 \
		cmake ninja fmt=11.1.4 nlohmann_json libhwloc zlib zstd libxml2 git python=3.12
	```

	Keep `fmt=11.1.4`. The reason is under
	[`join` is deprecated, or `spdlog` symbols are undefined](#join-is-deprecated-or-spdlog-symbols-are-undefined).

3. Check the compiler:

	```bash
	"$ARC_DEPS/prefix/bin/clang++" --version
	```

	The first line reads `clang version 23.1.4`.

The conda Clang reads its config files from `$ARC_DEPS/prefix/bin`. These files
select the conda sysroot and GCC 14 libstdc++, and they add an rpath to
`$ARC_DEPS/prefix/lib`. Binaries built with this Clang therefore load the correct
libstdc++ without `LD_LIBRARY_PATH`.

## Download the RISC-V sysroot

ARC parses the device half of each source against the sfpi newlib and libstdc++ headers.

```bash
cd "$ARC_DEPS"
f=sfpi_7.85.0_x86_64_debian.txz
curl -fsSL -o "$f" "https://github.com/tenstorrent/sfpi/releases/download/7.85.0/$f"
echo "9b88968c571e31658a8348b042e36e988b0cf0ef0478c0506b8078c3fb5139c3  $f" | sha256sum -c
mkdir -p sfpi && tar -xJf "$f" -C sfpi
```

The sysroot is `$ARC_DEPS/sfpi/sfpi/compiler/riscv-tt-elf`.

## Build tt-umd

1. Clone tt-umd at the tt-metal v0.80.0 commit:

	```bash
	cd "$ARC_DEPS"
	git clone https://github.com/tenstorrent/tt-umd.git umd-src
	git -C umd-src checkout 5437fe380fcc2702ee5bf3350ce9bf3c00dee72c
	git -C umd-src submodule update --init --recursive
	```

2. Configure, build, and install:

	```bash
	export PATH="$ARC_DEPS/prefix/bin:$PATH"
	cmake -S "$ARC_DEPS/umd-src" -B "$ARC_DEPS/umd-build" -G Ninja \
		-DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_C_COMPILER="$ARC_DEPS/prefix/bin/clang" \
		-DCMAKE_CXX_COMPILER="$ARC_DEPS/prefix/bin/clang++" \
		-DCMAKE_INSTALL_PREFIX="$ARC_DEPS/umd-install" \
		-DCMAKE_INSTALL_RPATH="$ARC_DEPS/prefix/lib" \
		-DTT_UMD_ENABLE_CLANG_TIDY=OFF \
		-DTT_UMD_BUILD_TOOLS=OFF \
		-DTT_UMD_BUILD_SIMULATION=ON
	cmake --build "$ARC_DEPS/umd-build" -j "$(nproc)"
	cmake --install "$ARC_DEPS/umd-build"
	```

	`TT_UMD_BUILD_SIMULATION=ON` keeps the ttsim backend available, as in the
	Docker image. CMake downloads the umd dependencies, such as spdlog and yaml-cpp,
	into `umd-src/.cpmcache`.

## Build ARC

Run these commands from the root of the ARC checkout:

```bash
export PATH="$ARC_DEPS/prefix/bin:$PATH"
cmake -S . -B build -G Ninja \
	-DCMAKE_BUILD_TYPE=Release \
	-DCMAKE_C_COMPILER="$ARC_DEPS/prefix/bin/clang" \
	-DCMAKE_CXX_COMPILER="$ARC_DEPS/prefix/bin/clang++" \
	-DCMAKE_PREFIX_PATH="$ARC_DEPS/prefix;$ARC_DEPS/umd-install" \
	-DLLVM_DIR="$ARC_DEPS/prefix/lib/cmake/llvm" \
	-DClang_DIR="$ARC_DEPS/prefix/lib/cmake/clang" \
	-DARC_DEVICE_SYSROOT="$ARC_DEPS/sfpi/sfpi/compiler/riscv-tt-elf"
cmake --build build -j "$(nproc)"
```

The build produces `build/arc++`, `build/test/device_info/device_info`, and
`build/test/dram/bin/dram_arc`.

The feature test suites use Catch2 v3. If `find_package` finds an installed
Catch2 3.16.1 or newer, CMake uses it. Otherwise CMake clones Catch2 v3.16.1
from GitHub at configure time, so the first configure needs network access.
With `-DBUILD_TESTING=OFF`, CMake fetches nothing. To use a Catch2 checkout
that is already on disk, pass `-DFETCHCONTENT_SOURCE_DIR_CATCH2=<path>`.

## Run on hardware

1. List the devices:

	```bash
	./build/test/device_info/device_info
	```

	Each chip prints a block that ends in `Backend: hardware`.

2. Run the DRAM loopback on one chip:

	```bash
	TT_VISIBLE_DEVICES=0 ./build/test/dram/bin/dram_arc
	```

	The output ends with `DRAM test passed!` and UMD shutdown messages. An ARC queue
	opens exactly one local device. On a host with more than one chip, set
	`TT_VISIBLE_DEVICES` to one chip ID.

3. Run the circular-buffer loopback, which moves tiles from an NCRISC reader
	to a BRISC writer:

	```bash
	TT_VISIBLE_DEVICES=0 ./build/test/dram_cb_cpu/bin/dram_cb_cpu_arc
	```

	Both kernels also change each tile with the CPU. The output ends with
	`DRAM CB CPU test passed!` and UMD shutdown messages.

Without `ARC_SIMULATOR_PATH`, ARC uses hardware. To use ttsim, set
`ARC_SIMULATOR_PATH` to the path of `libttsim.so`. To write your own program,
continue with [Write the program](getting-started.md#write-the-program).

## Run the tests

Device tests run on ttsim or on hardware. To run them on ttsim:

1. Download ttsim and give it a SoC descriptor:

	```bash
	mkdir -p "$ARC_DEPS/ttsim/blackhole"
	curl -fL -o "$ARC_DEPS/ttsim/blackhole/libttsim.so" \
		https://github.com/tenstorrent/ttsim/releases/download/v1.11.5/libttsim_bh.so
	cp "$ARC_DEPS/umd-src/tests/soc_descs/blackhole_140_arch.yaml" \
		"$ARC_DEPS/ttsim/blackhole/soc_descriptor.yaml"
	```

2. Point the build at it and run the tests:

	```bash
	cmake -S . -B build -DARC_blackhole_SIMULATOR="$ARC_DEPS/ttsim/blackhole/libttsim.so"
	cmake --build build -j "$(nproc)"
	ctest --test-dir build --output-on-failure
	```

	The Docker image installs ttsim under `/opt/tenstorrent/ttsim`, where CMake
	finds it without the option.

	[ttsim workarounds](ttsim.md) lists where ARC works around ttsim and what
	that leaves untested.

Each test case of a feature suite is its own ctest test, named
`<suite>_<case>`, such as `semaphore_ping_pong`, and runs in its own process.
To run one case without ctest, pass its name to the suite's program:

```bash
ARC_SIMULATOR_PATH="$ARC_DEPS/ttsim/blackhole/libttsim.so" \
	./build/test/semaphore/bin/test_semaphore ping_pong
```

To run them on hardware, configure with `-DARC_TEST_HARDWARE=ON` and select
one chip:

```bash
cmake -S . -B build -DARC_TEST_HARDWARE=ON
TT_VISIBLE_DEVICES=0 ctest --test-dir build --output-on-failure
```

## Troubleshooting

### `join` is deprecated, or `spdlog` symbols are undefined

If the tt-umd build fails with `'join<std::basic_string<char>>' is deprecated`, the
environment has fmt 12. If the ARC link fails with an undefined
`spdlog::details::log_msg::log_msg` reference, the tt-umd build directory holds
objects compiled against fmt 12.

The conda Clang config adds `-isystem $ARC_DEPS/prefix/include` before the include
paths of the project. The fmt headers in the environment therefore replace the fmt
11.1.4 headers that tt-umd downloads. To fix either error:

1. Install fmt 11.1.4:

	```bash
	MAMBA_ROOT_PREFIX="$ARC_DEPS/mamba" "$ARC_DEPS/bin/micromamba" install -y \
		-p "$ARC_DEPS/prefix" -c conda-forge fmt=11.1.4
	```

2. Delete `$ARC_DEPS/umd-build` and `$ARC_DEPS/umd-install`.
3. Build tt-umd again, then build ARC again.

### `hwloc.h` not found

tt-umd needs the hwloc headers. Install `libhwloc` into the environment. The
conda-forge package name is `libhwloc`, not `hwloc`.

### `libtt-umd.so.0: cannot open shared object file`

`arc++` adds the directory of `libtt-umd.so` to the rpath of every program it
links. If a program fails with this error, an older `arc++` linked it. Rebuild
ARC. Ninja relinks `dram_arc` when `arc++` changes.

### `ARC queues require one local device`

More than one chip is visible. Set `TT_VISIBLE_DEVICES` to one chip ID.

### Harvesting warnings from UMD

On the test Loudbox, UMD printed `Chip N has inconsistent Tensix harvesting
information` for every p150 chip. The DRAM loopback still passed.
