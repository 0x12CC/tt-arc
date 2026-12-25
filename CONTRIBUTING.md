# Contributing to ARC

## Format the code

`.clang-format` selects LLVM style with a 100-column limit, and CI checks every
C++ file with clang-format 23.1.4. Other versions format some code differently,
so use that one. The toolchain from
[Install the toolchain](docs/native-build.md#install-the-toolchain) includes
it. Without that toolchain, install it with `pip install clang-format==23.1.4`,
as CI does.

To format the lines you staged, run:

```bash
git clang-format
```

To format every tracked file, run:

```bash
git ls-files '*.cpp' '*.hpp' '*.h' | xargs clang-format -i
```

## Add a device test case

Each `test/<suite>/test_<suite>.cpp` is a Catch2 suite. ctest runs each
`TEST_CASE` in its own process, as `<suite>_<case>`. A case may therefore
leave the queue's context failed, and a kernel that ttsim aborts on stops only
its own case.

To add a case to a suite:

1. Add a `TEST_CASE` to the suite's `test_<suite>.cpp`, with a snake_case name:

	```cpp
	TEST_CASE("fan_in_noc0") {
	  const placement kernels[] = {{arc::data_movement_processor::riscv_0, arc::noc::noc_0}};
	  run_fan_in(kernels);
	}
	```

2. Declare each kernel name at namespace scope, as in `struct fan_in;`, and
	pass it as `h.create_kernel<fan_in>(...)`. A kernel name declared inside a
	function mangles with the function's name, and a `TEST_CASE` function has
	different names on the host and in the device passes.
3. Check values with `REQUIRE` or `CHECK`. Check an expected exception with
	`REQUIRE_THROWS_MATCHES(expression, type, arc_test::message_contains("..."))`.
	In a loop over many elements, test each element with `if` and call `FAIL`
	with the values, so that Catch2 does not count one assertion per element.
	To use a Catch2 macro that `test/common/arc_catch.hpp` does not define,
	add its device definition there first.
4. If the case's kernel fails on the device on purpose, tag the case
	`[simulator_traps]`, as in `TEST_CASE("outside_grid", "[simulator_traps]")`.
	On ttsim the case then passes when ttsim aborts on `ebreak`. If the case
	cannot run on ttsim at all, tag it `[hardware_only]`. See
	[ttsim workarounds](docs/ttsim.md).
5. Build, then run the case:

	```bash
	cmake --build build
	ctest --test-dir build -R semaphore_fan_in_noc0
	```

	ctest lists the cases of each suite program when it starts, so you do not
	need to configure again.

To add a suite, create `test/<suite>/test_<suite>.cpp`. The top-level
`CMakeLists.txt` finds it at the next build and registers it. If the suite
includes a header from outside `include/arc` and `test/common`, add the header
to the suite's `DEPENDS` in that file's suite loop, as `context` does.

## Record ttsim workarounds

If you add code that exists only for ttsim or for the simulator setup in the
CI image, start its comment with "Workaround for ttsim" and add a row for it to
[ttsim workarounds](docs/ttsim.md).
