# How ARC compiles kernels

ARC compiles kernels ahead of time. A kernel is a lambda in ordinary host
C++, and `arc++` compiles each source twice: once for the host and once for the
device. The device code travels inside the host objects as LLVM bitcode until
the final link. There `arc++`'s link mode builds one RISC-V ELF per RISC and
embeds it in the executable. At run time, a submission picks a precompiled
kernel and supplies its arguments. Nothing compiles at run time, and no device
image is read from disk.

This page explains how the pieces fit together. The constants it mentions
live in [blackhole_target.hpp](../src/compiler/blackhole_target.hpp), which
the plugin, the driver, the link mode, and the runtime all include. Types that
host code, kernels, and device support share, such as `core_identity` and
`kernel_kind`, live in [abi.hpp](../include/arc/detail/abi.hpp).

```text
C++ source
  |-- device Clang + llvmARC --> <pass>.bc + catalogue, once per device pass
  |                               |
  |                               v
  |-- host Clang + llvmARC ----> native object containing device offload package
                                  |
                         arc++ --arc-link
                                  |
          merge device IR + support, optimize, link one ELF per RISC
                                  |
                 embed ELFs + generate registration constructor
                                  |
                         native executable link
                                  |
                  runtime image lookup, argument binding, launch
```

## Device passes

A Blackhole worker has five RISCs. A data-movement kernel runs on BRISC or
NCRISC. A compute kernel runs on all three TRISCs at once, and each TRISC does
its own part of every compute operation: TRISC0 unpacks, TRISC1 does math, and
TRISC2 packs.

[driver.cpp](../src/compiler/driver.cpp) compiles a source's device code once
per device pass, with the pass's macro defined. BRISC and NCRISC share one
data-movement pass, so a data-movement kernel can run on either and the
runtime picks the RISC at launch. When the data-movement pass finds a compute
kernel, the driver also runs one pass per TRISC. `data_movement_pass` and
`trisc_passes` list the passes and their macros, which match tt-metal's
`TRISC_UNPACK`, `TRISC_MATH`, and `TRISC_PACK`.

The host packs one set of arguments for all three TRISCs, so a compute kernel
must capture the same variables in every TRISC pass. An `#ifdef` or an
`if constexpr` on the TRISC can break that, and the driver then rejects the
kernel. Branch on `arc::current_trisc` instead, as
[compute.hpp](../include/arc/detail/compute.hpp) describes.

The device passes parse against the RISC-V sysroot headers, but the device
image does not link the sysroot's libraries.

## How the plugin finds kernels

`handler::create_kernel<KernelName>` instantiates a device entry for the
kernel in the passes that compile its kind. The entry emits a marker call that
names the kernel and its closure. The `llvmARC` plugin
([plugin.cpp](../src/compiler/plugin.cpp)) runs at the start of Clang's
optimization pipeline, before the optimizer can delete the markers. It turns
each marker into a generated entry function and then deletes everything that
no kernel reaches, which removes the host-only code. Functions marked
`arc_device_function` survive too, so a device helper in one translation unit
can be called from another.

Discovery is static. The plugin never runs host code, and a kernel does not
need to be submitted during the build to be compiled.

### Kernel identity

Host and device must agree on which kernel is which without sharing any
addresses. The kernel ID is a hash of the source file name followed by the
mangled name of `kernel_identity<KernelName>`. The driver makes source paths
absolute so both compilations hash the same name.

A kernel name declared inline, as in `create_kernel<struct copy_page>`, is a
class local to the command-group lambda, so its mangled name includes that
lambda's number. Clang numbers a translation unit's lambdas in the order it
emits them, and that order can differ between the host and device passes when
the command-group callable calls another host lambda. The build then fails
with "host and device disagree on kernel captures". To avoid it, call such
lambdas before `submit`, or declare kernel names at namespace scope.

Kernel IDs are build identities. They change when a source moves or the
compiler mangles differently, so nothing outside one build should store them.

## How captures cross from host to device

A kernel's captures are its arguments. The plugin flattens the closure into
scalar fields and gives each field an offset in a dense wire format. The host
packer and the device entry each copy the fields with their own target's
layout, so host and device padding never has to agree.

Each wire offset is the next multiple of its field's size, up to 4 bytes, and
the launch packet aligns the captures to 16 bytes. The device entry's loads
can then use each field's natural alignment. Packed with no padding, one byte
field would misalign every later field, and RISC-V32 would load each of them a
byte at a time.

Captures can be fixed-width integers, `float`, `double`, and structs of those.
The plugin rejects pointers and arrays, and the callable must be trivially
copyable. Captures hold at most `max_capture_bytes`, 1024 bytes.

Accessors, circular buffers, and semaphores are captured as small descriptors.
On the host, they hold no device address yet. The plugin tags their fields
(`capture_tag`), so the runtime can find them in the packed bytes, check them
against the submission, and write the real addresses at launch.

Each device pass writes a catalogue of its kernels' capture schemas. The host
pass reads it and requires its own schema for each kernel to match. A
mismatch fails the build, not the launch. The match is structural: it compares
offsets and tags, not types, so it cannot catch every way two declarations
could differ. Use the same declarations on both sides.

## How the link mode builds images

`arc++` stores each pass's bitcode in the host object as an LLVM offload
binary. At the final link, it replaces Clang's linker command with itself in
link mode, `arc++ --arc-link=<host triple>`, followed by the original linker
command. [linker_wrapper.cpp](../src/compiler/linker_wrapper.cpp) implements
the mode. If no input carries device code, it runs the original linker
unchanged. Otherwise, for each device pass, it:

1. Merges the bitcode of every translation unit.
2. Links it with that processor's support library:
   [blackhole.cpp](../src/device/blackhole.cpp) for data movement, and
   [blackhole_compute.cpp](../src/device/blackhole_compute.cpp), built once per
   TRISC, for compute.
3. Generates the kernel table, internalizes everything but the boot entry
   points, and runs LLVM's O2 pipeline.
4. Links one ELF per RISC at that RISC's L1 window, with
   [blackhole.ld](../src/device/blackhole.ld) and
   [start.S](../src/device/start.S).
5. Embeds each ELF in a generated object whose static constructor registers it
   with the runtime, in [kernel_arguments.cpp](../src/runtime/kernel_arguments.cpp).

Whole-program optimization happens in step 3, across translation units. The
device passes compile at `-O0` for that reason.

Each RISC has its own window (`processors`), so two kernels running on one core
never share a launch packet, globals, or BSS. A compute kernel that calls a NoC
function fails to link, because the TRISC support library defines no NoC
functions.

The backend can turn a large or variable-size copy, fill, or comparison into a
call to `memcpy`, `memmove`, `memset`, or `memcmp` after step 3 has deleted
every function nothing called. ARC therefore defines those four in
[memory.cpp](../src/device/memory.cpp), outside the support bitcode, and the
link takes it as a lazy member. An image that calls none of them does not
include it, and one that does grows by about 600 bytes.

## Versions

Each offload package carries one version string. It names the producer, the
profile, the target, the catalogue format, and the capture ABI. The link mode
rejects a package with any other string, so objects from another ARC version
fail at the link.

Each image carries a manifest of its kernels. The kernel table and the
manifest are generated together, so a manifest index is a table index, and the
runtime never looks a kernel up by name or host address. The manifest also
records the image format, `launch_abi`, and the profile, and each kernel's
schema records `capture_abi`. The runtime rejects an image built for other
versions when you submit, not on the device.
[How the ARC runtime works](runtime.md#launch) describes what happens next.

## Inspect the build

- `--arc-save-temps` keeps each source's device artifacts under
  `<output>.arc/source-N/` and the link's under `<output>.arc-link/`.
- `--arc-verbose` prints each command `arc++` runs.
- `--arc-host-only` skips the device passes and the link mode.
- The other `--arc-*` options override the paths of ARC's plugin, headers, and
  device sysroot.

## Limits

- Only the `blackhole` profile exists.
- Only final ELF executable links can carry device code. The link mode
  rejects archives that carry device code and skips shared libraries, and it
  does not search for libraries named with `-l`. Pass objects with device code
  directly to the final link.
- The link mode rejects two kernels with the same ID instead of merging them.
