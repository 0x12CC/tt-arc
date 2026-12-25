# How the ARC runtime works

Applications include [arc.hpp](../include/arc/arc.hpp). The headers under
`include/arc/detail` document each type and operation, and they are the API
reference. This page explains how the pieces fit together: who owns what, the
order work runs in, where memory goes, and what happens when something fails.
[How ARC compiles kernels](compiler.md) covers the build side.

## Objects and ownership

| Type | What it is |
| --- | --- |
| [device](../include/arc/detail/device.hpp) | A hardware or simulator device that `device::get_devices()` found. It describes the device and opens nothing. |
| [context](../include/arc/detail/context.hpp) | An open device, its memory pools, and its ordered stream of work |
| [queue](../include/arc/detail/queue.hpp) | Submits copies and kernels to a context |
| [buffer](../include/arc/detail/buffer.hpp) | A typed device allocation in DRAM or L1 |
| [handler](../include/arc/detail/handler.hpp) | Collects one submission's kernels, the buffers they use, and its circular buffers and semaphores |
| [accessor](../include/arc/detail/accessor.hpp) | The small descriptor of a buffer that a kernel captures |
| [circular_buffer](../include/arc/detail/circular_buffer.hpp), [semaphore](../include/arc/detail/semaphore.hpp) | L1 storage that belongs to one submission |
| `event` | Completion of one queued operation |

Each public object holds a shared handle to its implementation, and
[impl.hpp](../src/runtime/impl.hpp) defines the implementations. Copying a
queue or a buffer shares the implementation. It does not open another device
or copy device memory. A buffer keeps its context alive, so an allocation
never outlives its device.

Default-constructed queues and contexts share one process-wide context. To
use a configured context, construct it once and pass it to each queue:

```cpp
arc::context context(options);
arc::queue uploads(context);
arc::queue compute(context);
```

A context opens exactly one local device. On a host with more than one chip,
select one with `TT_VISIBLE_DEVICES`. Within one process, ARC refuses a second
live hardware context, and a second context on the same simulator library.
Nothing stops another process from opening the device.

To use a simulator, set `ARC_SIMULATOR_PATH` to the simulator library, or to
its directory, before the default context first opens. If the variable is
unset or empty, the default context opens hardware. Explicit
`discovery_options` and `device::get_devices()` ignore the variable: set
`backend` to `arc::backend::simulator` and set `simulator_path` instead. The
simulator needs a tt-umd built with `TT_UMD_BUILD_SIMULATION`.

### ARC talks to tt-umd directly

ARC does not use TT-Metalium's runtime or its firmware. It calls tt-umd for
device discovery, reads and writes, memory barriers, and RISC reset. ARC
supplies its own device startup code, launch packet, ELF loader, and NoC
driver. It supports Blackhole only, and opening a context on any other device
throws.

## Work runs in order on one thread

`queue::submit` calls its command-group function at once, on your thread.
The function receives a handler, gets accessors, creates circular buffers and
semaphores, and records kernels with `create_kernel`. Most mistakes, such as
two kernels on one RISC, a core outside the grid, or a capture that matches no
buffer, throw here, before anything is queued.

Each context has one FIFO and one worker thread, which runs every copy and
submission in the order they were queued. Queues on the same context share
that order and never run work concurrently. A copy queued after a kernel
therefore sees the kernel's result without a wait in between.

Every operation returns an `event`. `event::wait()` blocks until the operation
finishes. `event::wait_and_throw()` also rethrows the operation's failure.
When the last queue on a context goes away, it waits for the queued work but
reports no failures, so call `wait_and_throw()` on the last event you care
about.

**A queued copy does not own the host memory in its span.** Keep upload data
alive and unchanged until the event completes. Keep download storage alive,
and do not read it, until the event completes. A submission keeps its buffers
alive, and owns its circular buffers and semaphores, until it completes.

## Memory

[buffer.cpp](../src/runtime/buffer.cpp) checks each allocation request and
allocates first-fit from ARC's own pools: one for DRAM and one for each worker
core's L1. When a pool runs out, the allocation throws `std::bad_alloc`.

A DRAM buffer interleaves its pages round-robin over every DRAM bank, at the
same address in each bank. ARC addresses each bank through the one NoC
endpoint per channel that always reaches GDDR. A program can switch a
channel's other endpoints to the DRISC's own L1 until the next chip reset, and
`dram_gddr_endpoint` in [context.cpp](../src/runtime/context.cpp) records
which endpoint ARC uses.

An L1 buffer lives on each core in `buffer_config::cores`, at the same address
on all of them, the lowest that is free on all of them. A kernel's accessor
reaches its own core's pages. ARC keeps the start of each core's L1 for its own
use: everything below `user_l1_begin` (256 KiB) in
[blackhole_abi.hpp](../src/device/blackhole_abi.hpp).

An interleaved L1 buffer holds every page on each of its cores, and the host
can copy to or from it only when it is on one core. A sharded L1 buffer splits
its pages into one block per core, as tt-metal's height sharding does, so one
`queue::copy` uploads distinct data to every core. With the same `core_set` in
a kernel's configuration, `arc::this_core().index` is the core's block number.
A copy makes one tt-umd call per page. On hardware, an upload of 130 MiB to
130 cores takes 0.43 s, and a download of the same takes about 3 s. Writing
each core's block in one call measured no faster.

A copy moves the whole buffer, through a queue on the buffer's context. If the
last page is partial, an upload zeroes the rest of it and a download returns
only the buffer's own bytes.

`handler::get_access` returns an accessor, a descriptor of the buffer's
address, page size, and DRAM banks. It holds no host pointer. The handler keeps
the buffer itself alive. When you submit, the runtime matches each accessor a
kernel captured to a buffer of the same context that exists on each core the
kernel runs on. At launch, it gives each DRAM accessor a table of bank
coordinates in ARC's part of L1.

## Circular buffers and semaphores belong to one submission

A circular buffer or a semaphore is constructed from a submission's handler,
like a SYCL `local_accessor`, and captured by that submission's kernels. It has
no address until the submission launches. On the host, its descriptor holds an
identity instead. Launch places the submission's circular buffers and
semaphores in L1, in the order they were created, at the lowest address free on
all of their cores, as tt-metal allocates a program's circular buffers when it
runs. It writes their addresses into the copy of the captures it loads, and
frees the L1 when the launch ends. Submissions run one at a time, so queued
submissions never hold L1 at once. A circular buffer or semaphore kept for a
later submission matches nothing there, and that submission fails.

A circular buffer is a ring of pages with one producer and one consumer, as in
tt-metal's dataflow API. The producer and consumer can be two kernels or one
kernel. In a compute kernel, only the unpack TRISC waits for and pops pages,
and only the pack TRISC reserves and pushes them. Each circular buffer also
takes one of the core's 64 overlay streams, whose registers count the pages
pushed and popped. The registers are 17 bits wide, so a buffer holds at most
65535 pages. Submit throws `std::length_error` when a circular buffer finds no
stream free on all its cores, or when a core's circular buffers and semaphores
cannot fit in user L1. If they fit in user L1 but not beside the queue's L1
buffers at launch, only that submission fails.

Two circular buffers can share pages with `arc::share_pages`, as tt-metal's
matmul examples put the output and the partial results in one
`CircularBufferConfig`. Each keeps its own counters, and the kernels must keep
one from overwriting pages the other still holds.

A semaphore is a 32-bit L1 word on each of its cores, like one from
tt-metal's `CreateSemaphore`. Launch writes its initial value on every core
before it starts any kernel, so no early increment lands on a value left by an
earlier submission. Kernels name other cores by logical coordinates. The device
finds their NoC coordinates in the launch packet.

[circular_buffer.hpp](../include/arc/detail/circular_buffer.hpp) and
[semaphore.hpp](../include/arc/detail/semaphore.hpp) give the rules for each
operation: which barrier to call before which push, pop, or increment. The
device code follows Blackhole's memory-ordering rules in
[MemoryOrdering.md](https://github.com/tenstorrent/tt-isa-documentation/blob/main/BlackholeA0/TensixTile/BabyRISCV/MemoryOrdering.md):

- Stream registers are uncached, so polling them needs no `fence`.
- Each RISC has a 64-byte L0 data cache that other writers to L1 do not
  invalidate. `cb_wait_front` ends with a `fence`, and the semaphore waits
  fence before each read, so CPU reads after them see what the NoC wrote.
- A `fence` does not order an L1 store before a store to another region.
  Before a push or pop updates a counter, and before a NoC write reads a local
  page, the device code reads L1 back after a `fence`. CPU writes to a page
  through `get_write_ptr` therefore reach L1 before the other RISC or the NoC
  uses it.

### Backed circular buffers keep their pages between submissions

A compute kernel reads operands only through circular buffers. To unpack tiles
that stay in L1 across submissions, such as weights loaded once, construct a
circular buffer with `arc::backed_by` over pages of an existing L1 buffer, like
tt-metal's `CircularBufferConfig::set_globally_allocated_address`. Launch gives
it a stream but no L1, so it does not count against a core's user L1. With
`filled = true`, it starts each launch with every page pushed, so a consumer
can wait on the pages without a producer kernel. Over a sharded buffer, its
pages are each core's own block. The `resident_matmul` and `sharded_matmul`
cases of
[test_backed_circular_buffer.cpp](../test/backed_circular_buffer/test_backed_circular_buffer.cpp)
load the pages each way.

## Kernels run on core sets

Each kernel runs on every core in its config's `cores`. A submission's kernels
can use different core sets, and they all start together, so kernels on one
core can exchange data through L1 while they run. On each core, at most one
kernel runs on each data-movement RISC, and at most one compute kernel runs on
the TRISCs. Two data-movement kernels on one core must use different NoCs,
because every RISC that issues on a NoC shares its barrier counters. To run one
kernel on several core sets with different NoCs, pass the same lambda to
`create_kernel` once per set, with the same kernel name.

Every core gets the same captures. A kernel finds its own share of the work
from `arc::this_core()`, which returns the core's index in the kernel's core
set, the set's size, and the core's logical coordinates:

```cpp
const auto me = arc::this_core();
// The first tiles % count cores take one extra tile.
const std::uint32_t base = tiles / me.count, extra = tiles % me.count;
const std::uint32_t begin = me.index * base + std::min(me.index, extra);
const std::uint32_t end = begin + base + (me.index < extra ? 1 : 0);
```

tt-metal gives each core its own runtime arguments instead. ARC's 1024 bytes
of captures cannot hold a table with an entry for each of 130 cores.
[ARC for tt-metal programmers](tt-metal.md) lists the other differences.

`queue::compute_grid_size()` returns the logical worker grid. ARC reserves no
cores for dispatch, so every core in the grid can run kernels.

### Compute kernels

A compute kernel's operations are in
[compute.hpp](../include/arc/detail/compute.hpp) and
[sfpu.hpp](../include/arc/detail/sfpu.hpp). They work on 32x32 tiles, one per
circular buffer page. They unpack `float16_b` and `bfp8_b` tiles and pack
`float16_b` only, and one kernel can mix formats, for example `matmul_tiles`
with bfloat16 activations and bfp8_b weights. DST holds bfloat16 or, with
`arc::dst_accumulation::float32`, float32. The SFPU has no predication
(`v_if`).

[blackhole_compute.cpp](../src/device/blackhole_compute.cpp) follows tt-llk's
Blackhole sequences, but issues each Tensix instruction from the TRISC instead
of programming MOPs and the replay buffer. Its speed has not been compared
with tt-llk. Some of its waits exist only for ttsim, and
[ttsim workarounds](ttsim.md) records what each costs on hardware.

## Kernels move data between cores over the NoC

A data-movement kernel can write to or read from another core's L1, and
multicast circular buffer pages or a semaphore value to a rectangle of cores,
an `arc::core_range` in logical coordinates. A circular buffer, a semaphore,
and an L1 buffer each sit at one address on every core that holds them, so an
address on one core names the same bytes on another. tt-metal's kernels take
NoC coordinates, corners, and destination counts as runtime arguments. ARC's
device code works them out from the launch packet's worker grid, in the order
the kernel's NoC needs.

Two writes from one kernel to one core can land in either order, even on the
same virtual channel and route. NoC
[Ordering.md](https://github.com/tenstorrent/tt-isa-documentation/blob/main/WormholeB0/NoC/Ordering.md)
orders two writes at the destination only byte by byte where their ranges
overlap, and the
[Blackhole page](https://github.com/tenstorrent/tt-isa-documentation/blob/main/BlackholeA0/NoC/Ordering.md)
adds that each write reaches L1 as four streams with no order between them.
A flag written after the data can therefore land first. ARC's
`noc_semaphore_set_remote` and `noc_semaphore_set_multicast` first wait for
the acknowledgement of every earlier write, which a destination sends only
once all its bytes are in L1. tt-metal's kernels call
`noc_async_writes_flushed` before the semaphore multicast instead, which the
hardware documents do not back. Waiting for the acknowledgements adds about
0.3 us to a round in which one core multicasts 18 or 96 tiles to the other 129
cores of the grid, then the flag, and waits for every receiver to answer:
3.37 to 3.65 us for 18 tiles, and 7.84 to 8.13 us for 96.

`noc_async_writes_flushed` polls `NIU_MST_WRITE_REQS_OUTGOING_ID`, which falls
once the NIU has read a packet's source. tt-metal's version polls
`NIU_MST_NONPOSTED_WR_REQ_SENT`, which
[Counters.md](https://github.com/tenstorrent/tt-isa-documentation/blob/main/BlackholeA0/NoC/Counters.md)
says rises before the source reads finish.

A rectangle of workers can span nodes that are not workers, such as the DRAM
column. Board firmware programs each router's broadcast-disable masks to keep
multicasts away from them, and tt-metal relies on the same masks. At context
creation, ARC reads the masks and checks that they cover every non-worker
column and row inside the grid. If they do not, every multicast fails. ttsim
reports NoC0's masks on both NoCs, which [ttsim workarounds](ttsim.md) records.

Hardware and ttsim both translate NoC coordinates on both NoCs, so kernels
address other cores with translated coordinates. Two checks still need each
NoC's untranslated coordinates: the multicast corner order and the router
masks. NoC1 runs the opposite way to NoC0, so for NoC1 ARC mirrors a node's
NoC0 coordinates, as tt-metal does. `noc_address` in
[context.cpp](../src/runtime/context.cpp) explains why it does not ask
tt-umd.

## Launch

1. **Submit** finds each kernel's image and matches its captured descriptors to
   the submission's buffers. The first lookup after an image registers parses
   and checks it once. An image that an older or newer ARC built fails here,
   and the error says which version each rejected image has.
2. **Launch** places the circular buffers and semaphores and builds every
   core's launch packet and bank tables before it touches the device.
3. It resets the RISCs, loads each image into its window, and writes the
   launch packets. It zeroes the circular buffers' stream counters, writes the
   semaphores' initial values, sets each RISC's start address, and releases
   each core's RISCs with one reset-register write.
4. **Device boot** checks the packet against the image and runs the kernel.
   When the kernel returns, boot waits for the kernel's NoC work to finish and
   writes the result to the packet's status word and to the core's status
   summary.
5. The host reads each core's status summary until every kernel finishes, or
   until the deadline: `hardware_launch_timeout` on hardware and
   `simulator_launch_timeout` on a simulator. It then resets the RISCs.

A RISC that runs the same image as its last launch gets only the initial
values of the image's `.data`. Its code and read-only data are still in place,
and RISC reset keeps its start address. A kernel that writes into an image
window through a stray pointer and still completes therefore leaves the damage
for the next launch of that image.

Launch writes to the device with tt-umd's relaxed ordering, to ranges that do
not overlap, and one L1 barrier before the release makes sure every write has
landed. On hardware, a strict write, tt-umd's default, costs about 3 us per
KiB, and a relaxed one about 1 us per call and 0.15 us per KiB. A launch on
all 130 cores of the grid takes 2.2 ms, which
[bench/costs](../bench/costs/main.cpp) measures.

`launch_packet` in [blackhole_abi.hpp](../src/device/blackhole_abi.hpp)
defines the packet, and `device_error` lists the errors a kernel can report.
The first failure the host reads becomes the error, with the RISC and core that
raised it. A RISC that fails executes `ebreak`, which on hardware pauses it for
a debugger. ttsim aborts the process at `ebreak` instead.

## Failures

A launch that fails before its first device write fails only its own event,
and the context keeps running the work queued after it. That covers too little
L1 for the circular buffers and semaphores beside the queue's L1 buffers, and
bank tables that overflow ARC's part of L1.

Every other failure ends the context: a kernel that fails on the device,
whether a data-movement or a compute kernel, a launch that times out, and an
exception from tt-umd in a launch or a copy. The context fails that event and
every pending one without running them, and every later operation rethrows the
same error. For the default context, that lasts for the rest of the process.

The line between the two is whether anything the launch started can still
change the device. A failed data-movement kernel can leave NoC transfers in
flight, and a late write could land in a buffer that a later operation
allocated in the same range. A failed compute kernel can leave Tensix
instructions queued that survive a RISC reset, and the host cannot see them.
Rather than wait for either to drain, ARC stops using the device.

## Threads and locking

tt-umd does not document whether its calls are thread-safe, so a context never
makes two tt-umd calls at once. The thread that constructs a context opens the
device and reads the NoC settings that launch checks. After that, only the
worker thread calls tt-umd on the context's device, and
`context_impl::device()` throws on any other thread. Any thread can read the
SoC description, which tt-umd reads once when it opens the device.

`device::get_devices()` enumerates through its own tt-umd objects on the
calling thread, and nothing serializes it against a running context.

One mutex guards the memory pools. Creating and releasing buffers take it, and
so does launch, while it places and frees a submission's circular buffers and
semaphores. Launch does not hold it while it writes to the device or polls the
kernels, so creating or dropping a buffer never waits for a running kernel.
