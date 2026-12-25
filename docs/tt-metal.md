# ARC for tt-metal programmers

ARC keeps tt-metal's names for device operations where it can, so kernels
ported from tt-metal read much the same. This table lists where the host
model and the device API differ. Each ARC header names the tt-metal call it
follows.

| tt-metal | ARC |
| --- | --- |
| Kernel source files, compiled at run time | A lambda in the host source, compiled ahead of time by `arc++` ([How ARC compiles kernels](compiler.md)) |
| `Program` and `EnqueueProgram` | One `queue::submit` and the `handler` it passes to its function |
| `EnqueueWriteBuffer`, `EnqueueReadBuffer` | `queue::copy`, which returns an `event` |
| `CreateBuffer` with an interleaved or height-sharded config | `arc::buffer<T>` with `buffer_config` |
| `CreateKernel` with `DataMovementConfig` or `ComputeConfig` | `handler::create_kernel<Name>` with `data_movement_config` or `compute_config` |
| `DataMovementProcessor::RISCV_0`, `RISCV_1` | `data_movement_processor::riscv_0` (BRISC), `riscv_1` (NCRISC) |
| `SetRuntimeArgs`, different on each core | Lambda captures, the same on every core. A kernel picks its work from `arc::this_core()`. |
| `TRISC_UNPACK`, `TRISC_MATH`, `TRISC_PACK` | `if (arc::current_trisc == arc::trisc::math)` |
| `CreateCircularBuffer` and a CB index | An `arc::circular_buffer<T>` built from the handler and captured by the kernel |
| Two CB indices in one `CircularBufferConfig` | `arc::circular_buffer<T>(h, arc::share_pages, other)` |
| `get_write_ptr`, `get_read_ptr` return an L1 address | They return a `T *` |
| `CreateSemaphore` and its L1 address | An `arc::semaphore` built from the handler and captured by the kernel |
| `noc_semaphore_inc` with a NoC address | `noc_semaphore_inc(s, x, y, increment)` with logical coordinates |
| `noc_async_write_multicast` with NoC corners and a destination count | `noc_async_write_multicast(cb, pages, dests)` with an `arc::core_range`. The device computes the corners and the count. |
| `noc_async_writes_flushed` before `noc_semaphore_set_multicast` | `noc_semaphore_set_multicast` waits for every earlier write's acknowledgement first |
| `CoreRange` | `arc::core_range` |
| Iterating a `CoreRange` | `arc::core_set(range)`, in the same order |
| `compute_with_storage_grid_size()` | `queue::compute_grid_size()`. ARC reserves no dispatch cores. |
