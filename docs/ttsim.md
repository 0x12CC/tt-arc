# ttsim workarounds

CI runs the device tests on ttsim, Tenstorrent's Blackhole simulator, at the
version that `TTSIM_REF` in [docker/Dockerfile](../docker/Dockerfile) names.
Where ttsim behaves differently from hardware, ARC has code that exists only
for ttsim. The comment at each site starts with "Workaround for ttsim" and says
what the code does and why. To list the sites, run:

```bash
git grep -n 'Workaround for ttsim' -- ':!*.md'
```

This page records what those comments do not: what each workaround costs on
hardware, and when to remove it. When you add a workaround, start its comment
with the same words and add a row here.

| Workaround | Where | On hardware | Remove when |
| --- | --- | --- | --- |
| Math waits for its Tensix thread before each DST section | `arc_compute_tile_regs_acquire` | Runs. Not measured. | ttsim stalls a TRISC that stores to a full instruction FIFO |
| Math waits before each `exp_tile` | `arc_compute_exp_tile` | Runs. A warm 64-tile `eltwise_sfpu` launch took 347 to 377 µs with the wait, 351 to 371 µs without. | The same |
| Math waits before each `matmul_tiles` | `arc_compute_matmul_tiles` | Runs. A 640x640x640 `matmul_single_core` launch took 10.74 to 10.99 ms with the wait, 10.74 to 10.75 ms without. | The same |
| Pack polls the math-to-pack semaphore | `arc_compute_tile_regs_wait` | Runs. Not measured. | The same |
| Both NoCs use NoC0's router masks | `routers_exclude_gaps`, `context_impl::read_noc_configuration`, the `router_masks` case of `test/multicast` | Does not run. | ttsim reports each NoC's own masks. `multicast_router_masks` then fails on ttsim and says what to remove. |
| 60-second launch deadline, 120-second ctest timeout | `simulator_launch_timeout`, `arc_device_test_properties` | Does not run. Hardware keeps 10 seconds and 60 seconds. | Every launch in the suite finishes on ttsim within 10 seconds |
| `SIMULATOR_TRAPS` (the `[simulator_traps]` Catch2 tag) passes a test when ttsim aborts at `ebreak` | `arc_device_test_properties`, `arc_add_test_suite` | Does not run. Hardware checks the exact error. | ttsim implements `ebreak`. Then remove the option and its uses. |
| `HARDWARE_ONLY` (the `[hardware_only]` Catch2 tag) registers a test on hardware only. It covers only the `timeout` case of `test/context`, which would wait out the 60-second deadline. | `arc_device_test_properties`, `test/context` | Runs the test. | The simulator deadline drops to 10 seconds. Then remove the option and the tag. |

Remove the first four workarounds together. Then run the ttsim suite,
including the matmul examples.

On ttsim, the tests whose kernels fail on purpose check only that ttsim
aborted. Until ttsim implements `ebreak`, CI does not check which error the
device raised.
