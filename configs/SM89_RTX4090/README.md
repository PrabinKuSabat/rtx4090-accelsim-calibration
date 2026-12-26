# Experimental RTX 4090 SASS configuration

Select `RTX4090-SASS` with the standard Accel-Sim launcher. The two config files
live together in the framework to keep the backend checkout unchanged.
This targets v2.0.1 and GPGPU-Sim 4195dd4f229cbf03f4f38c49139ae94d01d23f03.
The SM 8.9 decoder reuses the Ampere opcode table. Only overlapping instructions
are supported. Check the kernel count and completion marker after each run.
Unsupported traces can return a successful shell status without statistics.

## What is modeled

The starting point was the included RTX 3070 model. CUDA device properties
gave 128 SMs, 1,536 threads and 24 blocks per SM, a 384-bit memory bus and
75,497,472 bytes of L2. We use one SM per simulated cluster. The chosen
24 channels at 16 bits each and four transfers per 5.25 GHz memory clock
model a peak 1,008 GB/s. The SM clock uses the reported 2,565 MHz.
The interconnect and L2 clocks are assumptions.
The default enables input-copy fills because run_hw.py profiles application
replay with cache control disabled. Setting -gpgpu_perf_sim_memcpy to 0
reproduces the no-fill control. It still permits reuse across kernels.

There are 48 logical cache slices. Each has 512 sets of 24 lines of 128 bytes,
giving 72 MiB in total. Linear indexing within slices and IPOLY-modulo routing
across the 48 slices are modeling choices. The cache geometry, scheduling,
latencies, shared-memory partition policy, launch cost and DRAM timings
have not been independently calibrated. This is a starting point for SASS
correlation. PTX, power and Ada-exclusive instructions are outside this test.

## Validation recipe

Follow the [v2.0.1 quick start](https://github.com/accel-sim/accel-sim-framework/tree/v2.0.1#quick-start)
with CUDA 12.4, NVBit 1.8 and GPU App Collection
4dd36a8d23ba90a02fab0f1a8f8e6d697617fdc7. For these Rodinia Makefiles pass
`GENCODE_ARCH=-arch=sm_89` to make and verify the cubins. Keep simulated
libcudart out of the hardware environment. Use the standard suite inputs.
Run from the framework root with the simulator and app environments sourced.

```bash
./util/tracer_nvbit/run_hw_trace.py -B rodinia_2.0-ft -D 0 --spinlock_handling none
./util/hw_stats/run_hw.py -B rodinia_2.0-ft -D 0 --nsight_profiler --disable_nvprof -R 3
./util/job_launching/run_simulations.py -B rodinia_2.0-ft -C RTX4090-SASS -T ./hw_run/traces/device-0/12.4/ -N adaFT --launcher local --cores 6
./util/job_launching/monitor_func_test.py -v -N adaFT
./util/job_launching/get_stats.py -R -k -K -N adaFT > per.kernel.stats.csv
./util/plotting/plot-correlation.py -c per.kernel.stats.csv -H ./hw_run/device-0/12.4 -S summary.json
```

For the optional miss counters, add `--stats_yml ./util/job_launching/stats/rtx4090.yml`
to get_stats and use the resulting CSV with
`--data_mappings ./util/plotting/rtx4090_mappings.py` in the correlator.
The optional mapping adds MISS and SECTOR_MISS. It keeps pending reads and
allocating writes visible in separate charts. These diagnostics do not change
the simulated events. For a cold-start sensitivity study use a new launch name,
`--per-kernel` on the launcher and `--per-kernel-dirs` on get_stats.

## Opt-in byte clears for warm L2 replay

For a serial application with device buffers initialized by cudaMemset,
prefix the trace command above with `TRACE_MEMSET_D8=1`. Rebuild the
tracer, its postprocessor and the simulator before collecting new traces.
The default is off. Existing traces contain no such events. The callback
records successful cuMemsetD8_v2 operations with nonzero lengths.
The trace command is `MemsetD8,0xADDRESS,BYTES`.

With -gpgpu_perf_sim_memcpy enabled, replay populates the 32-byte sectors
touched by the clear via the existing cache initialization path. This is a
residency approximation. It does not model data values, memset time, writes
to DRAM or asynchronous stream ordering. Use whole-application replay with
concurrent kernels disabled. Per-kernel jobs intentionally omit initialization.

To reproduce the paired check, run the same trace directory with the previous
SM89-enabled build and the updated one. Use distinct run directories and
launch names. The old parser ignores the new record. Run the optional cache
correlator on each with the same hardware reference and preserve both output
folders. Pass the Streamcluster kernelslist.g path and the two correlator
folders (control first) to check_memset.py. The check compares per-launch
absolute miss counts, including kernels where hardware recorded zero.

The additional L2 write chart subtracts hits and write allocations from
accepted writes. It is a diagnostic for this lazy-fetch configuration.
Keep the original raw tag misses and the write-through L1 counters separate.
An allocation does not imply an L2 tag hit or a DRAM write.

## Explicit host-copy policy

The 4090 trace config opts into `-trace_memcpy_full_sectors_only 1`.
For a host copy covering [start, end), replay warms the range from start
rounded up to 32 bytes to end rounded down to 32 bytes. A partial boundary
does not warm a new sector. The default remains off for other targets.
This models first reads after a single copy to fresh storage. It does not
invalidate already resident lines or merge several partial writes into a
complete sector. The memcpy switch still gates the backend fills.

To exercise the policy, compile tests/copy_boundary.cu for sm_89. Register
it as a no-argument application with the launcher. Use the workflow above
with that application, then run tests/check_boundary.py on the generated
l2-read-misses.*.kernel.raw.csv. Each case uses a new page. The test
checks that each partially initialized sector incurs one first-read miss,
including the case where both endpoints lie in the same sector.

## Signed subword regression

Nearest Neighbor uses LDG.E.S8 to read bytes of 49-byte records. A
four-byte default produces extra sector requests on the last three bytes
of a sector. The parser test in trace-parser/tests/signed-width.cpp links
against the trace-parser library and zstd. It verifies both the corrected
format and old records with a reported width of four. Rebuild the NVBit
tracer to emit the corrected widths on new traces.

## Scope of validation

The native CUDA 12.4 Rodinia 2.0 functional inputs produced 193 launches
across ten programs. Compare the global-sector counters at each launch
and keep absolute errors when the hardware count is zero. In particular,
the L2 read counter is scoped to TEX-source sectors. All-source L2 and
DRAM counters include additional traffic. Agreement on these small, warm
inputs does not establish L2 replacement behavior on capacity workloads,
nor does it establish timing or bandwidth accuracy.
