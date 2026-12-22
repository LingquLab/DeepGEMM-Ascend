# Consolidate Combine to V8

The user selected V8 from `0e5cfd6`: R3 + F1 + S6, WQE32, normal row-read
cache policy, synchronous RowDesc preparation. Remove the experiment switches,
B4 implementation and V0–V9 runner. Preserve the public ABI and existing
completion, Free, Abort and queue ordering. Leave pre-existing untracked files
alone. Retain all historical reports, result JSON and figures.

1. Snapshot the historical source for comparison. Select the V8 branches in
   config, engine, DeviceIO, transport, Reducer and CPU/Trace adapters, then
   remove obsolete definitions, B4 storage and rows.hpp. Retain configurable
   Send partitioning and Reduce slice width, four-block MTE windows, whole-row
   buffering, Z direct-send, WQE templates and Reduce ping/pong buffers.
2. Simplify both build scripts and the Host build contract. Replace the variant
   profiler with one plain/light/full profiler using the existing launch,
   each-epoch clock calibration, msprof CSV filter and epoch-max-first stats.
   Carry the existing outer wrapper's idle and PID-ancestry occupancy sampling
   into this entry, saving the observations and rejecting contaminated samples.
3. Retain R3/F1/S6, generic queue, ABI, precision, delayed completion, failure,
   Stop and dynamic generation regressions; remove experiment-only tests. Cover
   three-mode selection, artifacts, rank sample merging and occupancy rejection
   in the existing unittest framework. Do not create a new test framework.
4. Update current design and command docs, preserving historical measurements
   and linking old experiment commands to `0e5cfd6`. Record the selected behavior
   and the boundary between local validation and unavailable NPU evidence.
5. Verify CPU and ASan/UBSan, distributed fixtures, clocks, launcher/profiler,
   WQE32 encoding, forced Reduce slicing and configurable Send grouping. Compare
   production preprocessing to the historical V8 selection and check plain,
   D6 and D5 Host/device syntax with available shims. Hardware compiler/runtime
   and performance require a later CANN/NPU run.
6. Inspect the final diff, commit only task files and push the established
   Combine branch, as authorized in this session. Verify remote HEAD.
