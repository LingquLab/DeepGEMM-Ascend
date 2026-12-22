#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Snapshot entries take the table argument. A mismatched host/binary must
// fail symbol lookup before either one can interpret the launch arguments.
#ifdef DEEP_GEMM_COMBINE_D7_TOKEN
#define COMBINE_SNAPSHOT_NAME pooled_combine_snapshot_d7_token
#elif defined(DEEP_GEMM_COMBINE_D7)
#define COMBINE_SNAPSHOT_NAME pooled_combine_snapshot_d7
#elif defined(DEEP_GEMM_COMBINE_TRACE_LIGHT)
#define COMBINE_SNAPSHOT_NAME pooled_combine_snapshot_light
#elif defined(DEEP_GEMM_COMBINE_TRACE)
#define COMBINE_SNAPSHOT_NAME pooled_combine_snapshot_trace
#else
#define COMBINE_SNAPSHOT_NAME pooled_combine_snapshot
#endif

#define COMBINE_SNAPSHOT_ENTRY COMBINE_SNAPSHOT_NAME
#define COMBINE_STRINGIFY_INNER(name) #name
#define COMBINE_STRINGIFY(name) COMBINE_STRINGIFY_INNER(name)
