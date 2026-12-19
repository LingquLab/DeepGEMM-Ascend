#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 layered public header 6/6: umbrella header aggregating the 5 public
// protocol layers (constants, types, layout, sync, entry).
// All five modules MUST include this single authoritative header (README.md §6.2, §7.1).

#include <deep_gemm/megamoe_pooled/constants.hpp>
#include <deep_gemm/megamoe_pooled/types.hpp>
#include <deep_gemm/megamoe_pooled/layout.hpp>
#include <deep_gemm/megamoe_pooled/sync.hpp>
#include <deep_gemm/megamoe_pooled/entry.hpp>
