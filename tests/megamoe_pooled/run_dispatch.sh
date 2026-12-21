#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

echo "=== 1. Header self-contained syntax checks ==="
for h in constants.hpp types.hpp layout.hpp sync.hpp entry.hpp common.hpp \
         dispatch/channel_policy.hpp dispatch/trace.hpp dispatch/config.hpp dispatch/engine.hpp dispatch/transport.hpp dispatch/dispatch.hpp; do
  printf 'Checking %s ...\n' "$h"
  printf '#include <deep_gemm/megamoe_pooled/%s>\n' "$h" | \
    g++ -std=c++20 -O2 -Wall -Wextra -Werror -Ideep_gemm/include -x c++ -fsyntax-only -
done

echo "=== 2. Stage 0 common layout test ==="
g++ -std=c++20 -O2 -Wall -Wextra -Werror -Ideep_gemm/include \
  tests/megamoe_pooled/test_common_layout.cpp -o /tmp/test_common_layout
/tmp/test_common_layout

echo "=== 3. Dispatch host test (O2 -Wall -Wextra -Werror) ==="
g++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread -Ideep_gemm/include \
  tests/megamoe_pooled/test_dispatch.cpp -o /tmp/test_dispatch
/tmp/test_dispatch

echo "=== 4. Python PhaseTrace decoder check ==="
python3 deep_gemm/mega/dispatch_pooled_trace.py /tmp/test_dispatch_trace_r0.bin \
  --workers 4 --capacity 512 \
  --chrome-out /tmp/test_dispatch_trace_r0_py.chrome.json \
  --summary-out /tmp/test_dispatch_trace_r0_py.summary.json

echo "=== 5. Dispatch host test (ASan + UBSan) ==="
g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -pthread -Ideep_gemm/include \
  tests/megamoe_pooled/test_dispatch.cpp -o /tmp/test_dispatch_asan
/tmp/test_dispatch_asan

echo "=== 6. Dispatch host test (TSan) ==="
g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fsanitize=thread -pthread -Ideep_gemm/include \
  tests/megamoe_pooled/test_dispatch.cpp -o /tmp/test_dispatch_tsan
setarch "$(uname -m)" -R /tmp/test_dispatch_tsan

echo "ALL Dispatch WSL verification checks PASSED."
