#!/usr/bin/env bash
# Compile only; source a CANN 9.3 / dav-3510 environment before calling.
set -euo pipefail
[[ $# -ge 1 && $# -le 2 ]] || { echo "Usage: $0 OUTPUT_DIR [HIDDEN=5120]" >&2; exit 2; }
: "${ASCEND_HOME_PATH:?Source the CANN environment first}"
recv_hidden=${2:-5120}
if ! [[ $recv_hidden =~ ^[1-9][0-9]*$ ]] || (( recv_hidden < 512 || recv_hidden > 16384 || recv_hidden % 512 != 0 )); then
  echo 'HIDDEN must be a multiple of 512 in 512..16384' >&2
  exit 2
fi
recv_root=$(cd -- "$(dirname -- "$0")/.." && pwd)
recv_output=$(realpath -m -- "$1")
mkdir -- "$recv_output"
recv_sdk=$ASCEND_HOME_PATH
"$recv_sdk/bin/bisheng" -O2 --npu-arch=dav-3510 --cce-aicore-only \
  -mllvm -enable-hiipu-vf-loop-unroll -mllvm -cce-aicore-dcpreload-args=false \
  --cce-disable-vf-stack-reserved-ubuf -std=c++17 -DDISPATCH_RECV_HIDDEN="$recv_hidden" \
  -I"$recv_root/deep_gemm/include" -I"$recv_sdk/aarch64-linux/asc/include/adv_api" \
  -I"$recv_sdk/aarch64-linux/include/ascendc/include/adv_api" \
  "$recv_root/tests/dispatch_recv_ready.asc" -o "$recv_output/kernel.rel.o"
"$recv_sdk/bin/ld.lld" -m aicorelinux -Ttext 0 --no-mmap-output-file \
  -o "$recv_output/kernel.o" "$recv_output/kernel.rel.o"
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -fPIC -shared -DDISPATCH_RECV_HIDDEN="$recv_hidden" \
  -I"$recv_sdk/include" "$recv_root/tests/dispatch_recv_ready_host.cpp" \
  -L"$recv_sdk/lib64" -lascendcl -Wl,-z,defs -o "$recv_output/host.so"
if git -C "$recv_root" rev-parse --verify HEAD > "$recv_output/commit.txt" 2>/dev/null; then
  git -C "$recv_root" status --porcelain > "$recv_output/worktree-status.txt"
else
  # Deployment may use git archive; bind source identity through the file digests.
  printf '%s\n' 'source archive' > "$recv_output/commit.txt"
fi
sha256sum "$recv_root/tests/dispatch_recv_ready.asc" "$recv_root/tests/dispatch_recv_ready_host.cpp" \
  > "$recv_output/source-sha256.txt"
sha256sum "$recv_output/kernel.o" "$recv_output/host.so" > "$recv_output/sha256.txt"
