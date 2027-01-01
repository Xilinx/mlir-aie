#!/usr/bin/env bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euo pipefail
cd "$(dirname "$0")"

output=${1:-benchmark.csv}
iters=${ITERS:-10}
modes=(separate-dispatch load-pdi expand-load-pdis expand-load-pdis-teardown
  control-packets-serial control-packets-unicast control-packets)

echo 'case,mode,cols,rows,nops,switchboxes,reconfigs,iteration,scope,runtime_us' >"$output"

for mode in "${modes[@]}"; do
  for nops in 0 1000 2000 3000 4000; do
    python reconfiguration.py --csv --case progmem --mode "$mode" \
      --cols 2 --rows 2 --nops "$nops" --completion-cores --warmup 5 --iters "$iters" >>"$output"
  done
  for switchboxes in 0 5 10 15 20; do
    python reconfiguration.py --csv --case switchboxes --mode "$mode" \
      --cols 2 --rows 2 --switchboxes "$switchboxes" --completion-cores --warmup 5 --iters "$iters" >>"$output"
  done
done

echo "Wrote $output"
