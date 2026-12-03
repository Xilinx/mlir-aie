//===- one_sided_locks_npu2.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Only a target with one-sided lock BDs (AIE4) lets a runtime-sequence BD
// acquire without releasing or release without acquiring.

// RUN: aie-opt --verify-diagnostics --aie-dma-tasks-to-npu %s

aie.device(npu2) {
  %t = aie.tile(0, 1)
  %b = aie.buffer(%t) {address = 0 : i32} : memref<256xi32>
  %l = aie.lock(%t, 2) {init = 1 : i32}
  aie.runtime_sequence @seq() {
    %c1 = arith.constant 1 : i32
    %t0 = aiex.dma_configure_task(%t, MM2S, 0) {
      // expected-error@+1 {{does not fit its buffer descriptor}}
      aie.use_lock(%l, AcquireGreaterEqual, %c1)
      aie.dma_bd(%b : memref<256xi32> offset = 0 len = 16) {bd_id = 0 : i32}
      aie.end
    }
    aiex.dma_start_task(%t0)
  }
}
