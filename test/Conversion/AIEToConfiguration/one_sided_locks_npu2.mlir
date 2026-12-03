//===- one_sided_locks_npu2.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Only a target with one-sided lock BDs (AIE4) lets a BD acquire without
// releasing or release without acquiring; elsewhere a BD block uses no lock
// or both. test/Conversion/DmaToNpu/one_sided_locks_npu2.mlir checks the
// runtime lowering.

// RUN: aie-opt --verify-diagnostics --convert-aie-to-transaction %s

aie.device(npu2) {
  %t = aie.tile(0, 2)
  %b = aie.buffer(%t) {address = 0 : i32} : memref<256xi32>
  %l = aie.lock(%t, 3) {init = 1 : i32}
  %m = aie.mem(%t) {
    %c1 = arith.constant 1 : i32
    %s = aie.dma_start(S2MM, 0, ^bd0, ^end)
  ^bd0:
    // expected-error@+1 {{does not fit its buffer descriptor}}
    aie.use_lock(%l, AcquireGreaterEqual, %c1)
    aie.dma_bd(%b : memref<256xi32> offset = 0 len = 16) {bd_id = 0 : i32}
    aie.next_bd ^end
  ^end:
    aie.end
  }
}
