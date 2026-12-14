//===- bad_npu_dma_subbyte_offset.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file -verify-diagnostics

// A byte offset cannot be formed for a sub-byte element at a non-zero offset.

aie.device(npu1) {
  %t = aie.tile(0, 0)
  aie.shim_dma_allocation @in(%t, MM2S, 0)
  aie.runtime_sequence(%a: memref<256xi4>) {
    // expected-error@+1 {{'aiex.npu.dma_memcpy_nd' op a non-zero offset needs a whole-byte element type, but the element type is 'i4'}}
    aiex.npu.dma_memcpy_nd(%a[0, 0, 0, 8][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @in} : memref<256xi4>
  }
}

// -----

// The check also applies when a size is only known at run time.

aie.device(npu1) {
  %t = aie.tile(0, 0)
  aie.shim_dma_allocation @in(%t, MM2S, 0)
  aie.runtime_sequence(%a: memref<256xi4>, %n: i64) {
    // expected-error@+1 {{'aiex.npu.dma_memcpy_nd' op a non-zero offset needs a whole-byte element type, but the element type is 'i4'}}
    aiex.npu.dma_memcpy_nd(%a[0, 0, 0, 8][1, 1, 1, %n][0, 0, 0, 1]) {id = 0 : i64, metadata = @in} : memref<256xi4>
  }
}

// -----

// A zero offset needs no byte offset.

aie.device(npu1) {
  %t = aie.tile(0, 0)
  aie.shim_dma_allocation @in(%t, MM2S, 0)
  aie.runtime_sequence(%a: memref<256xi4>) {
    aiex.npu.dma_memcpy_nd(%a[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @in} : memref<256xi4>
  }
}
