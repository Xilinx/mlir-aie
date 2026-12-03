//===- walk_run_on.mlir ----------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --verify-diagnostics --aie-objectFifo-stateful-transform %s | FileCheck %s

// A walk of fewer dimensions than its tile's descriptor, covering less than
// the object, runs on: past its last dimension the next steps by one. Four
// elements 4 apart reach 15 of a 16-element object, a column at a time.

// CHECK-LABEL: module @column_at_a_time
// CHECK: aie.dma_bd(%of__buf0 : memref<16xi32> offset = 0 len = 16 sizes = [4] strides = [4])
module @column_at_a_time {
  aie.device(npu2) {
    %t = aie.tile(0, 2)
    %r = aie.tile(0, 0)
    aie.objectfifo @of(%t dimensionsToStream [<size = 4, stride = 4>], {%r}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    %core = aie.core(%t) {
      %0 = aie.objectfifo.acquire @of(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @of(Produce, 1)
      aie.end
    }
  }
}

// -----

// Four elements 5 apart reach 15, and the three rounds after step by one to
// 18, past the object: refused.
module @past_the_object {
  aie.device(npu2) {
    %t = aie.tile(0, 2)
    %r = aie.tile(0, 0)
    // expected-error@+1 {{dimensions entry 0 exceeds selected segment}}
    aie.objectfifo @of(%t dimensionsToStream [<size = 4, stride = 5>], {%r}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    %core = aie.core(%t) {
      %0 = aie.objectfifo.acquire @of(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @of(Produce, 1)
      aie.end
    }
  }
}
