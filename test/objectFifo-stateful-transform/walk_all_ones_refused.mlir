//===- walk_all_ones_refused.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --verify-diagnostics --aie-objectFifo-stateful-transform %s -o /dev/null

// A walk of only dimensions of one size at a stride of 2 moves its 16
// elements 2 apart, reaching index 30 of a 16-element object, at four
// dimensions and at three: refused, where the size-1 dimensions' furthest
// index of 0 let it through before.

module @deep {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    // expected-error@+1 {{dimensions entry 0 exceeds selected segment}}
    aie.objectfifo @c(%core dimensionsToStream [<size = 1, stride = 2>, <size = 1, stride = 0>, <size = 1, stride = 0>, <size = 1, stride = 0>], {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @c(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @c(Produce, 1)
      aie.end
    }
  }
}

// -----

module @three {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    // expected-error@+1 {{dimensions entry 0 exceeds selected segment}}
    aie.objectfifo @c(%core dimensionsToStream [<size = 1, stride = 2>, <size = 1, stride = 0>, <size = 1, stride = 0>], {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @c(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @c(Produce, 1)
      aie.end
    }
  }
}
